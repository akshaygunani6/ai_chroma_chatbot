"""
Unit tests for the retrieval scoring + intent logic.

These import `scoring` only, so they run in milliseconds without torch,
chromadb, spacy or any network/model dependency:

    pytest tests/test_scoring.py -v
"""
import numpy as np
import pytest

from scoring import (
    distance_to_similarity,
    normalize_scores,
    normalize_intent,
    INTENT_TYPES,
)

BEST_SCORE_WEAK = 0.45  # mirrors config.BEST_SCORE_WEAK default


# ---------------------------------------------------------------
# distance_to_similarity
# ---------------------------------------------------------------
@pytest.mark.parametrize("distance,expected", [
    (0.0, 1.0),   # identical vectors
    (0.2, 0.9),
    (1.0, 0.5),
    (2.0, 0.0),   # orthogonal
])
def test_squared_l2_maps_to_cosine(distance, expected):
    assert distance_to_similarity(distance) == pytest.approx(expected)


@pytest.mark.parametrize("distance", [4.0, 10.0, -0.5])
def test_out_of_range_distances_are_clamped(distance):
    assert 0.0 <= distance_to_similarity(distance) <= 1.0


@pytest.mark.parametrize("bad", [None, "not-a-number", float("nan"), object()])
def test_malformed_scores_degrade_to_zero_instead_of_raising(bad):
    # A bad score must not take down a query; it should read as "no match".
    assert distance_to_similarity(bad) == 0.0


def test_similarity_is_monotonically_decreasing_in_distance():
    dists = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    sims = [distance_to_similarity(d) for d in dists]
    assert sims == sorted(sims, reverse=True)


def test_routing_is_not_inverted():
    """
    Regression test for the original bug: raw Chroma distances were compared
    against a similarity threshold, so strong local matches were routed to the
    web and unrelated chunks were answered from the local KB.
    """
    strong_match_distance = 0.2   # sim 0.90
    unrelated_distance = 1.9      # sim 0.05

    assert distance_to_similarity(strong_match_distance) >= BEST_SCORE_WEAK, \
        "a strong local match must stay on the local path"
    assert distance_to_similarity(unrelated_distance) < BEST_SCORE_WEAK, \
        "an unrelated chunk must fall through to the web path"

    # The old comparison used the raw distance and got both of these backwards.
    assert (strong_match_distance < BEST_SCORE_WEAK) is True   # old code -> WEB (wrong)
    assert (unrelated_distance < BEST_SCORE_WEAK) is False     # old code -> LOCAL (wrong)


def test_dedup_threshold_direction():
    """Near-identical chunks are duplicates; distinct chunks are novel."""
    dedup_similarity_threshold = 1.0 - 0.05  # config.DEDUPLICATION_THRESHOLD
    assert distance_to_similarity(0.02) >= dedup_similarity_threshold   # duplicate
    assert distance_to_similarity(0.8) < dedup_similarity_threshold     # novel


# ---------------------------------------------------------------
# normalize_scores
# ---------------------------------------------------------------
def test_normalize_scores_spans_unit_interval():
    out = normalize_scores([1.0, 3.0, 5.0])
    assert out[0] == pytest.approx(0.0)
    assert out[-1] == pytest.approx(1.0)


def test_normalize_scores_handles_constant_and_empty_input():
    assert np.allclose(normalize_scores([2.0, 2.0, 2.0]), 0.0)
    assert normalize_scores([]).size == 0


def test_normalize_scores_is_rank_preserving():
    raw = [0.9, 0.1, 0.5]
    assert list(np.argsort(normalize_scores(raw))) == list(np.argsort(raw))


# ---------------------------------------------------------------
# normalize_intent
# ---------------------------------------------------------------
@pytest.mark.parametrize("raw", [
    "attribute_lookup", "Attribute Lookup", "ATTRIBUTE-LOOKUP", "  attribute_lookup  ",
])
def test_intent_casing_and_separators_are_normalized(raw):
    assert normalize_intent(raw) == "attribute_lookup"


@pytest.mark.parametrize("alias,expected", [
    ("factoid", "fact_lookup"),
    ("compare", "comparison"),
    ("news", "news_query"),
    ("advice", "recommendation"),
    ("explain", "definition"),
    ("howto", "how_to"),
])
def test_common_llm_aliases_map_to_canonical_labels(alias, expected):
    assert normalize_intent(alias) == expected


@pytest.mark.parametrize("junk", [None, "", "   ", 123, [], "wildly_unknown_label"])
def test_unknown_intents_fall_back_to_open_question(junk):
    assert normalize_intent(junk) == "open_question"


def test_output_is_always_a_valid_intent():
    """
    The router dispatches on exact strings, so normalize_intent must never
    return anything outside the taxonomy.
    """
    samples = ["attribute_lookup", "factoid", "???", None, 7, "news", "definition-ish"]
    for s in samples:
        assert normalize_intent(s) in INTENT_TYPES


def test_every_canonical_label_is_a_fixed_point():
    for label in INTENT_TYPES:
        assert normalize_intent(label) == label
