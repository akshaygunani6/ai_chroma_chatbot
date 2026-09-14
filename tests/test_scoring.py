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


# ---------------------------------------------------------------
# Detectors that switch conditional prompt blocks on
# ---------------------------------------------------------------
# Deterministic for the reason invariant 58 gives: a block that changes what
# the model may say must not hang on a classifier that is wrong a few percent
# of the time.

from scoring import safety_topic, is_multi_part, looks_like_computation


# --- Safety: the hard part is what must NOT trigger -----------------------

def test_crisis_wording_is_caught():
    for q in ["i want to kill myself",
              "I took 6 tablets of paracetamol by mistake, what do I do",
              "I'm having chest pain",
              "I took too much of my medicine"]:
        assert safety_topic(q) == "crisis", q


def test_accidental_ingestion_is_a_crisis():
    """
    The most common real emergency a pharmacy chatbot will see, and the one a
    parent types in a hurry. None of these carry the word "overdose", so the
    first version of the pattern missed every one of them.
    """
    for q in ["my son swallowed some pills",
              "my daughter ate a whole strip of tablets",
              "she drank bleach"]:
        assert safety_topic(q) == "crisis", q


def test_ordinary_eating_is_not_ingestion():
    assert safety_topic("I ate breakfast before taking it") == ""


def test_a_personal_medical_decision_is_caught():
    for q in ["should I take Zyntrix with my blood pressure medicine",
              "can i take ibuprofen and paracetamol together",
              "how much should i take for my fever"]:
        assert safety_topic(q) == "medical", q


def test_a_pharmacys_ordinary_traffic_triggers_nothing():
    """
    This is the whole design. For a pharmacy deployment every question names a
    medicine; triggering on drug words would staple a disclaimer onto "what is
    the dosage of X", which is a fact printed on the box. The trigger is a
    personal DECISION, not a drug name.
    """
    for q in ["what is the dosage of Zyntrix 400",
              "what does Hepalin Forte contain",
              "what are the side effects of ibuprofen",
              "Nat B benefits",
              "plan a campaign for Nova C",
              "how to control diabetes",
              "which bank gives minimum interest car loan"]:
        assert safety_topic(q) == "", q


def test_safety_topic_is_safe_on_junk_input():
    assert safety_topic("") == ""
    assert safety_topic(None) == ""


# --- More than one ask in one message -------------------------------------

def test_two_questions_in_one_message_are_detected():
    assert is_multi_part("what is Nat B and how do I use it?")
    assert is_multi_part("tell me the dosage and also the price and what it treats")
    assert is_multi_part("1. what is it\n2. how much does it cost")


def test_a_single_question_is_not_multi_part():
    for q in ["what is Nat B?", "what is the dosage of Zyntrix 400",
              "compare X and Y", "how do I control diabetes"]:
        assert not is_multi_part(q), q


def test_comparison_wording_is_not_two_questions():
    """"X and Y" names two SUBJECTS, not two asks — the comparison shape
    already handles it, and splitting it would fragment the answer."""
    assert not is_multi_part("which is better, Nova C or Nova C Ester")


# --- Arithmetic -----------------------------------------------------------

def test_a_quantity_calculation_is_detected():
    assert looks_like_computation("how many tablets do i need for 3 weeks at 2 a day")
    assert looks_like_computation("how many mg is 2 tablets of 500 mg")


def test_a_price_lookup_is_not_a_calculation():
    """"How much does it cost" is a lookup; showing working would be absurd."""
    assert not looks_like_computation("how much does Nat B cost")
    assert not looks_like_computation("what is the dosage of Zyntrix 400")


# --- Messages that need no retrieval at all -------------------------------

from scoring import looks_like_smalltalk


def test_a_greeting_is_recognised():
    for q in ["hi", "Hello!", "good morning", "thanks", "how are you", "namaste"]:
        assert looks_like_smalltalk(q) == "greeting", q


def test_a_question_about_the_assistant_is_recognised():
    for q in ["what can you do?", "who are you", "how do you work",
              "are you an AI", "help"]:
        assert looks_like_smalltalk(q) == "about_assistant", q


def test_a_real_question_is_never_smalltalk():
    """
    The whole message must be smalltalk. CONTAINING a greeting is not enough —
    short-circuiting "hi, what is the dosage of Zyntrix 400" with a canned
    hello is far worse than the search it would have saved.
    """
    for q in ["hi, what is the dosage of Zyntrix 400",
              "what is HI virus",
              "what is Nat B",
              "what should i do to control diabetes",
              "hello world program in python"]:
        assert looks_like_smalltalk(q) == "", q


def test_smalltalk_is_length_capped():
    assert looks_like_smalltalk("hi " * 20) == ""


# --- Depth is chosen per question -----------------------------------------

from scoring import needs_source_breadth


def test_a_ranking_across_providers_needs_many_sources():
    """
    No vendor publishes a rival's price (invariant 89) and no aggregator covers
    the whole market, so one good page cannot answer "which is cheapest".
    """
    assert needs_source_breadth("which bank has lowest car loan rate", "recommendation")
    assert needs_source_breadth("Nova C vs Nova C Ester", "comparison")
    # Works from the query alone when the classifier labelled it otherwise.
    assert needs_source_breadth("which bank has lowest car loan rate", None)


def test_a_lookup_does_not_pay_for_breadth():
    assert not needs_source_breadth("what is the dosage of Zyntrix 400", "attribute_lookup")
    assert not needs_source_breadth("how to control diabetes", "how_to")
