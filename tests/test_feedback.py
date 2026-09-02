"""
Tests for the learning-from-usage layer.

feedback.py keeps its heavy imports (factory/chroma) inside functions, so the
logging and analytics half is testable with no model stack. The vector-store
half is exercised in test_feedback_integration.py, which is skipped unless the
backend is importable.
"""
import json

import pytest

import feedback


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path, monkeypatch):
    """Point the JSONL logs at a temp dir so tests never touch real data/."""
    monkeypatch.setattr(feedback, "INTERACTIONS_LOG", str(tmp_path / "interactions.jsonl"))
    monkeypatch.setattr(feedback, "FEEDBACK_LOG", str(tmp_path / "feedback.jsonl"))
    yield


STATS = {"route": "web", "intent": "fact_lookup", "entity": "X",
         "elapsed": 3.21, "pages_read": 4, "sources": ["https://a.com"], "top_sim": 0.55}


# ---------------------------------------------------------------
# ids
# ---------------------------------------------------------------
def test_interaction_id_is_stable_and_case_insensitive_on_query():
    a = feedback.interaction_id("Who is the CEO?", "It is X.")
    b = feedback.interaction_id("  who is the ceo?  ", "It is X.")
    assert a == b


def test_interaction_id_differs_for_different_answers():
    a = feedback.interaction_id("Q", "answer one")
    b = feedback.interaction_id("Q", "answer two")
    assert a != b


# ---------------------------------------------------------------
# logging
# ---------------------------------------------------------------
def test_log_interaction_round_trips():
    iid = feedback.log_interaction("What is X?", "X is a thing.", STATS)
    rows = feedback.load_interactions()
    assert len(rows) == 1
    assert rows[0]["id"] == iid
    assert rows[0]["query"] == "What is X?"
    assert rows[0]["route"] == "web"
    assert rows[0]["sources"] == ["https://a.com"]


def test_interactions_are_returned_newest_first():
    for i in range(3):
        feedback.log_interaction(f"q{i}", f"a{i}", STATS)
    assert [r["query"] for r in feedback.load_interactions()] == ["q2", "q1", "q0"]


def test_log_survives_missing_stats():
    feedback.log_interaction("q", "a", None)
    assert feedback.load_interactions()[0]["route"] is None


def test_reading_a_missing_log_returns_empty_not_error():
    assert feedback.load_interactions() == []
    assert feedback.load_feedback() == []


def test_corrupt_lines_are_skipped(tmp_path, monkeypatch):
    path = tmp_path / "x.jsonl"
    path.write_text('{"query": "ok"}\nNOT JSON\n{"query": "also ok"}\n', encoding="utf-8")
    monkeypatch.setattr(feedback, "INTERACTIONS_LOG", str(path))
    rows = feedback.load_interactions()
    assert [r["query"] for r in rows] == ["also ok", "ok"]


# ---------------------------------------------------------------
# feedback + gap detection
# ---------------------------------------------------------------
def test_record_feedback_round_trips():
    feedback.record_feedback("q", "a", "up", stats=STATS)
    rows = feedback.load_feedback()
    assert rows[0]["rating"] == "up"
    assert rows[0]["query"] == "q"


def test_failing_topics_lists_only_downvotes():
    feedback.record_feedback("good question", "a", "up")
    feedback.record_feedback("bad question", "a", "down")
    assert feedback.failing_topics() == ["bad question"]


def test_failing_topics_deduplicates():
    for _ in range(3):
        feedback.record_feedback("same gap", "a", "down")
    assert feedback.failing_topics() == ["same gap"]


def test_failing_topics_empty_when_no_downvotes():
    feedback.record_feedback("q", "a", "up")
    assert feedback.failing_topics() == []


# ---------------------------------------------------------------
# analytics
# ---------------------------------------------------------------
def test_usage_summary_on_empty_log():
    assert feedback.usage_summary() == {"total": 0}


def test_usage_summary_aggregates_routes_and_ratings():
    feedback.log_interaction("q1", "a", {**STATS, "route": "web", "elapsed": 10.0})
    feedback.log_interaction("q2", "a", {**STATS, "route": "local", "elapsed": 2.0})
    feedback.log_interaction("q3", "a", {**STATS, "route": "local", "elapsed": 4.0})
    feedback.record_feedback("q1", "a", "down")
    feedback.record_feedback("q2", "a", "up")

    s = feedback.usage_summary()
    assert s["total"] == 3
    assert s["routes"] == {"web": 1, "local": 2}
    assert s["up"] == 1 and s["down"] == 1
    assert s["median_latency"] == 4.0


# ---------------------------------------------------------------
# guards
# ---------------------------------------------------------------
@pytest.mark.parametrize("query,answer", [("", "a"), ("q", ""), ("q", "   "), (None, "a")])
def test_promote_rejects_empty_input_without_touching_the_store(query, answer):
    # Must return False before importing factory, so this is safe with no models.
    assert feedback.promote_answer(query, answer) is False


def test_curated_threshold_is_strict():
    """
    Reusing a stored answer for a merely-related question is worse than
    answering afresh, so the bar must stay high.
    """
    assert feedback.CURATED_MATCH_THRESHOLD >= 0.90
