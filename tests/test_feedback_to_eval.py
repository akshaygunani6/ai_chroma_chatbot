"""
Closing the loop: downvoted real questions become regression cases.

Every case in the golden set until now existed because a human noticed a bad
answer and bothered to encode it. That does not scale and does not survive
anyone leaving, while `feedback.jsonl` and `interactions.jsonl` already hold
exactly what a regression case needs.
"""
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import from_feedback  # noqa: E402


@pytest.fixture
def logs(tmp_path, monkeypatch):
    """Isolated feedback/interaction logs and an isolated output file."""
    import feedback as fb

    fbl, inter = tmp_path / "feedback.jsonl", tmp_path / "interactions.jsonl"
    monkeypatch.setattr(fb, "FEEDBACK_LOG", str(fbl))
    monkeypatch.setattr(fb, "INTERACTIONS_LOG", str(inter))
    monkeypatch.setattr(from_feedback, "OUT_FILE", tmp_path / "out.yaml")
    monkeypatch.setattr(from_feedback, "CURATED_FILE", tmp_path / "curated.yaml")

    def write(feedback_rows, interaction_rows):
        fbl.write_text("\n".join(json.dumps(r) for r in feedback_rows), encoding="utf-8")
        inter.write_text("\n".join(json.dumps(r) for r in interaction_rows), encoding="utf-8")

    return write


def _down(iid, query, note=""):
    return {"id": iid, "ts": "2026-09-07T10:00:00Z", "query": query,
            "rating": "down", "note": note, "route": "web"}


# --- What gets asserted comes from HOW it failed --------------------------

def test_a_refusal_becomes_a_must_not_contain(logs):
    logs([_down("a", "what can we add to this page")],
         [{"id": "a", "answer": "The provided sources do not contain information on that.",
           "route": "site", "sources": ["https://x.com/p"], "elapsed": 5}])
    case = from_feedback.build(limit=10)[0]
    assert "do not contain" in case["expect"]["must_not_contain"]
    assert "refused instead of answering" in case["why"]


def test_a_short_answer_becomes_a_min_chars(logs):
    logs([_down("b", "why are there no job calls")],
         [{"id": "b", "answer": "No data.", "route": "web",
           "sources": ["https://x.com/p"], "elapsed": 5}])
    case = from_feedback.build(limit=10)[0]
    assert case["expect"]["min_chars"] >= 250


def test_an_uncited_sourced_route_becomes_a_min_sources(logs):
    logs([_down("c", "who is the CEO")],
         [{"id": "c", "answer": "x" * 500, "route": "web", "sources": [], "elapsed": 5}])
    case = from_feedback.build(limit=10)[0]
    assert case["expect"]["min_sources"] == 1


def test_a_preamble_is_forbidden_by_name(logs):
    logs([_down("d", "how to make money")],
         [{"id": "d", "answer": "You'll get a concise list of ways. " + "x" * 400,
           "route": "web", "sources": ["https://x.com/p"], "elapsed": 5}])
    case = from_feedback.build(limit=10)[0]
    assert "You'll get" in case["expect"]["must_not_contain"]


def test_a_user_note_is_carried_into_the_case(logs):
    logs([_down("e", "some question", note="answered about the wrong product")],
         [{"id": "e", "answer": "x" * 500, "route": "web",
           "sources": ["https://x.com/p"], "elapsed": 5}])
    assert "wrong product" in from_feedback.build(limit=10)[0]["why"]


def test_an_undiagnosable_downvote_is_flagged_for_a_human(logs):
    """
    Nothing measurable failed. The case still pins the question, and says
    plainly that it needs tightening rather than pretending to be a real check.
    """
    logs([_down("f", "a fine looking answer")],
         [{"id": "f", "answer": "x" * 900, "route": "web",
           "sources": ["https://x.com/p"], "elapsed": 5}])
    case = from_feedback.build(limit=10)[0]
    assert "TIGHTEN THIS CASE" in case["why"]


# --- Safety properties ----------------------------------------------------

def test_upvotes_are_ignored(logs):
    logs([{"id": "g", "ts": "", "query": "good one", "rating": "up", "note": ""}],
         [{"id": "g", "answer": "x", "route": "web", "sources": [], "elapsed": 1}])
    assert from_feedback.build(limit=10) == []


def test_a_question_already_in_the_curated_set_is_skipped(logs, tmp_path):
    (tmp_path / "curated.yaml").write_text(
        yaml.safe_dump([{"id": "existing", "question": "Why  no job calls?",
                         "expect": {}}]), encoding="utf-8")
    logs([_down("h", "why no job calls?")],
         [{"id": "h", "answer": "No.", "route": "web", "sources": [], "elapsed": 1}])
    assert from_feedback.build(limit=10) == [], "whitespace-normalised dedup failed"


def test_the_same_question_downvoted_twice_yields_one_case(logs):
    logs([_down("i", "repeat me"), _down("j", "repeat me")],
         [{"id": "i", "answer": "No.", "route": "web", "sources": [], "elapsed": 1},
          {"id": "j", "answer": "No.", "route": "web", "sources": [], "elapsed": 1}])
    assert len(from_feedback.build(limit=10)) == 1


def test_limit_is_respected(logs):
    fbk = [_down(str(i), f"question number {i}") for i in range(10)]
    inter = [{"id": str(i), "answer": "No.", "route": "web", "sources": [],
              "elapsed": 1} for i in range(10)]
    logs(fbk, inter)
    assert len(from_feedback.build(limit=3)) == 3


def test_generated_cases_are_valid_yaml_and_load_as_eval_cases(logs):
    logs([_down("k", "does this round-trip?")],
         [{"id": "k", "answer": "No.", "route": "web", "sources": [], "elapsed": 1}])
    cases = from_feedback.build(limit=10)
    reloaded = yaml.safe_load(yaml.safe_dump(cases, sort_keys=False))
    assert reloaded[0]["question"] == "does this round-trip?"
    assert isinstance(reloaded[0]["expect"], dict)
    assert reloaded[0]["id"].startswith("fb_")


def test_missing_logs_are_not_an_error(logs, tmp_path, monkeypatch):
    import feedback as fb
    monkeypatch.setattr(fb, "FEEDBACK_LOG", str(tmp_path / "nope.jsonl"))
    monkeypatch.setattr(fb, "INTERACTIONS_LOG", str(tmp_path / "nope2.jsonl"))
    assert from_feedback.build(limit=10) == []
