"""
The snippet-first shortcut.

Reading five pages costs 12-30s. For "who is the CEO of X" the answer is usually
already in the search snippet, and confirming what we can already see is latency
the user feels on every question.

The safety argument matters more than the speed one: snippet-only SYNTHESIS was
this project's original quality bug (invariant 4) — 160 characters cannot support
a written answer. This shortcut never writes prose from snippets. It runs the
strict extractor, which must quote its evidence verbatim from the snippet text;
anything else falls through to the full page read.
"""
import ast
import logging
import re

import pytest

logging.disable(logging.CRITICAL)


def _load():
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())

    class _Cfg:
        SNIPPET_FIRST_ENABLED = True
        SNIPPET_MAX_QUERY_WORDS = 14

    ns = {"re": re, "logging": logging, "config": _Cfg()}
    wanted = {"_snippets_may_suffice", "_subject_hint",
              "_SNIPPET_ELIGIBLE_INTENTS", "_NEEDS_DEPTH_RE"}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["_snippets_may_suffice"], ns["_subject_hint"], ns["_Cfg"] if False else ns


may_suffice, subject_hint, NS = _load()


def intent(kind="attribute_lookup", realtime=False):
    return {"intent_type": kind, "requires_realtime": realtime,
            "entity": "X", "attribute": "CEO"}


# ---------------------------------------------------------------
# Eligible: short, single-fact questions
# ---------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "who is the CEO of Vitalis Health",
    "what is the capital of Mongolia",
    "when was Vitalis Health founded",
    "Zyntrix 400 active ingredient",
])
def test_short_factual_questions_can_use_snippets(query):
    assert may_suffice(query, intent()) is True


# ---------------------------------------------------------------
# Not eligible: anything a snippet cannot carry
# ---------------------------------------------------------------
@pytest.mark.parametrize("kind", [
    "comparison", "recommendation", "how_to", "task_request",
    "news_query", "definition", "open_question",
])
def test_only_single_fact_intents_qualify(kind):
    """A comparison or a campaign cannot come out of 160 characters."""
    assert may_suffice("who is the CEO of X", intent(kind)) is False


@pytest.mark.parametrize("query", [
    "compare vitamin D2 and vitamin D3",
    "best mutual funds in india",
    "top 5 protein foods",
    "how do I open a demat account",
    "why is the sky blue",
    "explain systematic investment plans",
    "list all the side effects",
    "pros and cons of index funds",
])
def test_depth_words_force_a_full_read(query):
    """These need figures, several items, or reasoning over a whole page."""
    assert may_suffice(query, intent()) is False


def test_realtime_questions_never_use_snippets():
    """Prices and rankings move; a cached snippet may be stale."""
    assert may_suffice("gold price today", intent(realtime=True)) is False


def test_long_questions_fall_through():
    """A long question carries more conditions than a snippet can satisfy."""
    long_q = " ".join(["what"] * 20)
    assert may_suffice(long_q, intent()) is False


def test_shortcut_can_be_disabled():
    import types
    saved = NS["config"].SNIPPET_FIRST_ENABLED
    NS["config"].SNIPPET_FIRST_ENABLED = False
    try:
        assert may_suffice("who is the CEO of X", intent()) is False
    finally:
        NS["config"].SNIPPET_FIRST_ENABLED = saved


@pytest.mark.parametrize("bad", ["", None])
def test_degenerate_query(bad):
    # Must not raise; an empty query simply is not snippet-eligible material.
    assert may_suffice(bad, intent()) in (True, False)


# ---------------------------------------------------------------
# subject hint
# ---------------------------------------------------------------
def test_subject_hint_summarises_the_question():
    hint = subject_hint("who is the chief executive of Vitalis Health")
    assert "Mega" in hint or "executive" in hint
    assert len(hint.split()) <= 6


def test_subject_hint_never_empty():
    assert subject_hint("") == "answer"
    assert subject_hint(None) == "answer"


# ---------------------------------------------------------------
# Configuration sanity
# ---------------------------------------------------------------
def test_config_defaults_are_conservative():
    import config
    assert config.SNIPPET_FIRST_ENABLED is True
    # Enough snippets to find the fact, few enough to stay a cheap call.
    assert 3 <= config.SNIPPET_CANDIDATES <= 10
    assert 8 <= config.SNIPPET_MAX_QUERY_WORDS <= 20
