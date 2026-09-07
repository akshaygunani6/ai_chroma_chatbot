"""
A refusal is not an answer.

`_looks_like_refusal` lives in rag_core, which imports the model stack, so it is
extracted by AST — same approach as test_extraction.py.
"""
import ast
import re

import pytest


def _load():
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    ns = {"re": re}
    wanted = {"_looks_like_refusal", "_REFUSAL_RE", "_REFUSAL_PEEK_CHARS"}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["_looks_like_refusal"], ns["_REFUSAL_PEEK_CHARS"]


looks_like_refusal, PEEK = _load()


# The live failure: query-driven indexing had filled the corpus with pages
# sharing vocabulary with the question — a grief blog, an anime-feminism essay,
# an Instagram post. Local similarity scored 0.784, the relevance gate passed
# them, and the model correctly reported that none of them answered the
# question. That refusal became the answer: 92 characters, 8 irrelevant sources.

@pytest.mark.parametrize("text", [
    "No evidence in the provided sources explains why girls specifically like momos.",
    "The provided sources do not contain information on UI/UX principles.",
    "The sources don't contain any details about this product.",
    "No specific principles are listed in the retrieved pages.",
    "I could not find this in the sources.",
    "That information is not mentioned in the provided context.",
])
def test_refusals_are_recognised(text):
    assert looks_like_refusal(text)


@pytest.mark.parametrize("text", [
    "Zyntrix 400 contains ibuprofen 400 mg and is taken up to three times daily.",
    "Take one capsule three times daily with meals.",
    "The best option is freelancing, which pays $10-20 per hour.",
])
def test_real_answers_are_not_refusals(text):
    assert not looks_like_refusal(text)


def test_a_long_answer_that_notes_a_gap_is_still_an_answer():
    """
    Only SHORT output counts. A thorough answer that mentions one missing
    detail must not be thrown away and re-generated from general knowledge.
    """
    body = ("Zyntrix 400 is an ibuprofen analgesic. " * 12 +
            "Pricing is not mentioned in the provided sources.")
    assert len(body) > PEEK
    assert not looks_like_refusal(body)


def test_empty_text_is_not_a_refusal():
    assert not looks_like_refusal("")
    assert not looks_like_refusal(None)


def test_peek_window_is_small_enough_to_stay_invisible():
    """Held-back text delays the first visible token; keep it modest."""
    assert 150 <= PEEK <= 600


# ---------------------------------------------------------------
# Disclaiming sources must also drop them as provenance
# ---------------------------------------------------------------
# Live: the momos answer correctly opened "the assumption ... is not
# established in the provided sources", then answered the real question well —
# while eight irrelevant URLs stayed attached to it as provenance. Invariant 26
# is explicit that those must be cleared; showing pages the answer has just
# disowned is worse than showing none.

def _load_disclaim():
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    ns = {"re": re}
    wanted = {"_disclaims_its_sources", "_DISCLAIMS_SOURCES_RE", "_REFUSAL_PEEK_CHARS"}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["_disclaims_its_sources"]


disclaims = _load_disclaim()


@pytest.mark.parametrize("text", [
    'The assumption that "girls" have a specific psychology for liking momos '
    'is not established in the provided sources.',
    "This claim is not supported by the retrieved pages.",
    "There is no evidence in the provided sources for that.",
    "That question is not addressed in the given documents.",
])
def test_disclaimers_are_detected(text):
    assert disclaims(text)


@pytest.mark.parametrize("text", [
    "Zyntrix 400 contains ibuprofen 400 mg, per the product page.",
    "The sources give a dosage of one capsule three times daily.",
    "Freelancing pays $10-20 per hour according to the retrieved guides.",
])
def test_a_grounded_answer_keeps_its_sources(text):
    assert not disclaims(text)


def test_a_gap_noted_late_does_not_drop_provenance():
    """
    Only the opening counts. A long grounded answer that mentions one missing
    detail at the end is still sourced by everything it did use.
    """
    body = ("Zyntrix 400 is an ibuprofen analgesic taken up to three times daily. " * 8
            + "Pricing is not established in the provided sources.")
    assert not disclaims(body)


def test_empty_is_safe():
    assert not disclaims("")
    assert not disclaims(None)
