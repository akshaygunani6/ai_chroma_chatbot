"""
Generating the verified-answer memory from indexed pages.

`curated_qa` is the cheapest layer in the system — checked before retrieval,
before intent detection and before any API call, so a hit costs zero tokens.
It held TWO rows against a 3,191-chunk corpus. Meanwhile the knowledge graph
spent one LLM call per indexed page to answer roughly 1 question in 17.
`generate_faqs.py` is that budget, spent where hits are free.

Only the pure parts are covered here: parsing what a model returned, and the
two gates that decide whether an entry is fit to be served BEFORE retrieval.
Generation itself needs a model and belongs in a manual run.
"""
import json

import pytest

import generate_faqs as gf


# --- Parsing what the model returned --------------------------------------
# A bad page must never stop a 200-page run, so every shape below degrades to
# an empty list rather than raising.

def test_plain_json_is_parsed():
    raw = json.dumps({"faqs": [{"question": "What is Nova C?", "answer": "A vitamin C supplement."}]})
    assert gf._parse_faqs(raw) == [{"question": "What is Nova C?",
                                    "answer": "A vitamin C supplement."}]


def test_a_fenced_code_block_is_unwrapped():
    """Small local models fence their JSON far more often than hosted ones."""
    raw = '```json\n{"faqs": [{"question": "Q?", "answer": "A."}]}\n```'
    assert gf._parse_faqs(raw) == [{"question": "Q?", "answer": "A."}]


def test_json_with_prose_around_it_is_recovered():
    raw = 'Here you go:\n{"faqs": [{"question": "Q?", "answer": "A."}]}\nHope that helps!'
    assert gf._parse_faqs(raw) == [{"question": "Q?", "answer": "A."}]


def test_a_bare_list_is_accepted():
    assert gf._parse_faqs('[{"question": "Q?", "answer": "A."}]') == [
        {"question": "Q?", "answer": "A."}]


def test_entries_missing_a_half_are_dropped():
    raw = json.dumps({"faqs": [{"question": "Q?"}, {"answer": "A."},
                               {"question": " ", "answer": "A."},
                               {"question": "Real?", "answer": "Yes."}]})
    assert gf._parse_faqs(raw) == [{"question": "Real?", "answer": "Yes."}]


@pytest.mark.parametrize("junk", ["", None, "not json at all", "{}", '{"faqs": "nope"}'])
def test_junk_yields_no_entries_instead_of_raising(junk):
    assert gf._parse_faqs(junk) == []


def test_an_empty_faq_list_is_a_valid_answer():
    """A page that supports no good question must be allowed to say so."""
    assert gf._parse_faqs('{"faqs": []}') == []


# --- The gate: a stored question must NAME its subject --------------------

def test_a_question_that_names_something_is_kept():
    assert gf._names_its_subject("What is the dosage of Nova C?")
    assert gf._names_its_subject("How many countries does Mega We care operate in?")


def test_a_bare_question_is_refused():
    """
    `find_curated_answer` matches on embedding similarity and is gated by
    `same_subject` (invariant 50). A question naming nothing embeds close to
    every other bare question in the store and fails the term-overlap fallback
    against every real question — so it can only ever match the wrong thing.
    """
    assert not gf._names_its_subject("What is the dosage?")
    assert not gf._names_its_subject("How much?")


def test_a_long_specific_question_survives_without_a_proper_noun():
    """
    Not every good question contains a capital: "how do i apply for a home loan
    online" names no entity but is specific enough to match honestly.
    """
    assert gf._names_its_subject("how do i apply for a home loan online")


# --- Reassembling a page from its stored chunks ---------------------------

def test_contextual_headers_are_stripped_before_the_model_sees_the_page():
    """
    The header is retrieval scaffolding (invariant 44). Leaving it in invites
    the model to write questions about the bracketed line instead of the page.
    """
    text = gf._page_text(["[Nova C — vitalishealth.com]\nNova C provides vitamin C.",
                          "[Nova C — vitalishealth.com]\nTake one tablet daily."])
    assert "[Nova C —" not in text
    assert "Nova C provides vitamin C." in text
    assert "Take one tablet daily." in text


def test_repeated_chunks_are_not_fed_twice():
    """Chunks overlap by design; duplicated text wastes the page budget."""
    text = gf._page_text(["Same paragraph."] * 5)
    assert text.count("Same paragraph.") == 1


def test_the_page_budget_is_respected():
    text = gf._page_text([("x" * 500) + str(i) for i in range(100)], limit=1000)
    assert len(text) <= 1000


def test_an_empty_page_is_empty_not_an_error():
    assert gf._page_text([]) == ""
    assert gf._page_text(["", "   "]) == ""


# --- The verification bar -------------------------------------------------

def test_the_grounding_bar_is_stricter_than_the_live_one():
    """
    A promoted answer is served verbatim, before retrieval, with no sources to
    compare it against — nothing downstream ever re-examines it. It has to earn
    its place once, here, so the bar is higher than the live threshold.
    """
    import config
    assert gf.MIN_GROUNDING > config.GROUNDING_MIN_RATIO


def test_generation_can_be_pinned_to_an_unmetered_endpoint():
    """
    Offline generation has no latency requirement, so it has no business
    competing with live questions for a 200,000 token/day allowance
    (invariant 32). `providers=["local"]` restricts the chain for that call.
    """
    src = open("generate_faqs.py", encoding="utf-8").read()
    assert 'providers=["local"] if local_only else None' in src
    import llm, inspect
    assert "providers" in inspect.signature(llm.create).parameters
    assert "providers" in inspect.signature(llm.chat).parameters


def test_restricting_providers_never_widens_the_chain():
    """`providers` filters the configured chain; it cannot add to it."""
    src = open("llm.py", encoding="utf-8").read()
    assert "if providers and provider not in providers:" in src
