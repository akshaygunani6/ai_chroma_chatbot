"""
Advisory questions: asking what to CHANGE, not what something IS.

The distinction decides the grounding contract, which is why it is made
deterministically rather than left to the model.

Live failure this file exists for:

    "what UI / UX principles or any feature or functionality we can add on
     this page <url> so that user can engage with us and give first party data"
 -> "The provided sources do not contain information on UI/UX principles or
     features to add to that page."

The page was fetched. The question was clear. The reply answered nothing,
because a lookup shape says "use only the context, and stop if it does not
answer" — and a product page never discusses its own design.
"""
import pytest

from scoring import (looks_like_advice_request, looks_like_task_request,
                     clarifying_question, INTENT_TYPES)


# --- Detection -------------------------------------------------------------

@pytest.mark.parametrize("query", [
    "what UI / UX principles or any feature or functionality we can add on this "
    "page https://example.com/p/x so that user can engage and give first party data",
    "how can we improve engagement on our website",
    "what features should we add to increase signups",
    "suggest ways to collect first party data",
    "ideas to increase conversion on the pricing page",
    "recommend improvements for the checkout flow",
    "how do we reduce drop-off at the second step",
    "what changes can we make to capture more emails",
])
def test_advisory_questions_are_detected(query):
    assert looks_like_advice_request(query)


@pytest.mark.parametrize("query", [
    "what is the dosage of Zyntrix 400",
    "who is the CEO of Vitalis Health",
    "which mutual fund is best for SIP in India",
    "compare Zyntrix 400 and Hepalin Forte",
    "what does this supplement improve",       # 'improve' as a lookup verb
    "when was the company founded",
    "explain what first party data means",
])
def test_lookups_are_not_mistaken_for_advice(query):
    """
    The costly false positive: relaxing grounding on a factual question would
    license invention. A lookup must stay strict.
    """
    assert not looks_like_advice_request(query)


def test_advice_is_registered_as_an_intent():
    assert "advice_request" in INTENT_TYPES


def test_production_requests_remain_task_requests():
    """'Write me a campaign' produces an artifact; it is not advice."""
    assert looks_like_task_request("help me create a campaign for Zyntrix 400")


# --- The grounding contract ------------------------------------------------

def test_advisory_prompt_inverts_the_grounding_contract():
    import prompts
    p = prompts.answer_system_prompt("advice_request", "2026-01-01", has_sources=True)
    assert "SITUATION, not the answer" in p
    assert "RECOMMENDATIONS are yours" in p
    assert "ONLY the provided context" not in p


def test_advisory_prompt_still_forbids_inventing_product_facts():
    """Invariant 39 is not relaxed: advice is free, product claims are not."""
    import prompts
    p = prompts.answer_system_prompt("advice_request", "2026-01-01", has_sources=True)
    assert "FACTS about the subject still come from the context" in p


def test_advice_shape_has_a_real_token_budget():
    """
    The shape is a (text, max_tokens) tuple. Omitting the number makes
    max_tokens_for return a CHARACTER of the prompt.
    """
    import prompts
    budget = prompts.max_tokens_for("advice_request")
    assert isinstance(budget, int) and budget >= 1500


# --- Clarifying questions --------------------------------------------------
# Asking costs the user a round trip and reads as evasion when the question was
# answerable, so this must stay rare and high-precision.

def test_asks_when_there_is_no_subject_at_all():
    q = clarifying_question("what should we add to improve engagement",
                            "advice_request", entity=None, has_context=False)
    assert q and "what should this be about" in q.lower()


def test_does_not_ask_when_a_url_was_given():
    """The user already said exactly what to look at."""
    assert clarifying_question(
        "what can we add to https://example.com/products/x to capture emails",
        "advice_request", entity=None, has_context=False) is None


def test_does_not_ask_when_a_name_was_given():
    assert clarifying_question("what should we add to the Zyntrix page",
                               "advice_request", entity=None, has_context=False) is None


def test_does_not_ask_when_intent_detection_found_the_subject():
    assert clarifying_question("what should we improve", "advice_request",
                               entity="Zyntrix 400", has_context=False) is None


def test_does_not_ask_when_there_is_context_to_work_from():
    """With the subject in hand, answer and state the assumption."""
    assert clarifying_question("what should we improve", "advice_request",
                               entity=None, has_context=True) is None


@pytest.mark.parametrize("intent", ["attribute_lookup", "fact_lookup",
                                    "comparison", "news_query", "open_question"])
def test_never_interrogates_on_a_lookup(intent):
    assert clarifying_question("what is it", intent, entity=None,
                               has_context=False) is None


# ---------------------------------------------------------------
# Advice needs something to be ABOUT
# ---------------------------------------------------------------
# `advice_request` conflated two very different questions, and only one has an
# artifact. Live failure: "what should i do to control diabetes" was labelled
# advice_request by the model; that intent lowers the relevance bar, so an
# ibuprofen product page cleared it, and the shape — which opens by describing
# "what the page does today" — produced a plan for adding a "Diabetes-Friendly
# Lifestyle" section to a painkiller's product page. Every step was coherent;
# the whole was absurd.

from scoring import has_advice_target


@pytest.mark.parametrize("query", [
    "what should i do to control diabetes",
    "how can i lose weight",
    "what should i eat for better sleep",
    "how do we reduce stress",
])
def test_personal_guidance_has_no_advice_target(query):
    assert not has_advice_target(query)


@pytest.mark.parametrize("query", [
    "what can we add to this page to capture emails",
    "how can we improve engagement on our website",
    "what should we add to the Zyntrix page",
    "what can we add on https://example.com/products/x",
    "how do we improve my config",
])
def test_a_concrete_artifact_is_detected(query):
    assert has_advice_target(query)


def test_pasted_code_is_an_artifact():
    assert has_advice_target("improve this:\nconst a = 1;\nfoo();\nbar();")


def test_a_capitalised_question_word_is_not_a_target():
    """"What" opening a sentence is not the name of a thing."""
    assert not has_advice_target("What should I do about high cholesterol")


def test_empty_input_is_safe():
    assert not has_advice_target("")
    assert not has_advice_target(None)
