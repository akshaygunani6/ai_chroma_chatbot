"""
Answering for the reader's market.

Live failure: a user in India asked a question that named no country and got a
UK answer. Setting Google's `gl` biases which PAGES come back; it does nothing
about how the answer is WRITTEN, and with no sources at all (the
general-knowledge path) nothing but the prompt stops the model defaulting to
whichever market its training data leans towards.
"""
import importlib

import pytest

import prompts
from scoring import detect_country, region_for, region_description

TODAY = "2026-09-07"


# --- Which market ---------------------------------------------------------

def test_a_country_named_in_the_question_always_wins():
    """
    Someone in India asking about the US market means it. Overriding that would
    be worse than having no default at all.
    """
    assert region_for("best stocks in the USA right now", default="in") == "us"
    assert region_for("FTSE outlook", default="in") == "gb"


def test_the_deployment_market_applies_when_none_is_named():
    assert region_for("which stocks are doing well today", default="in") == "in"


def test_no_default_and_no_mention_yields_nothing():
    """The product cannot know where it is deployed; it must not guess."""
    assert region_for("which stocks are doing well today") is None
    assert region_for("which stocks are doing well today", default="") is None


def test_detect_country_is_unchanged_by_the_default():
    assert detect_country("nifty and sensex today") == "in"
    assert detect_country("which stocks are doing well") is None


# --- How it reaches the model --------------------------------------------

def test_region_description_names_market_and_currency():
    desc = region_description("in")
    assert "India" in desc and "INR" in desc


def test_unknown_or_missing_code_yields_no_claim():
    """Better to omit the line than assert a market we cannot name."""
    assert region_description(None) == ""
    assert region_description("") == ""
    assert region_description("zz") == ""


def test_region_rule_reaches_the_answer_prompt():
    p = prompts.answer_system_prompt("recommendation", TODAY, has_sources=True,
                                     region=region_description("in"))
    assert "India" in p
    assert "REGION:" in p
    assert "Name the currency on every amount" in p


def test_region_rule_reaches_the_general_knowledge_prompt():
    """
    The path that matters most: with no sources, the prompt is the only thing
    holding the answer to the right market.
    """
    p = prompts.general_knowledge_prompt("which stocks are doing well", TODAY,
                                         "recommendation",
                                         region=region_description("in"))
    assert "India" in p and "REGION:" in p


def test_no_region_adds_nothing_to_either_prompt():
    a = prompts.answer_system_prompt("recommendation", TODAY, has_sources=True)
    g = prompts.general_knowledge_prompt("q", TODAY, "recommendation")
    assert "REGION:" not in a and "REGION:" not in g


def test_the_rule_forbids_silently_using_another_market():
    p = prompts.answer_system_prompt("recommendation", TODAY, has_sources=True,
                                     region=region_description("in"))
    assert "do not silently present" in p.lower()


def test_a_named_country_still_overrides_inside_the_prompt():
    p = prompts.answer_system_prompt("fact_lookup", TODAY, has_sources=True,
                                     region=region_description("in"))
    assert "overrides this entirely" in p


# --- Configuration --------------------------------------------------------

def test_user_country_is_empty_by_default_and_configurable(monkeypatch):
    """
    The DEFAULT must be empty — the product cannot know where it is deployed
    (invariant 52). Asserted with the variable explicitly unset, because a
    deployment that has set it in `.env` is not a failing product; an earlier
    version of this test read the ambient environment and started failing the
    moment the setting was correctly adopted.
    """
    import config as config_mod

    monkeypatch.delenv("USER_COUNTRY", raising=False)
    monkeypatch.delenv("SEARCH_COUNTRY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    assert importlib.reload(config_mod).USER_COUNTRY == ""

    monkeypatch.setenv("USER_COUNTRY", "IN")
    reloaded = importlib.reload(config_mod)
    try:
        assert reloaded.USER_COUNTRY == "in"
        # Search follows the same market unless pinned separately.
        assert reloaded.SEARCH_COUNTRY == "in"
    finally:
        monkeypatch.delenv("USER_COUNTRY")
        importlib.reload(config_mod)


def test_search_country_can_differ_from_the_answer_market(monkeypatch):
    import config as config_mod
    monkeypatch.setenv("USER_COUNTRY", "in")
    monkeypatch.setenv("SEARCH_COUNTRY", "us")
    reloaded = importlib.reload(config_mod)
    try:
        assert reloaded.USER_COUNTRY == "in" and reloaded.SEARCH_COUNTRY == "us"
    finally:
        monkeypatch.delenv("USER_COUNTRY")
        monkeypatch.delenv("SEARCH_COUNTRY")
        importlib.reload(config_mod)


@pytest.mark.parametrize("code", ["in", "us", "gb", "ke", "ph", "ng", "vn", "ae"])
def test_every_supported_market_has_a_name_and_currency(code):
    desc = region_description(code)
    assert desc and "currency:" in desc


def test_the_region_rule_forbids_inventing_a_local_domain():
    """
    Localising an ADDRESS is fabrication, not localisation. With the reader in
    India, a campaign plan instructed them to build a landing page on
    `megawecare.in` — a domain that does not exist, for a company whose site
    is `.com`.
    """
    p = prompts.answer_system_prompt("task_request", TODAY, has_sources=True,
                                     region=region_description("in"))
    assert "Localise CONTENT, never ADDRESSES" in p
    assert "verbatim in the context" in p
