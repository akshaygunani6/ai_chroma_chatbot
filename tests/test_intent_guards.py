"""
Guards that stop a misparsed intent from ruining an answer.

Both regressions here were observed live on:
    "which is best mutual funds that give more return in July Month 2026 in india"
The LLM returned attribute="which", intent="attribute_lookup",
requires_realtime=false — so an open, time-bound question was answered in two
sentences from a static local corpus that could not possibly contain July 2026
data.
"""
import pytest

from scoring import clean_attribute, is_time_sensitive


# ---------------------------------------------------------------
# clean_attribute
# ---------------------------------------------------------------
@pytest.mark.parametrize("junk", [
    "which", "what", "who", "best", "top", "more", "most", "information",
    "data", "returns", "Which", "  BEST  ", "which?",
])
def test_question_words_are_not_attributes(junk):
    assert clean_attribute(junk) is None


@pytest.mark.parametrize("raw,expected", [
    ("CEO", "ceo"),
    ("date of birth", "date of birth"),
    ("market cap", "market cap"),
    ("  Spouse  ", "spouse"),
    ("founded year?", "founded year"),
])
def test_real_attributes_are_kept(raw, expected):
    assert clean_attribute(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("which fund", "fund"),
    ("what price", "price"),
    ("best return rate", "return rate"),
])
def test_leading_question_words_are_stripped(raw, expected):
    assert clean_attribute(raw) == expected


def test_a_whole_sentence_is_not_an_attribute():
    assert clean_attribute(
        "the mutual fund that gave the highest return during July of this year"
    ) is None


@pytest.mark.parametrize("bad", [None, "", "   ", 123, [], "?"])
def test_degenerate_attributes_return_none(bad):
    assert clean_attribute(bad) is None


# ---------------------------------------------------------------
# is_time_sensitive
# ---------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "which is best mutual funds that give more return in July Month 2026 in india",
    "top gaining stocks today",
    "latest news on inflation",
    "what is the current repo rate",
    "best performing funds this month",
    "sales figures for Q3",
    "how did markets do yesterday",
    "recent changes to tax rules",
    "upcoming IPOs",
    "returns in 2026",
])
def test_time_bound_queries_are_detected(query):
    assert is_time_sensitive(query, current_year=2026) is True


@pytest.mark.parametrize("query", [
    "who is the CEO of Mega We Care",
    "compare vitamin D2 and vitamin D3",
    "what is a systematic investment plan",
    "protein rich foods for muscle gain",
    "how do I open a demat account",
])
def test_timeless_queries_are_not_flagged(query):
    assert is_time_sensitive(query, current_year=2026) is False


def test_old_years_are_not_time_sensitive():
    """A settled historical fact does not need a live web search."""
    assert is_time_sensitive("who won the 2011 cricket world cup", current_year=2026) is False
    assert is_time_sensitive("2003 heatwave deaths in europe", current_year=2026) is False


def test_recent_years_are_time_sensitive():
    assert is_time_sensitive("fund returns 2026", current_year=2026) is True
    assert is_time_sensitive("fund returns 2025", current_year=2026) is True   # last year
    assert is_time_sensitive("fund returns 2024", current_year=2026) is False


@pytest.mark.parametrize("month", ["January", "feb", "March 2026", "Jul", "december"])
def test_month_names_are_time_sensitive(month):
    assert is_time_sensitive(f"best funds in {month}", current_year=2026) is True


@pytest.mark.parametrize("bad", [None, "", 123, []])
def test_degenerate_queries_are_not_time_sensitive(bad):
    assert is_time_sensitive(bad) is False


def test_march_the_verb_does_not_false_positive_on_unrelated_words():
    """Substring safety: 'marching', 'mayor', 'nowhere' must not match."""
    for q in ["marching band history", "who is the mayor of Delhi", "nowhere to be found"]:
        assert is_time_sensitive(q, current_year=2026) is False


# ---------------------------------------------------------------
# detect_country
# ---------------------------------------------------------------
from scoring import detect_country


@pytest.mark.parametrize("query,expected", [
    ("which mutual fund is best in india", "in"),
    ("top gaining stocks on the NSE today", "in"),
    ("nifty 50 index funds", "in"),
    ("best S&P 500 index fund", "us"),
    ("FTSE tracker funds in the UK", "gb"),
    ("ASX dividend stocks australia", "au"),
])
def test_country_is_inferred_from_the_question(query, expected):
    assert detect_country(query) == expected


def test_no_country_hint_returns_none():
    """Without a hint, search stays unbiased rather than guessing a market."""
    assert detect_country("what are the benefits of index funds") is None
    assert detect_country("how does compound interest work") is None


@pytest.mark.parametrize("bad", [None, "", 123, []])
def test_degenerate_country_input(bad):
    assert detect_country(bad) is None


def test_country_hint_does_not_match_inside_words():
    """
    Regression guard: substring matching would make 'indialog' or 'seusa'
    trigger a region filter and silently skew every result.
    """
    assert detect_country("indialogue platform review") is None


# ---------------------------------------------------------------
# Relevance gate calibration
# ---------------------------------------------------------------
def test_relevance_gate_sits_in_the_measured_gap():
    """
    Calibrated against the live corpus. On-topic queries scored +5.10 to +9.32;
    off-topic scored -2.32 (girl-psychology/momos) to -11.03 (capital of
    Mongolia). The threshold must separate those two clusters.

    The momos case is the one that matters: it scores -2.3 rather than -11
    because the corpus holds food and eating material, so a threshold tuned only
    on obviously-unrelated queries would let it through and the answer would be
    built from unrelated pages.
    """
    import config
    assert -2.32 < config.CE_RELEVANCE_MIN < 5.10, (
        "threshold must fall between the highest off-topic score and the "
        "lowest on-topic score measured on the real corpus"
    )


# ---------------------------------------------------------------
# task_request — "produce something for me"
# ---------------------------------------------------------------
from scoring import looks_like_task_request, INTENT_TYPES


@pytest.mark.parametrize("query", [
    "can you help me to create a online digital campaign for NAT B product for megawecare",
    "write me an email to customers",
    "draft a social media strategy",
    "can you write a blog post about vitamin D",
    "give me a content calendar",
    "marketing campaign for NAT B",
    "help me build a launch plan",
    "design an ad script for the new product",
])
def test_production_requests_are_detected(query):
    """
    Regression: the campaign request was classified attribute_lookup, whose
    shape caps the answer at two sentences. The user got two lines of generic
    marketing advice instead of a campaign.
    """
    assert looks_like_task_request(query) is True


@pytest.mark.parametrize("query", [
    "who is the CEO of Mega We Care",
    "best mutual funds in india",
    "what is a systematic investment plan",
    "how do I open a demat account",
    "compare vitamin D2 and vitamin D3",
    "what are the benefits of fish oil",
    "which stocks are performing well today",
])
def test_lookups_are_not_mistaken_for_production_requests(query):
    """A false positive would send a factual question down the deliverable path."""
    assert looks_like_task_request(query) is False


@pytest.mark.parametrize("bad", [None, "", 123, []])
def test_degenerate_task_input(bad):
    assert looks_like_task_request(bad) is False


def test_task_request_is_in_the_taxonomy():
    """The router dispatches on exact strings; the label must be canonical."""
    assert "task_request" in INTENT_TYPES


@pytest.mark.parametrize("alias", ["task", "creative", "draft", "plan", "advisory", "write"])
def test_task_aliases_normalize(alias):
    from scoring import normalize_intent
    assert normalize_intent(alias) == "task_request"
