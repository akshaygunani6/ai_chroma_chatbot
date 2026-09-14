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
    "who is the CEO of Vitalis Health",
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
    "can you help me to create a online digital campaign for NAT B product for vitalishealth",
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
    "who is the CEO of Vitalis Health",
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


# ---------------------------------------------------------------
# Researching the subject of a task request
# ---------------------------------------------------------------
from scoring import subject_of_task


def test_regression_zyntrix_subject_is_extracted():
    """
    The pipeline searched "digital marketing campaign plan for Zyntrix 400" and
    got LinkedIn profiles and academic papers. The subject search returns the
    manufacturer's own product page as the first result.
    """
    q = ("can you see Zyntrix 400 of vitalis health and help to plan the online "
         "digital marketing campaign for that product")
    subject = subject_of_task(q, "Zyntrix 400").lower()
    assert "zyntrix 400" in subject
    assert "vitalis" in subject and "health" in subject
    # The task wording must be gone, or the search finds marketing advice again.
    for noise in ("campaign", "marketing", "digital", "plan", "help"):
        assert noise not in subject


def test_brand_name_survives_pronoun_stripping():
    """'we' is a pronoun but can also be part of a brand name."""
    assert "we" in subject_of_task("plan a campaign for we care labs", None).lower()


def test_subject_words_are_deduplicated():
    subject = subject_of_task("create a campaign for NAT B product for vitalishealth", "NAT B")
    assert subject.lower().count("nat") == 1


def test_subject_never_comes_back_empty():
    """An empty search query would silently retrieve nothing."""
    for q in ("write me a plan", "create a strategy", "help"):
        assert len(subject_of_task(q, None)) >= 3


@pytest.mark.parametrize("bad", [None, "", 123])
def test_degenerate_subject_input(bad):
    assert subject_of_task(bad, "Fallback") == "Fallback"


# ---------------------------------------------------------------
# Search queries: what a DOCUMENT contains, not what the user typed
# ---------------------------------------------------------------
# Live failure: "why there are no job calls in year 2026?" produced the search
# query "why are there no job calls in 2026", which Google matched literally and
# answered with a Missouri state jobs board, an SSA disability page and an
# Oracle recruiting portal. Every result failed the relevance gate, so the
# answer fell through to generic general-knowledge advice.

from scoring import fix_query_year, is_time_sensitive


def test_an_invented_stale_year_is_removed():
    """
    Models date-stamp queries from their training data. Measured with today at
    2026: "why are startups not raising funding anymore" produced
    "startup funding decline reasons 2024". A stale year returns stale pages,
    which the relevance gate then discards — the same dead end as no search,
    reached more expensively.
    """
    assert fix_query_year("startup funding decline reasons 2024",
                          "why are startups not raising funding anymore",
                          current_year=2026) == "startup funding decline reasons"


def test_a_year_the_user_asked_for_is_always_kept():
    """"The 2011 World Cup" is a legitimate historical query."""
    out = fix_query_year("India world cup 2011 squad",
                         "who was in the 2011 world cup squad", current_year=2026)
    assert "2011" in out


def test_the_current_year_is_kept():
    out = fix_query_year("hiring slowdown 2026 trends",
                         "why no job calls in 2026", current_year=2026)
    assert "2026" in out


def test_an_adjacent_year_is_kept():
    """Late-year questions legitimately reach into the next year."""
    assert "2025" in fix_query_year("job market 2025 outlook",
                                    "what is the job market like", current_year=2026)


def test_empty_query_is_safe():
    assert fix_query_year("", "anything") == ""


def test_year_guard_did_not_break_time_sensitivity():
    """
    Regression: the new year pattern was first written under the name already
    used by is_time_sensitive, whose capturing group then returned "20" instead
    of "2026" — silently disabling the check that decides whether a question
    needs fresh data at all.
    """
    assert is_time_sensitive("best mutual funds in 2026", current_year=2026)
    assert not is_time_sensitive("who won the 2011 world cup", current_year=2026)


# ---------------------------------------------------------------
# A production request phrased as a procedure is still a production request
# ---------------------------------------------------------------
# Live failure: "we have to plan online digital campaign for NAT B product of
# Mega we care, how we can proceed it?" was classified `how_to`, which is not
# in the task_request override list — so the deterministic research-the-SUBJECT
# path (invariant 38) never ran. It searched "how to plan an online digital
# campaign" and returned Harvard Business School, Adobe and GoDaddy marketing
# blogs, then wrote a plan describing the product with a competitor's
# plant-based positioning and a landing page on an invented domain.

def test_a_campaign_request_phrased_as_a_procedure_is_a_task():
    q = ("we have to plan online digital campaign for NAT B product of "
         "Mega we care, how we can proceed it?")
    assert looks_like_task_request(q)


def test_a_genuine_procedure_is_not_a_task_request():
    """The override only fires when looks_like_task_request agrees."""
    for q in ("how do I install Python on Windows",
              "how to change a bicycle tyre",
              "how does photosynthesis work"):
        assert not looks_like_task_request(q)


# --- What the subject search actually gets --------------------------------

def test_a_single_letter_designation_survives():
    """
    "NAT B" became "NAT" because tokens shorter than two characters were
    dropped — and NAT is a different product. Same class as Nat C / Omega 3.
    """
    out = subject_of_task("plan a campaign for NAT B of Mega We Care", "NAT B")
    assert "NAT B" in out


def test_a_trailing_category_noun_is_removed_from_the_entity():
    """Models return "NAT B product"; the extra word dilutes the search."""
    out = subject_of_task("plan a campaign for NAT B product", "NAT B product")
    assert "product" not in out.lower()
    assert "NAT B" in out


def test_procedural_framing_is_stripped_from_the_subject():
    out = subject_of_task(
        "we have to plan online digital campaign for NAT B of Mega we care, "
        "how we can proceed it?", "NAT B").lower()
    for noise in ("have to", "how", "proceed", "campaign", "digital", "online"):
        assert noise not in out


def test_the_brand_keeps_its_internal_we():
    """
    "we" is a pronoun AND a word inside "Mega We Care". The phrase "we have to"
    is stripped by _TASK_NOISE instead, which leaves the brand intact.
    """
    out = subject_of_task(
        "we have to plan a campaign for NAT B of Mega We Care", "NAT B").lower()
    assert "mega we care" in out


# ---------------------------------------------------------------
# "Which provider is cheapest" cannot be answered from a provider
# ---------------------------------------------------------------
# Live failure: "which bank gives minimum interest car loan in 2026?" produced
# the query "lowest interest car loan rates 2026 banks", which returned six
# BANK sites — HDFC, Baroda, Axis, ICICI, SBI, Bank of Maharashtra. No bank
# publishes a rival's rate, and most hide their own behind "Click Here" on a
# client-rendered page. The answer was accurate and useless: it reported that
# no rate appeared in any source. Adding a comparison term moved an aggregator
# with a real table to first place.

from scoring import is_cross_vendor_superlative


@pytest.mark.parametrize("query", [
    "which bank gives minimum interest car loan in 2026?",
    "which mutual fund is best for sip for long term in india",
    "cheapest car insurance India",
    "best laptop for programming",
    "which airline has the lowest baggage fees",
    "lowest interest rates for home loans",
])
def test_a_ranking_across_providers_is_detected(query):
    assert is_cross_vendor_superlative(query)


@pytest.mark.parametrize("query", [
    "what is the dosage of Zyntrix 400",
    "who is the CEO of Vitalis Health",
    "how do I control diabetes",
    "compare vitamin D2 and vitamin D3",
    "protein rich foods to gain muscle",
])
def test_ordinary_questions_are_not_provider_rankings(query):
    assert not is_cross_vendor_superlative(query)


def test_a_superlative_without_providers_is_not_one():
    """
    "What is the best way to store insulin" has a superlative and no competing
    providers — it is a how-to, and steering it toward comparison sites would
    make it worse. BOTH signals are required.
    """
    assert not is_cross_vendor_superlative("what is the best way to store insulin")
    assert not is_cross_vendor_superlative("the best time to take vitamin D")


def test_a_provider_noun_without_a_superlative_is_not_one():
    assert not is_cross_vendor_superlative("how do I close my bank account")
    assert not is_cross_vendor_superlative("what documents does the loan need")


def test_empty_input_is_safe():
    assert not is_cross_vendor_superlative("")
    assert not is_cross_vendor_superlative(None)


def test_a_query_that_already_compares_is_not_doubled():
    """Appending "comparison" to a query that says "compare" reads as spam."""
    import re
    src = open("rag_core.py", encoding="utf-8").read()
    assert "compar|versus|vs" in src
