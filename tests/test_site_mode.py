"""
Reading a site the user named in the question.

Regression: asked "what can we do to engage users on our website
https://www.vitalishealth.com", the pipeline sent that to Google, found nothing
relevant, and answered from general knowledge — having never opened the site it
was asked about. A URL in the question is an instruction to READ THAT SITE.
"""
import pytest

from scoring import extract_urls, asks_about_whole_site


# ---------------------------------------------------------------
# Finding the URL
# ---------------------------------------------------------------
@pytest.mark.parametrize("query,expected", [
    ("engage users on our website https://www.vitalishealth.com",
     "https://www.vitalishealth.com"),
    ("what does https://example.com/products sell?",
     "https://example.com/products"),
    ("check http://old-site.co.uk for me", "http://old-site.co.uk"),
])
def test_explicit_urls_are_found(query, expected):
    assert extract_urls(query)[0] == expected


@pytest.mark.parametrize("query,expected", [
    ("what does vitalishealth.com sell", "https://vitalishealth.com"),
    ("analyse www.example.org", "https://www.example.org"),
    ("look at shop.example.in/catalog", "https://shop.example.in/catalog"),
])
def test_bare_domains_count_as_urls(query, expected):
    """Users write domains without a scheme far more often than with one."""
    assert extract_urls(query)[0] == expected


def test_trailing_punctuation_is_not_part_of_the_url():
    assert extract_urls("see https://example.com/page.") == ["https://example.com/page"]
    assert extract_urls("is it vitalishealth.com?") == ["https://vitalishealth.com"]


def test_multiple_urls_are_returned_in_order():
    urls = extract_urls("compare https://a.com and https://b.com")
    assert urls == ["https://a.com", "https://b.com"]


def test_duplicate_urls_are_collapsed():
    assert len(extract_urls("https://a.com and again https://a.com")) == 1


def test_limit_is_respected():
    q = " ".join(f"https://site{i}.com" for i in range(10))
    assert len(extract_urls(q, limit=3)) == 3


# ---------------------------------------------------------------
# Not every question with a dot in it names a site
# ---------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "who is the CEO of Vitalis Health",
    "best mutual funds for SIP in india",
    "compare vitamin D2 and vitamin D3",
    "what is 3.5 percent of 200",
    "the fund returned 17.04 percent",
])
def test_ordinary_questions_yield_no_urls(query):
    """A false positive would send a normal question down the crawl path."""
    assert extract_urls(query) == []


@pytest.mark.parametrize("query", [
    "search google.com for me",
    "email it to gmail.com",
])
def test_reference_domains_are_not_crawl_targets(query):
    """These appear as references, not as 'go read this'."""
    assert extract_urls(query) == []


@pytest.mark.parametrize("bad", [None, "", 123, []])
def test_degenerate_input(bad):
    assert extract_urls(bad) == []


# ---------------------------------------------------------------
# Whole-site vs single-page scope
# ---------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "how can we engage users on our website",
    "what can I improve on my site",
    "audit this website for me",
    "review the whole site",
    "optimize our web site for conversions",
    "ideas for our homepage",
])
def test_whole_site_questions_are_detected(query):
    """The homepage alone cannot answer a question about the site as a whole."""
    assert asks_about_whole_site(query) is True


@pytest.mark.parametrize("query", [
    "who is the CEO of Vitalis Health",
    "what is the price of this product",
    "compare vitamin D2 and D3",
])
def test_narrow_questions_do_not_trigger_a_crawl(query):
    assert asks_about_whole_site(query) is False


@pytest.mark.parametrize("bad", [None, "", 123])
def test_degenerate_scope_input(bad):
    assert asks_about_whole_site(bad) is False


# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
def test_site_mode_is_enabled_by_default():
    import config
    assert config.SITE_MODE_ENABLED is True


def test_crawl_reads_more_than_the_homepage():
    import config
    assert config.SITE_CRAWL_PAGES >= 3
    # Discovery must offer more candidates than we read, so unreachable pages
    # can be skipped without a second discovery pass.
    assert config.SITE_DISCOVER_LIMIT > config.SITE_CRAWL_PAGES
