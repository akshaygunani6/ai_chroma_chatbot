"""
Tests for HTML content extraction.

clean_html and looks_like_boilerplate live in utils.py, which imports factory
(and therefore torch). They depend only on bs4/re/config, so they are extracted
by AST to keep these tests fast and dependency-free.
"""
import ast
import logging
import re

import pytest
from bs4 import BeautifulSoup

logging.disable(logging.CRITICAL)

_WANTED = {"clean_html", "looks_like_boilerplate", "_table_to_text",
           "_link_density", "_attr_text", "_CHROME_RE", "_BOILERPLATE_PHRASES",
           # clean_html's guards against the two failures that blanked whole
           # pages: undecodable response bodies, and chrome removal deleting
           # the document. Extracting clean_html without them raises NameError.
           "looks_like_html", "_NEVER_CHROME", "_NEGATED_CHROME_RE",
           # Headings are emitted as markdown and the <title> is prepended.
           # Missing this produced a NameError that the per-element
           # `except Exception: continue` swallowed silently — every block was
           # skipped and clean_html returned "" for all fixtures.
           "_HEADING_LEVELS"}


def _load():
    class _Cfg:
        NUMBER_REGEX = re.compile(r"\b(?:\d{1,3}(?:,\d{3})*|\d{4})\b")

    tree = ast.parse(open("utils.py", encoding="utf-8").read())
    ns = {"logging": logging, "re": re, "BeautifulSoup": BeautifulSoup,
          "config": _Cfg(), "List": list}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in _WANTED:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<utils>", "exec"), ns)
    return ns["clean_html"], ns["looks_like_boilerplate"]


clean_html, looks_like_boilerplate = _load()


# ---------------------------------------------------------------
# Navigation removal (the bug that produced the bad answer)
# ---------------------------------------------------------------
NAV_PAGE = """
<html><body>
  <div class="header-nav">
    <ul>
      <li><a href="/a">Best Low Risk Mutual Funds</a></li>
      <li><a href="/b">Best Fund of Funds (FOF)</a></li>
      <li><a href="/c">Invest in World's Best Brands</a></li>
      <li><a href="/d">Mutual Funds Better Than FD</a></li>
    </ul>
  </div>
  <div id="main-content">
    <p>A Systematic Investment Plan lets you invest a fixed amount at regular
       intervals into a mutual fund scheme, which smooths out market timing risk
       over a long horizon and builds discipline.</p>
  </div>
</body></html>
"""


def test_navigation_menu_is_stripped():
    """
    Regression: these exact strings were presented to a user as if they were
    fund names, because the page had no <nav> tag and the menu came through
    as <li> text.
    """
    out = clean_html(NAV_PAGE)
    for junk in ["Best Low Risk Mutual Funds", "Invest in World's Best Brands",
                 "Mutual Funds Better Than FD", "Best Fund of Funds"]:
        assert junk not in out, f"navigation item leaked into content: {junk}"


def test_real_content_survives_navigation_removal():
    assert "Systematic Investment Plan" in clean_html(NAV_PAGE)


@pytest.mark.parametrize("attr", [
    'class="site-nav"', 'class="main-menu"', 'id="footer"', 'class="sidebar"',
    'class="cookie-banner"', 'class="newsletter-subscribe"', 'class="social-share"',
    'class="breadcrumb"', 'id="pagination"',
])
def test_chrome_containers_are_removed_by_attribute(attr):
    html = f'<html><body><div {attr}><p>Chrome text that is long enough to survive filters.</p></div>' \
           f'<p>Genuine article body text that should definitely be kept here.</p></body></html>'
    out = clean_html(html)
    assert "Chrome text" not in out
    assert "Genuine article body" in out


def test_link_dense_list_items_are_dropped():
    html = """<html><body><ul>
      <li><a href="/1">Equity funds</a> <a href="/2">Debt funds</a> <a href="/3">Hybrid funds</a></li>
      </ul>
      <p>Equity funds invest predominantly in shares of listed companies and carry higher volatility.</p>
      </body></html>"""
    out = clean_html(html)
    assert "Equity funds invest predominantly" in out
    assert out.count("Hybrid funds") == 0


def test_link_dense_item_with_figures_is_kept():
    """A fund/stock row is often a link plus its numbers — that is content."""
    html = """<html><body><ul>
      <li><a href="/f">Motilal Oswal Midcap Fund Direct Growth</a> 24.16 percent five year return</li>
      </ul></body></html>"""
    assert "Motilal Oswal Midcap Fund" in clean_html(html)


# ---------------------------------------------------------------
# Tables (previously discarded entirely)
# ---------------------------------------------------------------
TABLE_PAGE = """
<html><body><table>
  <tr><th>Fund</th><th>5Y Return</th><th>Min SIP</th></tr>
  <tr><td>Motilal Oswal Midcap</td><td>24.16%</td><td>Rs 500</td></tr>
  <tr><td>HDFC Mid Cap</td><td>21.31%</td><td>Rs 100</td></tr>
</table></body></html>
"""


def test_tables_are_extracted():
    """
    Regression: find_all never looked at <table>, so every fund list, price
    table and comparison grid was silently discarded.
    """
    out = clean_html(TABLE_PAGE)
    assert "Motilal Oswal Midcap" in out
    assert "24.16%" in out
    assert "HDFC Mid Cap" in out


def test_table_rows_stay_on_one_line_each():
    rows = [l for l in clean_html(TABLE_PAGE).split("\n") if "Motilal" in l]
    assert len(rows) == 1
    assert "24.16%" in rows[0] and "Rs 500" in rows[0]


def test_tiny_tables_are_ignored():
    html = "<html><body><table><tr><td>a</td></tr></table><p>" + "Real prose here. " * 10 + "</p></body></html>"
    assert "Real prose" in clean_html(html)


# ---------------------------------------------------------------
# Duplication
# ---------------------------------------------------------------
def test_nested_containers_do_not_duplicate_text():
    html = """<html><body><section><article>
      <p>This paragraph appears exactly once in the extracted output text.</p>
    </article></section></body></html>"""
    assert clean_html(html).count("appears exactly once") == 1


def test_repeated_blocks_are_deduplicated():
    para = "<p>Identical repeated block of text that appears in several places.</p>"
    assert clean_html(f"<html><body>{para}{para}{para}</body></html>").count("Identical repeated") == 1


# ---------------------------------------------------------------
# Guards
# ---------------------------------------------------------------
@pytest.mark.parametrize("bad", ["", None, "not html at all", "<html></html>"])
def test_degenerate_input_returns_empty_string(bad):
    assert clean_html(bad) == ""


def test_plain_text_input_yields_nothing_rather_than_raising():
    """clean_html on already-cleaned text must not raise (it finds no tags)."""
    assert clean_html("Already cleaned plain text with no markup at all.") == ""


# ---------------------------------------------------------------
# looks_like_boilerplate
# ---------------------------------------------------------------
def test_navigation_only_text_is_boilerplate():
    nav = "\n".join(["Equity funds", "Debt funds", "Calculators", "About Us",
                     "Login", "1 Month", "3 Months", "1 Year"])
    assert looks_like_boilerplate(nav) is True


def test_prose_is_not_boilerplate():
    prose = ("A Systematic Investment Plan lets an investor commit a fixed sum at "
             "regular intervals, which averages the purchase price across market "
             "cycles and removes the need to time entry points. " * 4)
    assert looks_like_boilerplate(prose) is False


def test_a_data_table_counts_as_content_even_without_prose():
    """Tables carry the answer for finance queries; they must not be rejected."""
    table = "\n".join([
        "Fund | 5Y Return | Min SIP",
        "Motilal Oswal Midcap | 24.16% | Rs 500",
        "HDFC Mid Cap | 21.31% | Rs 100",
        "Nippon India Growth | 20.47% | Rs 100",
    ])
    assert looks_like_boilerplate(table) is False


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_empty_text_is_boilerplate(bad):
    assert looks_like_boilerplate(bad) is True


# ---------------------------------------------------------------
# Low-value domain penalty (search-result ranking)
# ---------------------------------------------------------------
def _domain_of_impl():
    """Load _domain_of from rag_core without importing the model stack."""
    from urllib.parse import urlparse as _up
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    ns = {"urlparse": _up, "logging": logging}
    for node in tree.body:
        if getattr(node, "name", None) == "_domain_of":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["_domain_of"]


domain_of = _domain_of_impl()


@pytest.mark.parametrize("url,expected", [
    ("https://www.instagram.com/p/DaxnuedEqX-/", "instagram.com"),
    ("https://play.google.com/store/apps/details?id=x", "play.google.com"),
    ("https://WWW.VALUERESEARCHONLINE.COM/funds/", "valueresearchonline.com"),
    ("https://mf.nipponindiaim.com/", "mf.nipponindiaim.com"),
    ("http://example.com:8080/path", "example.com"),
])
def test_domain_extraction(url, expected):
    assert domain_of(url) == expected


def test_low_value_domains_are_configured():
    """
    Regression: an Instagram post and a Play Store listing consumed two of five
    fetch slots on a finance query, while the sites holding the data were never
    reached.
    """
    import config
    for d in ("instagram.com", "play.google.com", "youtube.com", "tiktok.com"):
        assert d in config.LOW_VALUE_DOMAINS


def test_weak_domains_are_penalised_not_blocked():
    """A LinkedIn/Facebook company page once supplied a correct CEO answer."""
    import config
    assert "linkedin.com" in config.WEAK_DOMAINS
    assert "linkedin.com" not in config.LOW_VALUE_DOMAINS
    assert "facebook.com" not in config.LOW_VALUE_DOMAINS


# ---------------------------------------------------------------
# Structure: the title and the headings
# ---------------------------------------------------------------
# Both were discarded. The <title> is the single best identifier a page has —
# "NAT B: High Strength B Complex for Vitality & Wellness" names the product,
# its category and its purpose in eight words — and without it the contextual
# header had to GUESS the name from the URL slug, while the lexical channel had
# no product name to match at all (invariant 44).

TITLED = """<html><head><title>NAT B: High Strength B Complex | MegaWeCare</title></head>
<body><main>
  <h1>NAT B</h1>
  <h2>Dosage</h2>
  <p>Take one capsule daily with food, or as directed by your physician here.</p>
  <h3>Precautions</h3>
  <p>Consult a doctor before use if you are pregnant or taking other medicines.</p>
</main></body></html>"""


def test_the_page_title_is_kept():
    out = clean_html(TITLED)
    assert "NAT B" in out


def test_the_site_suffix_is_stripped_from_the_title():
    """CMSes append "| Brand" to every page; it adds nothing and repeats."""
    out = clean_html(TITLED)
    assert "MegaWeCare" not in out


def test_headings_become_markdown_with_their_level():
    out = clean_html(TITLED)
    assert "## Dosage" in out
    assert "### Precautions" in out


def test_a_short_heading_is_not_dropped_as_too_short():
    """
    Headings are a few words, so the "too short unless it carries a number"
    rule discarded most of them — and with them every signal of which section
    a chunk belongs to.
    """
    assert "Dosage" in clean_html(TITLED)


def test_the_title_is_not_duplicated_when_it_repeats_the_h1():
    html = ("<html><head><title>Nova C</title></head><body><main><h1>Nova C</h1>"
            "<p>Vitamin C with bioflavonoids for daily immune support use.</p>"
            "</main></body></html>")
    assert clean_html(html).count("Nova C") <= 2


def test_a_page_with_no_title_still_extracts():
    html = ("<html><body><main><p>Body text long enough to survive the "
            "filters applied during extraction.</p></main></body></html>")
    assert "Body text long enough" in clean_html(html)
