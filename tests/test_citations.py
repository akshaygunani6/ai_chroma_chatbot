"""
Tests for the streamed citation sanitizer in rag_core.

`_sanitize_citations` is pure and has no model dependencies, but it lives in
rag_core, which imports factory (and therefore torch + chromadb). The functions
are extracted by AST so these tests stay fast and dependency-free.
"""
import ast
import logging

import pytest

logging.disable(logging.CRITICAL)

_WANTED = {"_sanitize_citations", "_url_key", "_URL_RE", "_domain_of",
           "_BRACKET_OPEN", "_BRACKET_CLOSE", "_MAX_BRACKET_SPAN",
           # _sanitize_citations normalizes each chunk before parsing brackets.
           "normalize_text", "_UNICODE_FIXES", "_UNICODE_RE"}


def _load():
    import re as _re
    import typing as _t
    from urllib.parse import urlparse as _urlparse
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    # `_BARE_URL_RE` reaches rag_core as `from scoring import ...`, which is an
    # ImportFrom node this extractor does not execute. Supplied directly —
    # scoring is dependency-light, so importing it costs nothing.
    from scoring import _URL_IN_TEXT_RE as _bare
    ns = {"logging": logging, "re": _re, "urlparse": _urlparse,
          "_BARE_URL_RE": _bare,
          "Generator": _t.Generator, "Optional": _t.Optional, "List": _t.List}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            tgt = node.targets[0]
            name = getattr(tgt, "id", None)
        if name in _WANTED:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["_sanitize_citations"], ns["_url_key"]


sanitize, url_key = _load()


def run(chunks, allowed=None):
    """Feed chunks through the sanitizer and return the joined result."""
    return "".join(sanitize(iter(chunks), allowed_urls=allowed))


# ---------------------------------------------------------------
# placeholders get dropped
# ---------------------------------------------------------------
@pytest.mark.parametrize("placeholder", [
    "[source]", "【source】", "[1]", "[citation needed]", "[link]", "[ref]",
])
def test_placeholder_citations_are_removed(placeholder):
    assert run([f"Vivek Dhawan is the CEO. {placeholder}"]) == "Vivek Dhawan is the CEO. "


def test_regression_cjk_source_placeholder():
    """The exact output seen from gpt-oss-120b on a live query."""
    assert run(["Vivek Dhawan is the CEO of Vitalis Health. 【source】"]) == \
        "Vivek Dhawan is the CEO of Vitalis Health. "


# ---------------------------------------------------------------
# real citations survive, rewritten as compact links
# ---------------------------------------------------------------
@pytest.mark.parametrize("url,domain", [
    ("https://example.com/page", "example.com"),
    ("http://example.com", "example.com"),
    ("www.example.com", "example.com"),
    ("https://ph.linkedin.com/company/mega", "ph.linkedin.com"),
])
def test_real_citations_become_domain_links(url, domain):
    got = run([f"The CEO is X. [{url}]"])
    assert f"[{domain}]" in got, "citation should show the domain"
    assert url in got, "the underlying URL must still be there"
    assert got.startswith("The CEO is X.")


def test_citation_is_a_markdown_link():
    got = run(["Fact. [https://example.com/p]"])
    assert got == "Fact.  ([example.com](https://example.com/p))"


def test_bare_domain_gets_an_https_href():
    got = run(["Fact. [www.example.com]"])
    assert "(https://www.example.com)" in got


def test_mixed_real_and_placeholder():
    got = run(["A [https://a.com] and B [source] and C [https://c.com]"])
    assert "[a.com](https://a.com)" in got
    assert "[c.com](https://c.com)" in got
    assert "[source]" not in got


# ---------------------------------------------------------------
# repetition (regression: 12 bullets, same URL on every one)
# ---------------------------------------------------------------
URL = "https://www.healthline.com/nutrition/26-muscle-building-foods"


def test_same_source_on_every_bullet_is_cited_once():
    chunks = [f"- Item {i} — {i}g protein 【{URL}】\n" for i in range(12)]
    got = run(chunks)
    assert got.count("healthline.com](") == 1, "a repeated source should be cited once"
    for i in range(12):
        assert f"Item {i}" in got, "list content must survive"


def test_source_can_be_recited_after_a_different_one():
    got = run([f"A [{URL}] B [https://other.com/x] C [{URL}]"])
    assert got.count("healthline.com](") == 2
    assert got.count("other.com](") == 1


def test_consecutive_duplicates_collapse_but_content_is_kept():
    got = run([f"First [{URL}] second [{URL}] third [{URL}]"])
    assert got.count("healthline.com](") == 1
    assert "First" in got and "second" in got and "third" in got


# ---------------------------------------------------------------
# streaming behaviour
# ---------------------------------------------------------------
def test_bracket_split_across_chunks_is_still_dropped():
    assert run(["The CEO is X. [sou", "rce] Done."]) == "The CEO is X.  Done."


def test_url_split_across_chunks_is_still_kept():
    got = run(["See [https://ex", "ample.com/p] now"])
    assert "[example.com](https://example.com/p)" in got


def test_character_by_character_stream():
    got = run(list("X is Y. [source] Z [https://a.com]"))
    assert "[source]" not in got
    assert "[a.com](https://a.com)" in got
    assert got.startswith("X is Y.")


def test_unclosed_bracket_is_flushed_not_swallowed():
    assert run(["Answer continues [unterminated"]) == "Answer continues [unterminated"


def test_very_long_bracket_span_is_emitted_verbatim():
    long_inner = "x" * 250
    assert long_inner in run([f"start [{long_inner}] end"])


def test_empty_and_none_chunks_are_ignored():
    assert run(["a", "", "b"]) == "ab"


def test_plain_text_is_unchanged():
    text = "No brackets here at all, just prose.\n\nWith a newline."
    assert run([text]) == text


# ---------------------------------------------------------------
# fabricated-citation rejection (allowed_urls given)
# ---------------------------------------------------------------
SOURCES = ["https://www.facebook.com/VitalisHealthGlobal/"]


def test_regression_fabricated_url_is_dropped():
    """
    Seen live: the model cited vitalishealth.com while the only retrieved source
    was a facebook.com page.
    """
    got = run(["The CEO is Vivek Dhawan【https://www.vitalishealth.com/】"], allowed=SOURCES)
    assert got == "The CEO is Vivek Dhawan"


def test_citation_matching_a_retrieved_source_is_kept():
    got = run(["The CEO is X [https://www.facebook.com/VitalisHealthGlobal/]"], allowed=SOURCES)
    assert "facebook.com](" in got


@pytest.mark.parametrize("variant", [
    "https://facebook.com/VitalisHealthGlobal",
    "http://www.facebook.com/VitalisHealthGlobal/",
    "https://WWW.FACEBOOK.COM/vitalishealthglobal/",
])
def test_url_matching_tolerates_scheme_www_slash_and_case(variant):
    got = run([f"X [{variant}]"], allowed=SOURCES)
    assert "facebook.com](" in got, "an equivalent form of a real source must be kept"


def test_without_allowed_list_any_url_is_kept():
    got = run(["X [https://anything.example.com]"])
    assert "anything.example.com](" in got


def test_placeholder_still_dropped_when_allowed_list_present():
    assert run(["X [source]"], allowed=SOURCES) == "X "


# ---------------------------------------------------------------
# _url_key / _domain_of
# ---------------------------------------------------------------
@pytest.mark.parametrize("a,b", [
    ("https://example.com/p", "http://example.com/p"),
    ("https://www.example.com/p", "https://example.com/p"),
    ("https://example.com/p/", "https://example.com/p"),
])
def test_url_key_normalizes_equivalent_urls(a, b):
    assert url_key(a) == url_key(b)


def test_url_key_distinguishes_different_pages():
    assert url_key("https://example.com/a") != url_key("https://example.com/b")


# ---------------------------------------------------------------
# Bare URLs in prose were never checked at all
# ---------------------------------------------------------------
# Caught by the eval: a campaign plan cited https://shorturl.at/U5LZI — a link
# shortener the pipeline has never fetched, invented and printed as a source.
# The sanitizer only inspected URLs inside brackets, so a bare address
# mid-sentence passed through untouched.

ALLOWED = ["https://www.example.com/products/x"]


def test_a_bare_fabricated_url_is_dropped():
    out = run(["Landing page: https://shorturl.at/U5LZI for signups."],
              allowed=ALLOWED)
    assert "shorturl.at" not in out
    assert "Landing page:" in out


def test_a_bare_retrieved_url_survives():
    out = run([f"See {ALLOWED[0]} for details."], allowed=ALLOWED)
    assert "example.com/products/x" in out


def test_a_bare_url_split_across_chunks_is_still_checked():
    """Streaming splits tokens anywhere; a URL must not escape by straddling."""
    out = run(["Visit https://shor", "turl.at/ABC123 now."], allowed=ALLOWED)
    assert "shorturl.at" not in out


def test_bare_url_stripping_is_off_without_allowed_urls():
    """With nothing to check against, dropping every URL would be wrong."""
    out = run(["See https://anything.example/page"], allowed=None)
    assert "anything.example" in out


def test_prose_stays_readable_after_a_url_is_removed():
    out = run(["Book a call at https://fake.example/x and confirm."], allowed=ALLOWED)
    assert "Book a call at" in out and "and confirm." in out


# ---------------------------------------------------------------
# A BARE invented domain is the most dangerous citation of all
# ---------------------------------------------------------------
# `_URL_RE` requires "https://" or "www.", so an address written the way people
# actually write them walked straight through the stripper. Observed: a campaign
# plan told the reader to build a landing page on `megawecare.in/natb` — a
# domain that does not exist, for a company whose site is `.com`. It reads as a
# researched detail and would have been typed straight into a browser.

REAL = ["https://kh.example.com/en", "https://unilever.com"]


def test_a_bare_invented_domain_is_stripped():
    out = run(["URL: example.in/natb (hosted on the Indian domain)"], allowed=REAL)
    assert "example.in" not in out


def test_a_tld_swap_of_a_real_source_is_still_stripped():
    """The dangerous shape: a plausible sibling of a domain we DID retrieve."""
    out = run(["Build the page on example.in and example.co.ke"], allowed=REAL)
    assert "example.in" not in out and "example.co.ke" not in out


def test_a_bare_retrieved_domain_survives():
    out = run(["See kh.example.com/en for details"], allowed=REAL)
    assert "kh.example.com" in out


def test_ordinary_prose_is_not_mangled_by_bare_url_stripping():
    """
    The bare-domain pattern must not fire inside normal words — "total.income"
    once yielded total.in (invariant 72). Stripping that would corrupt prose.
    """
    text = "Total.income rose and x.commerce grew this quarter."
    out = run([text], allowed=REAL)
    assert "Total.income rose" in out and "x.commerce grew" in out


def test_a_filename_is_not_treated_as_a_domain():
    out = run(["Edit next.config.js and app.py to fix it"], allowed=REAL)
    assert "next.config.js" in out and "app.py" in out


# --- An answer that disowns its sources must not then list them ------------

def test_disclaiming_sources_clears_the_sources_block_too():
    """
    `_disclaims_its_sources` cleared `stats["sources"]` but not the local list
    the "**Sources:**" block is built from. Observed live: an answer ending
    "...is not established by the provided sources" followed by five URLs,
    while the provenance badge said 0 sources. One screen, two contradictory
    claims — and the reader is invited to go and trust five pages the answer
    has just disowned.
    """
    src = open("rag_core.py", encoding="utf-8").read()
    marker = 'logging.info("Answer disclaims its sources; clearing provenance.")'
    assert marker in src
    after = src[src.index(marker):src.index(marker) + 700]
    assert "sources = []" in after, (
        "clearing stats alone leaves _sources_block printing the disowned URLs")
    # And the block must still be guarded on that same list.
    assert "if not is_local and sources:" in src
