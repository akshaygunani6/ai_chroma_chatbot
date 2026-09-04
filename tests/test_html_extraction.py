"""
Content extraction: the failures that silently blanked whole pages.

Each test here is a live failure. All three produced HTTP 200 and an empty
answer, which is the worst possible shape for a bug: the pipeline reported
success at every stage and the only visible symptom was a vague answer.
"""
import re

import pytest

from utils import (clean_html, looks_like_html, looks_like_boilerplate,
                   _supported_encodings, HEADERS)


# --- Content-Encoding ------------------------------------------------------
# `Accept-Encoding: gzip, deflate, br` was hardcoded while the `brotli` package
# was absent, so httpx could not decode Brotli responses and returned the raw
# compressed bytes as `.text`. Measured live: HTTP 200, 41,637 bytes of binary,
# zero extracted characters, on three unrelated sites. Most CDNs prefer Brotli.

def test_only_decodable_encodings_are_advertised():
    advertised = {e.strip() for e in _supported_encodings().split(",")}
    assert {"gzip", "deflate"} <= advertised

    for module, token in (("brotli", "br"), ("zstandard", "zstd")):
        try:
            __import__(module)
        except ImportError:
            assert token not in advertised, (
                f"advertising {token!r} without {module} installed means every "
                f"server that uses it returns undecodable bytes")


def test_headers_use_the_computed_encoding_list():
    assert HEADERS["Accept-Encoding"] == _supported_encodings()


# --- Binary bodies ---------------------------------------------------------

def test_undecoded_compressed_bytes_are_not_treated_as_html():
    """
    The symptom that hid the bug: binary parses to zero tags, which reads
    downstream exactly like "this page was empty".
    """
    binary = "\x00\xb4\x00\x80\x1c\xcbY\xaf/\xe5\x11B\x845%{\xa26\x81" * 40
    assert not looks_like_html(binary)
    assert clean_html(binary) == ""


def test_real_html_is_recognised():
    assert looks_like_html("<html><body><p>Hello there friend</p></body></html>")


def test_plain_text_is_not_html():
    assert not looks_like_html("Just some prose with no markup at all.")


# --- Chrome removal must not delete the page -------------------------------
# Smashing Magazine serves `<body class="no-js no-ads no-panels articlepage">`.
# The chrome pattern matched "-ads" inside "no-ads" — the page declaring it has
# NO ads — and decomposed the entire body: 234,833 characters became "".

ARTICLE = """
<html><body class="no-js no-ads no-panels articlepage">
  <main>
    <h1>Design Principles</h1>
    <p>Design principles are shared agreements that help a team make decisions
       consistently when there is no obvious right answer to reach for.</p>
    <p>A good principle is one that can be disagreed with, because a principle
       nobody could argue against does not actually constrain any choice.</p>
  </main>
</body></html>
"""


def test_a_negated_chrome_class_does_not_delete_the_body():
    out = clean_html(ARTICLE)
    assert "shared agreements" in out
    assert "disagreed with" in out


@pytest.mark.parametrize("cls", [
    "no-ads", "no-banner", "hide-sidebar", "without-navbar", "disabled-popup",
])
def test_negations_are_never_read_as_chrome_markers(cls):
    html = ARTICLE.replace("no-js no-ads no-panels articlepage", cls)
    assert "shared agreements" in clean_html(html)


def test_structural_elements_are_never_chrome():
    """A class on <body> or <main> describes the page, not a menu."""
    html = ARTICLE.replace("<main>", '<main class="page-header">')
    assert "shared agreements" in clean_html(html)


def test_real_chrome_is_still_removed():
    """The guards must not disarm the thing chrome removal is for."""
    html = """
    <html><body>
      <div class="site-navbar"><a href="/a">Home</a><a href="/b">Products</a></div>
      <main><p>The actual article body, which is long enough to be kept by the
         extractor because it runs past the five-word minimum.</p></main>
      <div class="newsletter-signup"><p>Subscribe to our weekly newsletter now
         and never miss another update from us.</p></div>
    </body></html>"""
    out = clean_html(html)
    assert "actual article body" in out
    assert "never miss another update" not in out


def test_extraction_recovers_when_chrome_removal_is_too_greedy():
    """
    Any pattern precise enough to be useful will eventually match something
    structural on some site, so the heuristic must notice when it has deleted
    the page rather than returning "".
    """
    body = " ".join(f"Sentence number {i} carries enough words to be kept."
                    for i in range(80))
    html = f'<html><body><div id="promo-wrapper"><p>{body}</p></div></body></html>'
    out = clean_html(html)
    assert len(out) > 500, "greedy chrome removal emptied the page with no fallback"


# --- Tables and boilerplate (existing behaviour, still guarded) ------------

def test_tables_survive_extraction():
    html = """<html><body><main><table>
        <tr><th>Approach</th><th>Speed</th></tr>
        <tr><td>Traditional testing</td><td>Weeks to months</td></tr>
        <tr><td>Automated testing</td><td>Hours to days</td></tr>
      </table></main></body></html>"""
    out = clean_html(html)
    assert "Traditional testing" in out and "Weeks to months" in out


def test_empty_input_is_safe():
    assert clean_html("") == ""
    assert clean_html(None) == ""
    assert looks_like_boilerplate("") is True
