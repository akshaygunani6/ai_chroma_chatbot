"""
Free web search, and the fallback that removes a silent ceiling.

Google CSE allows 100 queries/day on the free tier — a SECOND ceiling on this
product alongside the 200,000 LLM tokens/day, and reached sooner because every
web-routed question spends one. Its failure mode is silent: past the cap it
returns nothing, and every downstream stage then reports "nothing relevant
found" as though the web had no answer.
"""
import sys
import types

import pytest


@pytest.fixture
def utils_mod():
    import utils
    return utils


# --- Provider selection ---------------------------------------------------

def test_auto_prefers_google_and_does_not_call_the_fallback(utils_mod, monkeypatch):
    calls = []
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(utils_mod, "google_search_sync",
                        lambda *a, **k: [{"url": "https://g.example/1", "snippet": "s",
                                          "title": "t", "display_link": "g.example"}])
    monkeypatch.setattr(utils_mod, "duckduckgo_search_sync",
                        lambda *a, **k: calls.append(1) or [])
    out = utils_mod.web_search("q")
    assert out and out[0]["url"] == "https://g.example/1"
    assert calls == [], "DuckDuckGo must not be called when Google answered"


def test_auto_falls_back_when_google_returns_nothing(utils_mod, monkeypatch):
    """Quota exhausted looks exactly like 'no results'."""
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(utils_mod, "google_search_sync", lambda *a, **k: [])
    monkeypatch.setattr(utils_mod, "duckduckgo_search_sync",
                        lambda *a, **k: [{"url": "https://d.example/1", "snippet": "s",
                                          "title": "t", "display_link": "d.example"}])
    assert utils_mod.web_search("q")[0]["url"] == "https://d.example/1"


def test_auto_falls_back_when_google_raises(utils_mod, monkeypatch):
    """A missing API key raises rather than returning []."""
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "auto")
    def boom(*a, **k):
        raise RuntimeError("Google API key / CX not configured")
    monkeypatch.setattr(utils_mod, "google_search_sync", boom)
    monkeypatch.setattr(utils_mod, "duckduckgo_search_sync",
                        lambda *a, **k: [{"url": "https://d.example/1", "snippet": "s",
                                          "title": "t", "display_link": "d.example"}])
    assert utils_mod.web_search("q")[0]["url"] == "https://d.example/1"


def test_google_only_never_silently_changes_source(utils_mod, monkeypatch):
    calls = []
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "google")
    monkeypatch.setattr(utils_mod, "google_search_sync", lambda *a, **k: [])
    monkeypatch.setattr(utils_mod, "duckduckgo_search_sync",
                        lambda *a, **k: calls.append(1) or [])
    assert utils_mod.web_search("q") == []
    assert calls == []


def test_duckduckgo_only_never_calls_google(utils_mod, monkeypatch):
    calls = []
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "duckduckgo")
    monkeypatch.setattr(utils_mod, "google_search_sync",
                        lambda *a, **k: calls.append(1) or [])
    monkeypatch.setattr(utils_mod, "duckduckgo_search_sync", lambda *a, **k: [])
    utils_mod.web_search("q")
    assert calls == [], "no API key should be required in duckduckgo mode"


# --- Result shape and degradation ----------------------------------------

def test_a_missing_ddgs_package_is_not_fatal(utils_mod, monkeypatch):
    """Optional dependencies must never become load-bearing (invariant 7)."""
    monkeypatch.setitem(sys.modules, "ddgs", None)
    assert utils_mod.duckduckgo_search_sync("q") == []


def test_results_use_the_same_shape_as_google(utils_mod, monkeypatch):
    """The two providers must be interchangeable for every downstream stage."""
    fake = types.SimpleNamespace()

    class FakeDDGS:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def text(self, q, **kw):
            return [{"href": "https://example.com/a", "title": "T", "body": "B"}]

    fake.DDGS = FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", fake)
    out = utils_mod.duckduckgo_search_sync("q")
    assert out == [{"url": "https://example.com/a", "snippet": "B",
                    "title": "T", "display_link": "example.com"}]


def test_region_and_freshness_are_passed_through(utils_mod, monkeypatch):
    seen = {}
    fake = types.SimpleNamespace()

    class FakeDDGS:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def text(self, q, **kw):
            seen.update(kw)
            return []

    fake.DDGS = FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", fake)
    utils_mod.duckduckgo_search_sync("q", country="in", date_restrict="m6")
    assert seen.get("region") == "in-en"
    # Google's m6 has no DDG equivalent finer than "m"; never narrow further.
    assert seen.get("timelimit") == "m"


def test_a_ddg_failure_degrades_to_empty(utils_mod, monkeypatch):
    fake = types.SimpleNamespace()

    class FakeDDGS:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def text(self, q, **kw):
            raise RuntimeError("rate limited")

    fake.DDGS = FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", fake)
    assert utils_mod.duckduckgo_search_sync("q") == []


# --- Visibility: which engine answered ------------------------------------
# Without this the fallback is invisible. Two identical-looking answers can
# come from different search engines, and "why did this answer change?" has no
# visible explanation.

def test_results_are_tagged_with_the_provider_that_found_them(utils_mod, monkeypatch):
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(utils_mod, "google_search_sync",
                        lambda *a, **k: [{"url": "https://g/1", "snippet": "s",
                                          "title": "t", "display_link": "g"}])
    assert utils_mod.web_search("q")[0]["provider"] == "google"


def test_fallback_results_are_tagged_duckduckgo(utils_mod, monkeypatch):
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(utils_mod, "google_search_sync", lambda *a, **k: [])
    monkeypatch.setattr(utils_mod, "duckduckgo_search_sync",
                        lambda *a, **k: [{"url": "https://d/1", "snippet": "s",
                                          "title": "t", "display_link": "d"}])
    out = utils_mod.web_search("q")
    assert out[0]["provider"] == "duckduckgo"


def test_every_result_carries_the_tag_not_just_the_first(utils_mod, monkeypatch):
    monkeypatch.setattr(utils_mod.config, "SEARCH_PROVIDER", "duckduckgo")
    monkeypatch.setattr(utils_mod, "duckduckgo_search_sync",
                        lambda *a, **k: [{"url": f"https://d/{i}", "snippet": "s",
                                          "title": "t", "display_link": "d"}
                                         for i in range(3)])
    assert all(r["provider"] == "duckduckgo" for r in utils_mod.web_search("q"))


def test_the_ui_knows_a_label_for_every_provider_web_search_can_emit():
    """A provider with no style entry would render as a raw slug."""
    import re, pathlib
    src = pathlib.Path("streamlit_app.py").read_text(encoding="utf-8")
    block = re.search(r"SEARCH_PROVIDER_STYLE = \{(.*?)\}", src, re.DOTALL).group(1)
    for name in ("google", "duckduckgo"):
        assert f'"{name}"' in block
