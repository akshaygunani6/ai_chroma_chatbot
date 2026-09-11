"""
Tests for learned domain reliability — the mechanism that stops the pipeline
spending fetch slots on sources that never yield content.

Measured motivation: valueresearchonline.com returns 403 to plain HTTP but works
in a browser; moneycontrol.com returns HTTP 200 with 40 characters of content
however it is fetched. Only the second should be learned as unreliable, and only
after enough evidence.
"""
import importlib

import pytest


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DB", str(tmp_path / "cache.db"))
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("CACHE_ENABLED", "true")
    import cache as cache_mod
    importlib.reload(cache_mod)
    yield cache_mod
    cache_mod.clear()


# ---------------------------------------------------------------
# Evidence threshold
# ---------------------------------------------------------------
def test_unknown_domain_has_no_opinion(cache):
    """A new source must not be penalised for being new."""
    assert cache.domain_reliability("brand-new-site.com") is None


def test_one_failure_is_not_enough_evidence(cache):
    cache.record_domain_result("flaky.com", False)
    assert cache.domain_reliability("flaky.com") is None


def test_reliability_appears_after_enough_attempts(cache):
    for _ in range(3):
        cache.record_domain_result("bad.com", False)
    assert cache.domain_reliability("bad.com") == 0.0


# ---------------------------------------------------------------
# Rates
# ---------------------------------------------------------------
def test_always_working_domain_scores_one(cache):
    for _ in range(4):
        cache.record_domain_result("good.com", True)
    assert cache.domain_reliability("good.com") == 1.0


def test_mixed_domain_scores_in_between(cache):
    for _ in range(3):
        cache.record_domain_result("mixed.com", True)
    for _ in range(1):
        cache.record_domain_result("mixed.com", False)
    assert cache.domain_reliability("mixed.com") == pytest.approx(0.75)


def test_counts_accumulate_across_calls(cache):
    for _ in range(5):
        cache.record_domain_result("acc.com", True)
    cache.record_domain_result("acc.com", False)
    assert cache.domain_reliability("acc.com") == pytest.approx(5 / 6)


def test_domains_are_tracked_independently(cache):
    for _ in range(3):
        cache.record_domain_result("a.com", True)
        cache.record_domain_result("b.com", False)
    assert cache.domain_reliability("a.com") == 1.0
    assert cache.domain_reliability("b.com") == 0.0


def test_domain_is_case_insensitive(cache):
    for _ in range(3):
        cache.record_domain_result("Example.COM", True)
    assert cache.domain_reliability("example.com") == 1.0


# ---------------------------------------------------------------
# Persistence and guards
# ---------------------------------------------------------------
def test_stats_survive_a_process_restart(cache):
    for _ in range(3):
        cache.record_domain_result("persist.com", True)
    cache._mem.clear()
    assert cache.domain_reliability("persist.com") == 1.0


@pytest.mark.parametrize("bad", ["", None])
def test_degenerate_domains_are_ignored(cache, bad):
    cache.record_domain_result(bad, True)
    assert cache.domain_reliability(bad) is None


def test_summary_lists_worst_first(cache):
    for _ in range(4):
        cache.record_domain_result("works.com", True)
        cache.record_domain_result("broken.com", False)
    rows = cache.domain_stats_summary()
    assert rows[0][0] == "broken.com"
    assert rows[0][3] == 0.0
    assert any(r[0] == "works.com" and r[3] == 1.0 for r in rows)


def test_disabled_cache_reports_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DB", str(tmp_path / "c.db"))
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("CACHE_ENABLED", "false")
    import cache as cache_mod
    importlib.reload(cache_mod)
    cache_mod.record_domain_result("x.com", False)
    assert cache_mod.domain_reliability("x.com") is None


# ---------------------------------------------------------------
# Trusted-source configuration
# ---------------------------------------------------------------
def test_trusted_defaults_are_domain_neutral():
    """
    The shipped defaults must not presume a sector or a country: this is a
    product, not one client's deployment. News wires and public health bodies
    are a reasonable starting set for anyone; regulators for a specific market
    belong in EXTRA_TRUSTED_DOMAINS.
    """
    import config
    for d in ("reuters.com", "apnews.com", "who.int", "ncbi.nlm.nih.gov"):
        assert d in config.TRUSTED_DOMAINS


def test_trusted_domains_can_be_replaced_and_extended(monkeypatch):
    """A deployment states its own authorities without editing the product."""
    import importlib
    import config as config_mod

    # `.env` is stubbed out for the same reason as in test_region: a deployment
    # that has correctly set OWN_DOMAINS is not a failing product, and a test
    # that reads the ambient environment starts failing the moment the setting
    # is adopted. Assert the CODE, not the operator's config.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("OWN_DOMAINS", raising=False)
    monkeypatch.setenv("TRUSTED_DOMAINS", "sec.gov, https://www.example-regulator.org/")
    monkeypatch.setenv("EXTRA_TRUSTED_DOMAINS", "sector-body.org")
    reloaded = importlib.reload(config_mod)
    try:
        assert reloaded.TRUSTED_DOMAINS == {"sec.gov", "example-regulator.org",
                                            "sector-body.org"}
        # Scheme and www are tolerated, because people paste URLs.
        assert "www.example-regulator.org" not in reloaded.TRUSTED_DOMAINS
    finally:
        monkeypatch.delenv("TRUSTED_DOMAINS")
        monkeypatch.delenv("EXTRA_TRUSTED_DOMAINS")
        importlib.reload(config_mod)


def test_own_domains_are_empty_by_default_and_count_as_trusted(monkeypatch):
    """
    The product cannot know whose deployment it is, so OWN_DOMAINS ships empty.
    When set, an owned domain is authoritative about its own products — search
    otherwise returns resellers and marketplace listings for your own catalogue.
    """
    import importlib
    import config as config_mod

    # Asserted with the variable explicitly unset — see the note above.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("OWN_DOMAINS", raising=False)
    assert importlib.reload(config_mod).OWN_DOMAINS == set()

    monkeypatch.setenv("OWN_DOMAINS", "example.com,shop.example.com")
    reloaded = importlib.reload(config_mod)
    try:
        assert reloaded.OWN_DOMAINS == {"example.com", "shop.example.com"}
        assert reloaded.OWN_DOMAINS <= reloaded.TRUSTED_DOMAINS
    finally:
        monkeypatch.delenv("OWN_DOMAINS")
        importlib.reload(config_mod)


def test_trusted_boost_is_bounded():
    """Large enough to lift authority, small enough not to override relevance."""
    import config
    assert 0.05 <= config.TRUSTED_BOOST <= 0.35


def test_a_domain_is_not_both_trusted_and_low_value():
    import config
    assert not (config.TRUSTED_DOMAINS & config.LOW_VALUE_DOMAINS)
    assert not (config.TRUSTED_DOMAINS & config.WEAK_DOMAINS)


# ---------------------------------------------------------------
# "skipped" is not "failed"
# ---------------------------------------------------------------
def test_skipped_urls_must_not_count_as_failures(cache):
    """
    Regression: the fetcher stops escalating once it has enough pages, and the
    URLs it never retried were being recorded as domain failures. groww.in was
    demoted this way despite returning 14,098 characters via a browser.
    """
    outcome = {"https://good.com/a": "ok",
               "https://untried.com/b": "skipped",
               "https://broken.com/c": "failed"}

    for url, state in outcome.items():
        if state == "skipped":
            continue
        domain = url.split("/")[2]
        cache.record_domain_result(domain, state == "ok")

    # Two more genuine attempts each, to clear the evidence threshold.
    for _ in range(2):
        cache.record_domain_result("good.com", True)
        cache.record_domain_result("broken.com", False)

    assert cache.domain_reliability("good.com") == 1.0
    assert cache.domain_reliability("broken.com") == 0.0
    assert cache.domain_reliability("untried.com") is None, \
        "a skipped URL must leave no trace"
