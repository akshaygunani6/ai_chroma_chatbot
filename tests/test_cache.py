"""
Tests for the tiered cache.

Exercises L1 (memory) and L2 (SQLite) only — Redis is opt-in via REDIS_URL and
is not required for these to pass, which is the whole point of the design.
"""
import importlib
import time

import pytest


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Fresh module with an isolated SQLite file and no Redis."""
    monkeypatch.setenv("CACHE_DB", str(tmp_path / "cache.db"))
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("CACHE_ENABLED", "true")
    import cache as cache_mod
    importlib.reload(cache_mod)
    yield cache_mod
    cache_mod.clear()


# ---------------------------------------------------------------
# Basic round-trip
# ---------------------------------------------------------------
def test_answer_round_trip_without_redis(cache):
    assert cache.cache_get_answer("what is x?") is None
    cache.cache_set_answer("what is x?", "X is a thing.")
    assert cache.cache_get_answer("what is x?") == "X is a thing."


def test_query_lookup_is_normalized(cache):
    cache.cache_set_answer("What Is  X?", "answer")
    assert cache.cache_get_answer("  what is x?  ") == "answer"


def test_url_round_trip_preserves_metadata(cache):
    cache.cache_set_url("https://a.com/p", "page text", {"title": "T"})
    text, meta = cache.cache_get_url("https://a.com/p")
    assert text == "page text"
    assert meta["title"] == "T"


def test_url_keys_are_case_sensitive_unlike_queries(cache):
    """URLs differing only in case are genuinely different resources."""
    cache.cache_set_url("https://a.com/Page", "one")
    assert cache.cache_get_url("https://a.com/page") is None


# ---------------------------------------------------------------
# Persistence across process restart (the reason SQLite is L2)
# ---------------------------------------------------------------
def test_survives_a_process_restart(cache):
    cache.cache_set_answer("persistent", "still here")
    cache._mem.clear()                      # simulate a new process
    assert cache.cache_get_answer("persistent") == "still here"


def test_sqlite_hit_backfills_memory(cache):
    cache.cache_set_answer("q", "a")
    cache._mem.clear()
    cache.cache_get_answer("q")
    assert len(cache._mem) == 1, "an L2 hit should warm L1"


# ---------------------------------------------------------------
# Expiry
# ---------------------------------------------------------------
def test_entries_expire(cache):
    cache.cache_set_answer("short", "value", ttl=1)
    assert cache.cache_get_answer("short") == "value"
    time.sleep(1.1)
    assert cache.cache_get_answer("short") is None


def test_expired_entry_gone_from_both_tiers(cache):
    cache.cache_set_answer("short", "value", ttl=1)
    time.sleep(1.1)
    cache._mem.clear()
    assert cache.cache_get_answer("short") is None


# ---------------------------------------------------------------
# Invalidation and guards
# ---------------------------------------------------------------
def test_invalidate_clears_every_tier(cache):
    cache.cache_set_answer("q", "a")
    cache.invalidate_answer("q")
    assert cache.cache_get_answer("q") is None
    cache._mem.clear()
    assert cache.cache_get_answer("q") is None


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_empty_answers_are_not_stored(cache, bad):
    cache.cache_set_answer("q", bad)
    assert cache.cache_get_answer("q") is None


def test_disabled_cache_is_a_noop(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DB", str(tmp_path / "c.db"))
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("CACHE_ENABLED", "false")
    import cache as cache_mod
    importlib.reload(cache_mod)
    cache_mod.cache_set_answer("q", "a")
    assert cache_mod.cache_get_answer("q") is None


def test_memory_tier_is_bounded(cache, monkeypatch):
    monkeypatch.setattr(cache, "MEMORY_MAX_ENTRIES", 10)
    for i in range(50):
        cache.cache_set_answer(f"q{i}", f"a{i}")
    assert len(cache._mem) <= 10, "L1 must not grow without bound"


def test_stats_reports_tiers(cache):
    cache.cache_set_answer("q", "a")
    s = cache.stats()
    assert s["sqlite"] is True
    assert s["redis"] is False       # not configured, and that is fine
    assert s["sqlite_entries"] >= 1


def test_cache_version_isolates_entries(cache, monkeypatch):
    """Bumping CACHE_VERSION must not serve answers from the old pipeline."""
    cache.cache_set_answer("q", "old answer")
    monkeypatch.setattr(cache, "CACHE_VERSION", "v-next")
    assert cache.cache_get_answer("q") is None
