# cache.py
"""
Tiered answer/page cache. No external service required.

    L1  in-process dict     ~microseconds   per-process, lost on restart
    L2  SQLite file         ~1ms            persists, shared between processes
    L3  Redis (optional)    ~1-200ms        shared between machines

A read walks L1 -> L2 -> L3 and back-fills the faster tiers on a hit. A write
populates every configured tier.

Why SQLite is the default rather than Redis:

* Nothing to install, run, or provision. A client deployment has one fewer
  moving part, and the app cannot be broken by a stopped daemon.
* Managed Redis (Upstash, Redis Cloud) is a network round trip — typically
  50-200ms from here. The local SQLite read is ~1ms, and the L1 hit is free.
* It persists across restarts, which an in-process dict does not.

Redis still earns its place once you run more than one app server and want a
shared cache; set REDIS_URL and it is used automatically as L3.

Every operation is fail-open: a cache problem must never break a query.
"""

import os
import json
import time
import sqlite3
import hashlib
import logging
import threading
from typing import Optional, Tuple, Any

# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() == "true"
CACHE_DIR = os.getenv("CACHE_DIR", "data")
SQLITE_PATH = os.getenv("CACHE_DB", os.path.join(CACHE_DIR, "cache.db"))

ANSWER_TTL = int(os.getenv("ANSWER_TTL", 60 * 60 * 24))   # 24 hours
URL_TTL = int(os.getenv("URL_TTL", 60 * 60 * 24))         # 24 hours

MEMORY_MAX_ENTRIES = int(os.getenv("CACHE_MEMORY_ENTRIES", 512))

# Bump when prompts, routing or answer format change, so answers produced by the
# old pipeline are not served after a deploy.
CACHE_VERSION = os.getenv("CACHE_VERSION", "v3")

# L3 is opt-in: only used when REDIS_URL is explicitly set.
REDIS_URL = os.getenv("REDIS_URL", "").strip()
REDIS_CONNECT_TIMEOUT = float(os.getenv("REDIS_CONNECT_TIMEOUT", 0.5))
REDIS_RETRY_COOLDOWN = float(os.getenv("REDIS_RETRY_COOLDOWN", 60.0))


def _key(prefix: str, value: str) -> str:
    norm = " ".join((value or "").strip().lower().split()) if prefix == "ans" else (value or "")
    return f"{prefix}:{CACHE_VERSION}:{hashlib.sha256(norm.encode()).hexdigest()}"


# ---------------------------------------------------------------
# L1 — in-process
# ---------------------------------------------------------------
_mem: "dict[str, Tuple[float, Any]]" = {}
_mem_lock = threading.Lock()


def _mem_get(key: str) -> Optional[Any]:
    with _mem_lock:
        entry = _mem.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if expires_at < time.time():
            _mem.pop(key, None)
            return None
        return value


def _mem_set(key: str, value: Any, ttl: int) -> None:
    with _mem_lock:
        if len(_mem) >= MEMORY_MAX_ENTRIES:
            # Cheap eviction: drop whatever expires soonest.
            oldest = min(_mem, key=lambda k: _mem[k][0], default=None)
            if oldest:
                _mem.pop(oldest, None)
        _mem[key] = (time.time() + ttl, value)


# ---------------------------------------------------------------
# L2 — SQLite
# ---------------------------------------------------------------
_sqlite_ready = False
_sqlite_lock = threading.Lock()


def _connect() -> Optional[sqlite3.Connection]:
    """New short-lived connection. Simpler and safer than sharing one across threads."""
    global _sqlite_ready
    if not CACHE_ENABLED:
        return None
    try:
        if not _sqlite_ready:
            with _sqlite_lock:
                if not _sqlite_ready:
                    d = os.path.dirname(SQLITE_PATH)
                    if d:
                        os.makedirs(d, exist_ok=True)
                    con = sqlite3.connect(SQLITE_PATH, timeout=2.0)
                    # WAL lets readers and a writer work concurrently, which
                    # matters with the Streamlit app and the indexer both running.
                    con.execute("PRAGMA journal_mode=WAL")
                    con.execute("PRAGMA synchronous=NORMAL")
                    con.execute(
                        "CREATE TABLE IF NOT EXISTS kv ("
                        "  key TEXT PRIMARY KEY,"
                        "  value TEXT NOT NULL,"
                        "  expires_at REAL NOT NULL)"
                    )
                    con.execute("CREATE INDEX IF NOT EXISTS idx_kv_exp ON kv(expires_at)")
                    con.commit()
                    con.close()
                    _sqlite_ready = True
        return sqlite3.connect(SQLITE_PATH, timeout=2.0)
    except Exception as e:
        logging.debug(f"[CACHE] SQLite unavailable: {e}")
        return None


def _sql_get(key: str) -> Optional[str]:
    con = _connect()
    if con is None:
        return None
    try:
        row = con.execute(
            "SELECT value, expires_at FROM kv WHERE key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        value, expires_at = row
        if expires_at < time.time():
            con.execute("DELETE FROM kv WHERE key = ?", (key,))
            con.commit()
            return None
        return value
    except Exception as e:
        logging.debug(f"[CACHE] SQLite get failed: {e}")
        return None
    finally:
        try:
            con.close()
        except Exception:
            pass


_writes_since_sweep = 0


def _sql_set(key: str, value: str, ttl: int) -> None:
    global _writes_since_sweep
    con = _connect()
    if con is None:
        return
    try:
        con.execute(
            "INSERT INTO kv (key, value, expires_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, expires_at=excluded.expires_at",
            (key, value, time.time() + ttl),
        )
        _writes_since_sweep += 1
        if _writes_since_sweep >= 100:
            con.execute("DELETE FROM kv WHERE expires_at < ?", (time.time(),))
            _writes_since_sweep = 0
        con.commit()
    except Exception as e:
        logging.debug(f"[CACHE] SQLite set failed: {e}")
    finally:
        try:
            con.close()
        except Exception:
            pass


def _sql_delete(key: str) -> None:
    con = _connect()
    if con is None:
        return
    try:
        con.execute("DELETE FROM kv WHERE key = ?", (key,))
        con.commit()
    except Exception:
        pass
    finally:
        try:
            con.close()
        except Exception:
            pass


# ---------------------------------------------------------------
# L3 — Redis (optional)
# ---------------------------------------------------------------
_redis_client = None
_redis_lock = threading.Lock()
_redis_retry_at = 0.0
_redis_logged = False


def _redis():
    """None unless REDIS_URL is set and reachable. Failures back off."""
    global _redis_client, _redis_retry_at, _redis_logged
    if not CACHE_ENABLED or not REDIS_URL:
        return None
    if _redis_client is not None:
        return _redis_client
    if time.monotonic() < _redis_retry_at:
        return None
    with _redis_lock:
        if _redis_client is not None:
            return _redis_client
        try:
            import redis
            client = redis.from_url(
                REDIS_URL, decode_responses=True,
                socket_connect_timeout=REDIS_CONNECT_TIMEOUT,
                socket_timeout=REDIS_CONNECT_TIMEOUT,
            )
            client.ping()
            _redis_client = client
            logging.info("[CACHE] Redis L3 connected.")
        except Exception as e:
            _redis_retry_at = time.monotonic() + REDIS_RETRY_COOLDOWN
            if not _redis_logged:
                logging.warning(f"[CACHE] Redis unavailable ({e}); using memory + SQLite only.")
                _redis_logged = True
            return None
    return _redis_client


def _redis_drop() -> None:
    global _redis_client, _redis_retry_at
    _redis_client = None
    _redis_retry_at = time.monotonic() + REDIS_RETRY_COOLDOWN


# ---------------------------------------------------------------
# Public API
# ---------------------------------------------------------------
def _get(key: str, ttl: int) -> Optional[str]:
    if not CACHE_ENABLED:
        return None

    value = _mem_get(key)
    if value is not None:
        return value

    value = _sql_get(key)
    if value is not None:
        _mem_set(key, value, ttl)
        return value

    client = _redis()
    if client is not None:
        try:
            value = client.get(key)
            if value is not None:
                _sql_set(key, value, ttl)
                _mem_set(key, value, ttl)
                return value
        except Exception as e:
            logging.debug(f"[CACHE] Redis get failed: {e}")
            _redis_drop()
    return None


def _set(key: str, value: str, ttl: int) -> None:
    if not CACHE_ENABLED or not value:
        return
    _mem_set(key, value, ttl)
    _sql_set(key, value, ttl)
    client = _redis()
    if client is not None:
        try:
            client.setex(key, ttl, value)
        except Exception as e:
            logging.debug(f"[CACHE] Redis set failed: {e}")
            _redis_drop()


def cache_get_answer(query: str) -> Optional[str]:
    return _get(_key("ans", query), ANSWER_TTL)


def cache_set_answer(query: str, answer: str, ttl: int = ANSWER_TTL) -> None:
    if answer and answer.strip():
        _set(_key("ans", query), answer, ttl)


def invalidate_answer(query: str) -> None:
    key = _key("ans", query)
    with _mem_lock:
        _mem.pop(key, None)
    _sql_delete(key)
    client = _redis()
    if client is not None:
        try:
            client.delete(key)
        except Exception:
            pass


def cache_get_url(url: str) -> Optional[Tuple[str, dict]]:
    raw = _get(_key("url", url), URL_TTL)
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        return obj.get("text"), obj.get("meta", {})
    except Exception:
        return None


def cache_set_url(url: str, text: str, meta: Optional[dict] = None, ttl: int = URL_TTL) -> None:
    if not text or not text.strip():
        return
    try:
        _set(_key("url", url), json.dumps({"text": text, "meta": meta or {}}), ttl)
    except Exception as e:
        logging.debug(f"[CACHE] url set failed: {e}")


def stats() -> dict:
    """Tier availability and size, for the sidebar."""
    out = {"memory_entries": len(_mem), "sqlite_entries": None,
           "sqlite": False, "redis": bool(_redis())}
    con = _connect()
    if con is not None:
        out["sqlite"] = True
        try:
            out["sqlite_entries"] = con.execute(
                "SELECT COUNT(*) FROM kv WHERE expires_at > ?", (time.time(),)
            ).fetchone()[0]
        except Exception:
            pass
        finally:
            try:
                con.close()
            except Exception:
                pass
    return out


def clear() -> None:
    """Drop every tier. Mainly for tests and manual invalidation."""
    with _mem_lock:
        _mem.clear()
    con = _connect()
    if con is not None:
        try:
            con.execute("DELETE FROM kv")
            con.commit()
        except Exception:
            pass
        finally:
            try:
                con.close()
            except Exception:
                pass
    client = _redis()
    if client is not None:
        try:
            client.flushdb()
        except Exception:
            pass


# ---------------------------------------------------------------
# Domain reliability (self-learning source quality)
# ---------------------------------------------------------------
# Which domains actually yield readable content is not knowable up front and
# changes over time: a site adds Cloudflare, or moves to client-side rendering,
# and silently starts costing a fetch slot for nothing. Recording the outcome of
# every fetch lets ranking prefer domains that have historically produced
# content — the pipeline gets better at choosing sources the more it is used,
# with no curation.
#
# Stored in the SQLite tier with a long TTL so it survives restarts and is shared
# between the app and the indexer.
DOMAIN_STATS_TTL = int(os.getenv("DOMAIN_STATS_TTL", 60 * 60 * 24 * 30))  # 30 days
_MIN_ATTEMPTS_TO_TRUST = int(os.getenv("DOMAIN_MIN_ATTEMPTS", 3))


def _domain_key(domain: str) -> str:
    return f"dom:{CACHE_VERSION}:{(domain or '').lower()}"


def record_domain_result(domain: str, ok: bool) -> None:
    """Record whether a fetch of this domain produced usable content."""
    if not domain or not CACHE_ENABLED:
        return
    key = _domain_key(domain)
    try:
        raw = _sql_get(key)
        stats = json.loads(raw) if raw else {"ok": 0, "fail": 0}
    except Exception:
        stats = {"ok": 0, "fail": 0}
    stats["ok" if ok else "fail"] = int(stats.get("ok" if ok else "fail", 0)) + 1
    try:
        _sql_set(key, json.dumps(stats), DOMAIN_STATS_TTL)
        _mem_set(key, json.dumps(stats), DOMAIN_STATS_TTL)
    except Exception as e:
        logging.debug(f"[CACHE] domain stat write failed: {e}")


def domain_reliability(domain: str) -> Optional[float]:
    """
    Historical success rate in [0, 1], or None when there is not enough evidence.

    None means "no opinion" — a domain must not be penalised for being new.
    """
    if not domain or not CACHE_ENABLED:
        return None
    raw = _mem_get(_domain_key(domain)) or _sql_get(_domain_key(domain))
    if not raw:
        return None
    try:
        stats = json.loads(raw)
        ok, fail = int(stats.get("ok", 0)), int(stats.get("fail", 0))
    except Exception:
        return None
    total = ok + fail
    if total < _MIN_ATTEMPTS_TO_TRUST:
        return None
    return ok / total


def clear_domain_stats() -> int:
    """
    Forget every learned domain outcome. Returns how many were removed.

    Needed after a fetching change: statistics gathered under the old behaviour
    describe a pipeline that no longer exists, and a domain wrongly recorded as
    unreachable would stay demoted for the full 30-day TTL.
    """
    con = _connect()
    if con is None:
        return 0
    try:
        prefix = f"dom:{CACHE_VERSION}:"
        n = con.execute("SELECT COUNT(*) FROM kv WHERE key LIKE ?", (prefix + "%",)).fetchone()[0]
        con.execute("DELETE FROM kv WHERE key LIKE ?", (prefix + "%",))
        con.commit()
        with _mem_lock:
            for k in [k for k in _mem if k.startswith(prefix)]:
                _mem.pop(k, None)
        return int(n)
    except Exception as e:
        logging.debug(f"[CACHE] clear_domain_stats failed: {e}")
        return 0
    finally:
        try:
            con.close()
        except Exception:
            pass


def domain_stats_summary(limit: int = 20) -> list:
    """[(domain, ok, fail, rate), ...] worst first — for the sidebar / debugging."""
    con = _connect()
    if con is None:
        return []
    out = []
    try:
        prefix = f"dom:{CACHE_VERSION}:"
        rows = con.execute(
            "SELECT key, value FROM kv WHERE key LIKE ? AND expires_at > ?",
            (prefix + "%", time.time()),
        ).fetchall()
        for key, value in rows:
            try:
                st = json.loads(value)
                ok, fail = int(st.get("ok", 0)), int(st.get("fail", 0))
                total = ok + fail
                if total:
                    out.append((key[len(prefix):], ok, fail, ok / total))
            except Exception:
                continue
    except Exception:
        return []
    finally:
        try:
            con.close()
        except Exception:
            pass
    out.sort(key=lambda r: (r[3], -(r[1] + r[2])))
    return out[:limit]
