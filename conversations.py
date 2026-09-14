# conversations.py
"""
Persistent chat history.

Conversations lived in `st.session_state` only, which means a browser refresh
destroyed them. For a demo that is merely embarrassing; for a paying user it is
worse than that, because the answers this product works hardest to get right —
sourced, grounded, with provenance — are exactly the ones someone wants to come
back to. An answer you cannot find again might as well not have been given.

Stored separately from `cache.db` on purpose. The cache is DISPOSABLE: deleting
it costs a re-fetch. Conversations are the user's own record and must survive
`CACHE_VERSION` bumps, cache clears and prompt changes. Keeping them in one
file would make "clear the cache" a data-loss command.

Stdlib + sqlite3 only, and NO project imports beyond config, so history can be
read, exported or migrated without loading BGE-large.

    import conversations as conv
    cid = conv.create(session_id)
    conv.add_message(cid, "user", "what is the dosage of X")
    conv.add_message(cid, "assistant", answer, stats=stats)
    conv.messages(cid)          # replay, provenance included
    conv.recent(session_id)     # sidebar list
"""
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from typing import List, Optional

import config

DB_PATH = os.getenv("CONVERSATIONS_DB",
                    os.path.join(os.path.dirname(
                        getattr(config, "SQLITE_PATH", "data/cache.db")) or "data",
                        "conversations.db"))

# A conversation is titled from its first question, trimmed to something that
# fits a sidebar without wrapping.
TITLE_CHARS = 48

_ready = False
_lock = threading.Lock()


def _connect() -> Optional[sqlite3.Connection]:
    """
    New short-lived connection, same approach as cache.py.

    Returns None rather than raising: losing history is bad, but taking the
    whole chat down because a database file is locked is worse. Every caller
    degrades to in-memory behaviour.
    """
    global _ready
    try:
        if not _ready:
            with _lock:
                if not _ready:
                    d = os.path.dirname(DB_PATH)
                    if d:
                        os.makedirs(d, exist_ok=True)
                    con = sqlite3.connect(DB_PATH, timeout=2.0)
                    # WAL so the app can read while another tab writes.
                    con.execute("PRAGMA journal_mode=WAL")
                    con.execute("PRAGMA synchronous=NORMAL")
                    con.execute(
                        "CREATE TABLE IF NOT EXISTS conversations ("
                        "  id TEXT PRIMARY KEY,"
                        "  session_id TEXT NOT NULL,"
                        "  title TEXT NOT NULL DEFAULT '',"
                        "  created_at REAL NOT NULL,"
                        "  updated_at REAL NOT NULL)"
                    )
                    con.execute(
                        "CREATE TABLE IF NOT EXISTS messages ("
                        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
                        "  conversation_id TEXT NOT NULL,"
                        "  role TEXT NOT NULL,"
                        "  content TEXT NOT NULL,"
                        "  stats_json TEXT,"
                        "  created_at REAL NOT NULL)"
                    )
                    # Sidebar reads by session, newest first; replay reads by
                    # conversation in order. Both deserve an index.
                    con.execute("CREATE INDEX IF NOT EXISTS idx_conv_session "
                                "ON conversations(session_id, updated_at DESC)")
                    con.execute("CREATE INDEX IF NOT EXISTS idx_msg_conv "
                                "ON messages(conversation_id, id)")
                    con.commit()
                    con.close()
                    _ready = True
        return sqlite3.connect(DB_PATH, timeout=2.0)
    except Exception as e:
        logging.debug(f"[HISTORY] SQLite unavailable: {e}")
        return None


def new_session_id() -> str:
    """
    An opaque id for one browser session.

    Even in a single-tenant deployment several people share the instance — a
    marketing team of five on one server — and they must not see each other's
    conversations in the sidebar. This is not authentication and does not
    pretend to be: it separates sessions, it does not verify anyone.
    """
    return uuid.uuid4().hex


def create(session_id: str, title: str = "") -> Optional[str]:
    """Start a conversation and return its id, or None if storage is unavailable."""
    cid = uuid.uuid4().hex
    con = _connect()
    if con is None:
        return None
    try:
        now = time.time()
        with con:
            con.execute(
                "INSERT INTO conversations (id, session_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (cid, session_id or "", _clean_title(title), now, now))
        return cid
    except Exception as e:
        logging.debug(f"[HISTORY] create failed: {e}")
        return None
    finally:
        con.close()


def add_message(conversation_id: str, role: str, content: str,
                stats: Optional[dict] = None) -> bool:
    """
    Append one turn.

    `stats` is stored alongside the text so a replayed conversation keeps its
    PROVENANCE — route, sources, grounding ratio. Reloading a page and losing
    the badges would leave the user with an unattributed claim, which is the
    one thing this product exists not to produce.
    """
    if not conversation_id or not content:
        return False
    con = _connect()
    if con is None:
        return False
    try:
        now = time.time()
        blob = None
        if stats:
            blob = json.dumps(_portable(stats), ensure_ascii=False)[:20000]
        with con:
            con.execute(
                "INSERT INTO messages (conversation_id, role, content, stats_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (conversation_id, role, content, blob, now))
            # Title the conversation from its first user message.
            row = con.execute(
                "SELECT title FROM conversations WHERE id = ?",
                (conversation_id,)).fetchone()
            if row is not None and not (row[0] or "").strip() and role == "user":
                con.execute("UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                            (_clean_title(content), now, conversation_id))
            else:
                con.execute("UPDATE conversations SET updated_at = ? WHERE id = ?",
                            (now, conversation_id))
        return True
    except Exception as e:
        logging.debug(f"[HISTORY] add_message failed: {e}")
        return False
    finally:
        con.close()


def messages(conversation_id: str, limit: int = 200) -> List[dict]:
    """Every turn in order, oldest first, with its stats decoded."""
    con = _connect()
    if con is None or not conversation_id:
        return []
    try:
        rows = con.execute(
            "SELECT role, content, stats_json, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY id LIMIT ?",
            (conversation_id, limit)).fetchall()
    except Exception as e:
        logging.debug(f"[HISTORY] messages failed: {e}")
        return []
    finally:
        con.close()

    out = []
    for role, content, blob, ts in rows:
        stats = {}
        if blob:
            try:
                stats = json.loads(blob)
            except Exception:
                stats = {}
        out.append({"role": role, "content": content, "stats": stats, "ts": ts})
    return out


def recent(session_id: str, limit: int = 30) -> List[dict]:
    """Conversations for this session, most recently used first."""
    con = _connect()
    if con is None:
        return []
    try:
        rows = con.execute(
            "SELECT c.id, c.title, c.updated_at, COUNT(m.id) "
            "FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id "
            "WHERE c.session_id = ? GROUP BY c.id "
            "HAVING COUNT(m.id) > 0 "          # never list an empty conversation
            "ORDER BY c.updated_at DESC LIMIT ?",
            (session_id or "", limit)).fetchall()
        return [{"id": r[0], "title": r[1] or "Untitled",
                 "updated_at": r[2], "messages": r[3]} for r in rows]
    except Exception as e:
        logging.debug(f"[HISTORY] recent failed: {e}")
        return []
    finally:
        con.close()


def convo_history(conversation_id: str, turns: int = 6) -> List[str]:
    """
    The recent exchange, in the shape `answer_question_dynamic` expects.

    This is what makes "what about its dosage?" work across a page refresh:
    follow-up resolution reads conversation history, and before this it only
    ever saw what was still in browser memory.
    """
    rows = messages(conversation_id)[-turns:]
    return [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in rows]


def rename(conversation_id: str, title: str) -> bool:
    con = _connect()
    if con is None:
        return False
    try:
        with con:
            con.execute("UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                        (_clean_title(title), time.time(), conversation_id))
        return True
    except Exception:
        return False
    finally:
        con.close()


def delete(conversation_id: str) -> bool:
    con = _connect()
    if con is None:
        return False
    try:
        with con:
            con.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            con.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return True
    except Exception as e:
        logging.debug(f"[HISTORY] delete failed: {e}")
        return False
    finally:
        con.close()


def stats() -> dict:
    """Counts, for the sidebar and for support questions."""
    con = _connect()
    if con is None:
        return {"conversations": 0, "messages": 0}
    try:
        c = con.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        m = con.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        return {"conversations": c, "messages": m}
    except Exception:
        return {"conversations": 0, "messages": 0}
    finally:
        con.close()


def _clean_title(text: str) -> str:
    """One line, trimmed, no markdown — this goes in a narrow sidebar."""
    t = " ".join((text or "").split())
    t = t.lstrip("#*->_ ").strip()
    if len(t) > TITLE_CHARS:
        t = t[:TITLE_CHARS].rstrip() + "…"
    return t


def _portable(stats: dict) -> dict:
    """
    The JSON-serialisable parts of a stats dict.

    `context_docs` holds Document objects for `ask.py --chunks`; they are not
    serialisable and would make the whole insert fail, taking the message with
    it. Provenance the UI actually renders is kept.
    """
    keep = ("route", "intent", "entity", "sources", "pages_read", "elapsed",
            "grounding", "unverified", "top_sim", "cached", "search_provider",
            "search_query", "technologies", "resolved_query")
    out = {}
    for k in keep:
        v = stats.get(k)
        if v is None:
            continue
        try:
            json.dumps(v)
            out[k] = v
        except (TypeError, ValueError):
            continue
    return out
