"""
Persistent chat history.

Conversations lived in `st.session_state` only, so a browser refresh destroyed
them — and the answers this product works hardest to get right, sourced and
grounded, are exactly the ones someone wants to come back to.
"""
import importlib
import json

import pytest


@pytest.fixture
def conv(tmp_path, monkeypatch):
    monkeypatch.setenv("CONVERSATIONS_DB", str(tmp_path / "conv.db"))
    import conversations as mod
    importlib.reload(mod)
    return mod


# --- Round trip -----------------------------------------------------------

def test_a_conversation_survives_being_reopened(conv):
    sid = conv.new_session_id()
    cid = conv.create(sid)
    conv.add_message(cid, "user", "what is the dosage of Zyntrix 400")
    conv.add_message(cid, "assistant", "One tablet up to three times daily.")

    rows = conv.messages(cid)
    assert [r["role"] for r in rows] == ["user", "assistant"]
    assert rows[0]["content"] == "what is the dosage of Zyntrix 400"


def test_messages_come_back_in_order(conv):
    cid = conv.create(conv.new_session_id())
    for i in range(5):
        conv.add_message(cid, "user", f"question {i}")
    assert [r["content"] for r in conv.messages(cid)] == [f"question {i}" for i in range(5)]


def test_provenance_survives_the_round_trip(conv):
    """
    Reloading and losing the badges would leave an unattributed claim — the one
    thing this product exists not to produce.
    """
    cid = conv.create(conv.new_session_id())
    conv.add_message(cid, "assistant", "An answer.", stats={
        "route": "web", "sources": ["https://example.com/a"],
        "grounding": 0.93, "pages_read": 3, "search_provider": "duckduckgo"})
    got = conv.messages(cid)[0]["stats"]
    assert got["route"] == "web"
    assert got["sources"] == ["https://example.com/a"]
    assert got["grounding"] == 0.93
    assert got["search_provider"] == "duckduckgo"


def test_unserialisable_stats_do_not_lose_the_message(conv):
    """
    `context_docs` holds Document objects for ask.py --chunks. Storing them
    raw would fail the insert and take the message with it.
    """
    class Doc:
        pass

    cid = conv.create(conv.new_session_id())
    assert conv.add_message(cid, "assistant", "An answer.",
                            stats={"route": "local", "context_docs": [Doc()]})
    rows = conv.messages(cid)
    assert rows and rows[0]["content"] == "An answer."
    assert "context_docs" not in rows[0]["stats"]
    assert rows[0]["stats"]["route"] == "local"


# --- Titling --------------------------------------------------------------

def test_the_title_comes_from_the_first_user_message(conv):
    sid = conv.new_session_id()
    cid = conv.create(sid)
    conv.add_message(cid, "user", "how do I control diabetes")
    conv.add_message(cid, "assistant", "Start with a daily routine...")
    assert conv.recent(sid)[0]["title"] == "how do I control diabetes"


def test_a_long_title_is_trimmed_for_the_sidebar(conv):
    sid = conv.new_session_id()
    cid = conv.create(sid)
    conv.add_message(cid, "user", "word " * 60)
    assert len(conv.recent(sid)[0]["title"]) <= conv.TITLE_CHARS + 1


def test_an_assistant_message_does_not_title_the_conversation(conv):
    sid = conv.new_session_id()
    cid = conv.create(sid)
    conv.add_message(cid, "assistant", "I answered before you asked.")
    conv.add_message(cid, "user", "the real question")
    assert conv.recent(sid)[0]["title"] == "the real question"


# --- Session separation ---------------------------------------------------

def test_sessions_do_not_see_each_other(conv):
    """
    Several people share a single-tenant instance — a team of five on one
    server — and must not see each other's conversations in the sidebar.
    """
    a, b = conv.new_session_id(), conv.new_session_id()
    ca, cb = conv.create(a), conv.create(b)
    conv.add_message(ca, "user", "session A question")
    conv.add_message(cb, "user", "session B question")
    assert [c["title"] for c in conv.recent(a)] == ["session A question"]
    assert [c["title"] for c in conv.recent(b)] == ["session B question"]


def test_recent_is_newest_first(conv):
    sid = conv.new_session_id()
    for text in ("first", "second", "third"):
        cid = conv.create(sid)
        conv.add_message(cid, "user", text)
    assert [c["title"] for c in conv.recent(sid)] == ["third", "second", "first"]


def test_an_empty_conversation_is_not_listed(conv):
    """Opening the app creates one; it must not clutter the sidebar."""
    sid = conv.new_session_id()
    conv.create(sid)
    assert conv.recent(sid) == []


# --- Follow-ups across a refresh ------------------------------------------

def test_convo_history_has_the_shape_the_pipeline_expects(conv):
    """
    This is what makes "what about its dosage?" work after a refresh:
    follow-up resolution reads history, and before this it only saw browser memory.
    """
    cid = conv.create(conv.new_session_id())
    conv.add_message(cid, "user", "tell me about Zyntrix 400")
    conv.add_message(cid, "assistant", "Zyntrix 400 is an analgesic.")
    hist = conv.convo_history(cid)
    assert hist == ["User: tell me about Zyntrix 400",
                    "Assistant: Zyntrix 400 is an analgesic."]


def test_convo_history_is_limited_to_recent_turns(conv):
    cid = conv.create(conv.new_session_id())
    for i in range(20):
        conv.add_message(cid, "user", f"q{i}")
    assert len(conv.convo_history(cid, turns=4)) == 4


# --- Management and degradation -------------------------------------------

def test_rename_and_delete(conv):
    sid = conv.new_session_id()
    cid = conv.create(sid)
    conv.add_message(cid, "user", "original")
    assert conv.rename(cid, "renamed")
    assert conv.recent(sid)[0]["title"] == "renamed"
    assert conv.delete(cid)
    assert conv.recent(sid) == []
    assert conv.messages(cid) == []


def test_unknown_ids_are_safe(conv):
    assert conv.messages("does-not-exist") == []
    assert conv.convo_history("does-not-exist") == []
    assert conv.recent("no-such-session") == []


def test_empty_content_is_rejected(conv):
    cid = conv.create(conv.new_session_id())
    assert not conv.add_message(cid, "user", "")


def test_unwritable_storage_degrades_instead_of_raising(tmp_path, monkeypatch):
    """
    Losing history is bad; taking the whole chat down because a file is locked
    is worse. Every caller degrades.
    """
    monkeypatch.setenv("CONVERSATIONS_DB", str(tmp_path / "nope" / "x" / "c.db"))
    import conversations as mod
    importlib.reload(mod)
    monkeypatch.setattr(mod.os, "makedirs",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("read-only")))
    assert mod.create("s") is None
    assert mod.messages("anything") == []
    assert mod.recent("s") == []
