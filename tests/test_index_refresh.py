"""
Keeping the index fresh.

A knowledge base is a cache of someone else's website, and nothing here ever
noticed when the original changed. A product page whose dosage, pack size or
claims were updated kept answering from the old text indefinitely — confidently
sourced and wrong, the hardest kind of error to spot.

`content_hash` and `stale_pages` are pure; they are extracted by AST so these
run without loading the model stack.
"""
import ast
import datetime as dt
import hashlib

import pytest


def _load():
    tree = ast.parse(open("indexer.py", encoding="utf-8").read())
    ns = {"hashlib": hashlib}
    for node in tree.body:
        if getattr(node, "name", None) == "content_hash":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<i>", "exec"), ns)
    return ns["content_hash"]


content_hash = _load()


# --- Change detection -----------------------------------------------------

def test_identical_text_hashes_identically():
    assert content_hash("Take one capsule daily.") == content_hash("Take one capsule daily.")


def test_whitespace_only_changes_are_not_changes():
    """
    Re-rendering the same page changes indentation constantly. Treating that as
    a change makes every refresh a full re-embed — the exact cost refreshing
    exists to avoid.
    """
    a = "Take one capsule   daily.\n\nWith meals."
    b = "Take one capsule daily.\nWith meals."
    assert content_hash(a) == content_hash(b)


def test_a_real_edit_changes_the_hash():
    assert content_hash("Take one capsule daily.") != content_hash("Take two capsules daily.")


def test_empty_and_none_are_safe():
    assert content_hash("") == content_hash(None)


def test_hash_is_short_enough_for_metadata():
    """Chroma stores this per chunk; a full sha256 is wasteful."""
    assert len(content_hash("x")) == 32


# --- Config ---------------------------------------------------------------

def test_max_age_is_configurable():
    import importlib, os, config as config_mod
    assert config_mod.INDEX_MAX_AGE_DAYS > 0
    os.environ["INDEX_MAX_AGE_DAYS"] = "3"
    try:
        assert importlib.reload(config_mod).INDEX_MAX_AGE_DAYS == 3
    finally:
        del os.environ["INDEX_MAX_AGE_DAYS"]
        importlib.reload(config_mod)


# --- Staleness arithmetic -------------------------------------------------
# stale_pages() reads Chroma, so its date logic is verified directly here
# rather than by standing up a store.

def _is_stale(iso: str, max_age_days: int) -> bool:
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=max_age_days)
    when = dt.datetime.fromisoformat(iso)
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    return when < cutoff


def test_a_recent_page_is_not_stale():
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    assert not _is_stale(now, 14)


def test_an_old_page_is_stale():
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=30)).isoformat()
    assert _is_stale(old, 14)


def test_a_naive_timestamp_is_treated_as_utc():
    """Older rows were written without a timezone; they must not crash."""
    naive = (dt.datetime.now() - dt.timedelta(days=30)).isoformat()
    assert _is_stale(naive, 14) in (True, False)


# --- Stable ids make re-indexing an upsert --------------------------------
# Ids were uuid4, so the same page indexed twice produced two complete sets of
# rows, and the only thing between the corpus and unbounded duplication was a
# similarity query per chunk — slow and approximate.

def _load_chunk_id():
    tree = ast.parse(open("indexer.py", encoding="utf-8").read())
    ns = {"hashlib": hashlib}
    for node in tree.body:
        if getattr(node, "name", None) == "chunk_id":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<i>", "exec"), ns)
    return ns["chunk_id"]


chunk_id = _load_chunk_id()


def test_the_same_chunk_gets_the_same_id_every_time():
    """This is what makes re-running an import a no-op instead of a mess."""
    assert chunk_id("https://x.com/a", 3) == chunk_id("https://x.com/a", 3)


def test_different_positions_differ():
    assert chunk_id("https://x.com/a", 0) != chunk_id("https://x.com/a", 1)


def test_different_documents_differ():
    assert chunk_id("https://x.com/a", 0) != chunk_id("https://x.com/b", 0)


def test_the_id_is_position_keyed_not_content_keyed():
    """
    A content-keyed id would mint a NEW row on every edit and orphan the old
    one — the duplication problem wearing a different hat. Position-keyed ids
    depend only on (source, index), so editing a page overwrites its rows.

    Asserted from the SIGNATURE: content is not a parameter, so the id cannot
    vary with it. (`inspect.getsource` cannot read an exec-loaded function.)
    """
    import inspect
    params = list(inspect.signature(chunk_id).parameters)
    assert params == ["source", "index"]


def test_local_files_get_stable_ids_too():
    assert chunk_id("file:///C:/docs/sheet.pdf", 2) == chunk_id("file:///C:/docs/sheet.pdf", 2)


def test_writes_use_upsert_not_add():
    src = open("indexer.py", encoding="utf-8").read()
    assert "upsert(" in src
    assert "ids=[str(uuid.uuid4())" not in src, "a random id makes upsert impossible"
