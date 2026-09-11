"""
Chunking is measured in TOKENS, because the embedding model truncates silently.

Measured on the live store with `chunk_size=2000` CHARACTERS and
BAAI/bge-base-en-v1.5 (512-token limit):

    1810 chunks, median 411 tokens, MAX 998
    278 chunks (15%) over the limit

Nothing reported it. The chunk is stored whole, so it looks complete in Chroma
and reads complete in the context block — but the VECTOR only ever saw the
first 512 tokens, so retrieval could not find that chunk by anything in its
second half.
"""
import importlib

import pytest


def test_chunk_budget_leaves_headroom_for_the_contextual_header():
    """
    The header prepended at index time (invariant 44) costs tokens too, so the
    budget must sit below the model limit rather than at it.
    """
    import config
    assert config.CHUNK_TOKENS < config.EMBED_MAX_TOKENS
    assert config.CHUNK_TOKENS >= config.EMBED_MAX_TOKENS * 0.6, \
        "too conservative — chunks this small lose the context that makes them useful"


def test_overlap_is_smaller_than_the_chunk():
    import config
    assert 0 <= config.CHUNK_OVERLAP_TOKENS < config.CHUNK_TOKENS


def test_embed_max_tokens_is_configurable_per_model(monkeypatch):
    """
    Different embedding models have wildly different limits — bge-base 512,
    nomic-embed-text-v1.5 and bge-m3 8192. Changing the model must change this.
    """
    import config as config_mod
    monkeypatch.setenv("EMBED_MAX_TOKENS", "8192")
    monkeypatch.delenv("CHUNK_TOKENS", raising=False)
    reloaded = importlib.reload(config_mod)
    try:
        assert reloaded.EMBED_MAX_TOKENS == 8192
        assert reloaded.CHUNK_TOKENS > 512, "budget must follow the model limit"
    finally:
        monkeypatch.delenv("EMBED_MAX_TOKENS")
        importlib.reload(config_mod)


def test_an_explicit_chunk_token_override_wins():
    import os, importlib, config as config_mod
    os.environ["CHUNK_TOKENS"] = "300"
    try:
        assert importlib.reload(config_mod).CHUNK_TOKENS == 300
    finally:
        del os.environ["CHUNK_TOKENS"]
        importlib.reload(config_mod)


# The splitter itself needs the model stack, so it is exercised separately and
# skipped when that is unavailable.
def test_split_text_never_exceeds_the_model_limit():
    factory = pytest.importorskip("factory")
    splitter = factory.get_text_splitter()
    st = getattr(factory.embeddings, "client", None)
    if st is None or not hasattr(st, "tokenizer"):
        pytest.skip("tokenizer unavailable")

    dense = "Next.js provides several configuration options for performance. " * 200
    chunks = splitter.split_text(dense)
    assert chunks
    over = [c for c in chunks
            if len(st.tokenizer.encode(c, add_special_tokens=True)) > st.max_seq_length]
    assert not over, f"{len(over)} chunk(s) would be silently truncated at embedding time"
