"""
The indexer's backlog, and what is allowed into the corpus.

Query-driven indexing is the layer that makes the assistant better with use —
and it is also the layer that quietly poisoned the corpus, because nothing
checked what it enqueued or what it admitted. Three separate defects, all
visible in one 14-line file:

  * duplicates, so a full search-and-fetch cycle ran twice for one topic;
  * task WORDING rather than a subject ("can you help me to create a online
    digital campaign for NAT B product for megawecare"), which invariant 38
    measured returning LinkedIn profiles instead of the product page;
  * no quality gate, so "psychology why women like momos" admitted a
    bereavement blog and a set of Facebook posts.
"""
import importlib
import sys

import pytest


# --- Queue hygiene --------------------------------------------------------
# rag_core loads the model stack, so these tests exercise the queue helpers
# against a temporary file rather than standing one up per test.

@pytest.fixture()
def queue(tmp_path, monkeypatch):
    import config
    import rag_core
    path = tmp_path / "indexing_queue.txt"
    path.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "INDEXING_QUEUE_FILE", str(path))
    return rag_core, path


def _lines(path):
    return [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_a_topic_is_queued_once(queue):
    rag_core, path = queue
    assert rag_core._enqueue_for_indexing("home loan interest rates India 2026")
    assert not rag_core._enqueue_for_indexing("home loan interest rates India 2026")
    assert len(_lines(path)) == 1


def test_dedup_ignores_case_and_spacing(queue):
    """The live file held two verbatim duplicate pairs; near-duplicates count too."""
    rag_core, path = queue
    rag_core._enqueue_for_indexing("home loan interest rates India 2026")
    assert not rag_core._enqueue_for_indexing("Home Loan   Interest Rates India 2026")
    assert len(_lines(path)) == 1


def test_distinct_topics_both_queue(queue):
    rag_core, path = queue
    rag_core._enqueue_for_indexing("NAT B megawecare")
    rag_core._enqueue_for_indexing("Gofen 400 mega we care")
    assert len(_lines(path)) == 2


def test_a_topic_that_names_nothing_is_refused(queue):
    """
    "online digital marketing campaign strategy for health and wellness
    products" reduces to "health wellness" once the task wording is stripped.
    Indexing that spends a search-and-fetch cycle pulling in the entire
    wellness-blog internet.
    """
    rag_core, path = queue
    for junk in ("health wellness", "wellness", "marketing strategy", "   "):
        assert not rag_core._enqueue_for_indexing(junk), junk
    assert _lines(path) == []


def test_a_short_topic_that_NAMES_something_is_kept(queue):
    """
    Length alone cannot judge this: "NAT B megawecare" is two tokens and an
    excellent topic. What separates it from "health wellness" is that it names
    something — detected structurally, no vocabulary (invariant 51).
    """
    rag_core, path = queue
    assert rag_core._enqueue_for_indexing("NAT B megawecare")
    assert rag_core._enqueue_for_indexing("Zyntrix 400")
    assert len(_lines(path)) == 2


def test_the_queue_is_capped_and_keeps_the_newest(queue):
    """
    An append-only file that every web-routed question writes to grows without
    bound, and the indexer only ever drains the head — so trimming the TAIL
    would discard the newest topics and leave a backlog that never reaches them.
    """
    rag_core, path = queue
    for i in range(rag_core._QUEUE_MAX_LINES + 50):
        rag_core._enqueue_for_indexing(f"topic number {i}")
    lines = _lines(path)
    assert len(lines) == rag_core._QUEUE_MAX_LINES
    assert lines[-1] == f"topic number {rag_core._QUEUE_MAX_LINES + 49}"


def test_a_missing_queue_file_is_created_not_fatal(queue, tmp_path):
    rag_core, path = queue
    path.unlink()
    assert rag_core._enqueue_for_indexing("NAT B megawecare")
    assert _lines(path) == ["NAT B megawecare"]


def test_enqueue_writes_the_built_search_query_not_the_raw_question():
    """
    The call site must pass `_build_search_query(...)`, which strips task
    wording (invariant 38), removes a hallucinated year (invariant 63) and adds
    a comparison term for a cross-vendor ranking (invariant 89). Enqueuing the
    raw question re-introduces every one of those bugs offline, where nobody
    is watching the answer.
    """
    src = open("rag_core.py", encoding="utf-8").read()
    assert "_enqueue_for_indexing(_build_search_query(query, intent))" in src
    assert "f.write(f\"{intent.get('search_query') or query}\\n\")" not in src


# --- What is allowed into the corpus --------------------------------------

def test_the_index_gate_uses_the_cross_encoder_not_cosine():
    """
    Invariant 25: measured on this corpus, cosine cannot separate the classes —
    relevant passages scored a minimum of 0.548 while irrelevant ones reached
    0.614. `is_relevant_by_vector` at cosine 0.40 is the gate that admitted a
    bereavement blog for a question about momos.
    """
    src = open("indexer.py", encoding="utf-8").read()
    assert "reranker.predict(" in src
    assert "keep = _relevance_mask(topic, chunk_texts)" in src
    assert "if q_emb.size > 0 and not is_relevant_by_vector(q_emb, chunk_emb)" not in src


def test_the_index_threshold_is_calibrated_and_configurable():
    import config
    # Poison measured at -8.49..-11.40; legitimate pages at -3.01..+3.30.
    assert -8.0 < config.CE_INDEX_RELEVANCE_MIN < -3.0


def test_a_site_run_has_no_topic_and_must_admit_everything():
    """
    `--site` indexes a whole sitemap with no query to judge against. Scoring
    against an empty topic would reject the entire catalogue.
    """
    import indexer
    assert indexer._relevance_mask(None, ["a", "b"]) == [True, True]
    assert indexer._relevance_mask("", ["a"]) == [True]
    assert indexer._relevance_mask("topic", []) == []


def test_the_gate_degrades_to_a_no_op_without_a_reranker(monkeypatch):
    """The reranker is optional (invariant 7); losing it must not stop indexing."""
    import indexer
    monkeypatch.setattr(indexer, "reranker", None)
    assert indexer._relevance_mask("anything", ["a", "b", "c"]) == [True, True, True]


def test_a_scoring_failure_admits_rather_than_drops(monkeypatch):
    """Indexing nothing is a worse failure than indexing loosely."""
    import indexer

    class Boom:
        def predict(self, *a, **k):
            raise RuntimeError("model gone")

    monkeypatch.setattr(indexer, "reranker", Boom())
    assert indexer._relevance_mask("topic", ["a", "b"]) == [True, True]
