# feedback.py
"""
Learning-from-usage layer.

This is what makes the assistant improve from the questions people actually ask,
WITHOUT retraining any model weights. Three things happen here:

1.  Every interaction is logged (question, answer, route, latency, sources) to
    JSONL, so you can see what users ask, what fails, and what is slow. This log
    is the raw material for deciding what to index next.

2.  Feedback (approve / reject) is recorded against those interactions.

3.  An approved answer is promoted into the vector store as a curated Q&A
    document. A later question that means the same thing matches it directly and
    is answered instantly from verified text — no search, no scrape, no
    synthesis, no API cost.

Layer 3 is the practical equivalent of "the bot learns what it was taught".
Fine-tuning would change how the model writes; this changes what it knows, which
is what actually matters for a support/research assistant. It is also
reversible, auditable, and instant — a wrong answer can be deleted, and a
correction takes effect on the next question rather than the next training run.

All functions are best-effort: a failure here must never break a query.
"""

import os
import json
import logging
import hashlib
import threading
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple

DATA_DIR = os.getenv("FEEDBACK_DIR", "data")
INTERACTIONS_LOG = os.path.join(DATA_DIR, "interactions.jsonl")
FEEDBACK_LOG = os.path.join(DATA_DIR, "feedback.jsonl")

# Marks a chunk as a curated Q&A pair rather than scraped page text.
CURATED_KIND = "curated_qa"

# Curated pairs live in their OWN Chroma collection, for two reasons:
#   * Matching is question-to-question. Storing "Question: ... Answer: ..." as
#     one blob and embedding that meant an incoming question was compared
#     against question-plus-answer text, which diluted the signal badly — an
#     identical question scored only 0.923 and a contraction ("What's" vs
#     "What is") missed entirely. page_content is now the question alone.
#   * A bare question is useless as RAG context, so it must not surface during
#     ordinary retrieval over the document corpus.
CURATED_COLLECTION = os.getenv("CURATED_COLLECTION", "curated_qa")

# Cosine similarity a new question must reach against a stored question before
# its approved answer is reused verbatim. Reusing a stored answer for a merely
# related question is worse than answering afresh, so this stays strict.
CURATED_MATCH_THRESHOLD = float(os.getenv("CURATED_MATCH_THRESHOLD", 0.90))

_write_lock = threading.Lock()
_curated_store = None
_store_lock = threading.Lock()


def _get_curated_store():
    """
    Lazily build the curated-answer vector store.

    Imported lazily throughout: feedback.py must stay importable (for log
    reading, analytics and tests) without loading the embedding model.
    """
    global _curated_store
    if _curated_store is not None:
        return _curated_store
    with _store_lock:
        if _curated_store is not None:
            return _curated_store
        try:
            from langchain_community.vectorstores import Chroma
            from factory import embeddings
            import config
            _curated_store = Chroma(
                collection_name=CURATED_COLLECTION,
                persist_directory=config.VECTOR_DB_CONFIG["path"],
                embedding_function=embeddings,
            )
        except Exception as e:
            logging.warning(f"[FEEDBACK] Curated store unavailable: {e}")
            return None
    return _curated_store


def _append_jsonl(path: str, record: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with _write_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        logging.debug(f"[FEEDBACK] Failed writing {path}: {e}")


def interaction_id(query: str, answer: str) -> str:
    """Stable id for a (question, answer) pair, so feedback can reference it."""
    payload = f"{(query or '').strip().lower()}||{(answer or '').strip()[:500]}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------
# 1. Interaction logging
# ---------------------------------------------------------------
def log_interaction(query: str, answer: str, stats: Optional[dict] = None) -> str:
    """Record one answered question. Returns its interaction id."""
    iid = interaction_id(query, answer)
    stats = stats or {}
    _append_jsonl(INTERACTIONS_LOG, {
        "id": iid,
        "ts": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "answer": answer,
        "route": stats.get("route"),
        "intent": stats.get("intent"),
        "entity": stats.get("entity"),
        "elapsed": round(stats.get("elapsed") or 0.0, 2),
        "pages_read": stats.get("pages_read"),
        "sources": stats.get("sources") or [],
        "top_sim": stats.get("top_sim"),
    })
    return iid


def load_interactions(limit: int = 500) -> List[dict]:
    """Most recent interactions, newest first."""
    return _tail_jsonl(INTERACTIONS_LOG, limit)


def load_feedback(limit: int = 500) -> List[dict]:
    return _tail_jsonl(FEEDBACK_LOG, limit)


def _tail_jsonl(path: str, limit: int) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
    except Exception as e:
        logging.debug(f"[FEEDBACK] Failed reading {path}: {e}")
        return []
    return out[-limit:][::-1]


# ---------------------------------------------------------------
# 2. Feedback
# ---------------------------------------------------------------
def record_feedback(query: str, answer: str, rating: str,
                    note: str = "", stats: Optional[dict] = None) -> str:
    """
    rating: "up" | "down".

    Rejected answers are the more valuable signal — they tell you which topics
    the knowledge base is missing.
    """
    iid = interaction_id(query, answer)
    _append_jsonl(FEEDBACK_LOG, {
        "id": iid,
        "ts": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "rating": rating,
        "note": note,
        "route": (stats or {}).get("route"),
        "intent": (stats or {}).get("intent"),
    })
    logging.info(f"[FEEDBACK] {rating} recorded for {iid}")
    return iid


def failing_topics(limit: int = 50) -> List[str]:
    """
    Questions that were rated down, newest first — a ready-made indexing queue.
    Feed these to `indexer.py --file` to close the gaps users actually hit.
    """
    seen, out = set(), []
    for rec in load_feedback(limit=2000):
        if rec.get("rating") != "down":
            continue
        q = (rec.get("query") or "").strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------
# 3. Curated answer memory
# ---------------------------------------------------------------
def promote_answer(query: str, answer: str, sources: Optional[List[str]] = None) -> bool:
    """
    Store an approved Q&A pair in the vector store so future equivalent
    questions are answered from it directly.

    Imported lazily: feedback.py must stay importable (for log reading and
    tests) without loading the embedding model.
    """
    if not query or not answer or not answer.strip():
        return False

    store = _get_curated_store()
    if store is None:
        return False

    try:
        from langchain_core.documents import Document
        doc = Document(
            # The QUESTION alone is the embedded text: lookups match an incoming
            # question against stored questions. The answer rides in metadata.
            page_content=query.strip(),
            metadata={
                "kind": CURATED_KIND,
                "question": query.strip(),
                "answer": answer.strip(),
                "source": "curated",
                "sources_json": json.dumps(sources or []),
                "approved_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        store.add_documents([doc])
        logging.info(f"[FEEDBACK] Promoted curated answer for: {query[:60]!r}")
        return True
    except Exception as e:
        logging.warning(f"[FEEDBACK] Promotion failed: {e}")
        return False


def _names_agree(incoming: str, stored: str) -> bool:
    """
    Do two questions name the SAME subject?

    Embedding similarity alone cannot answer this, and that is dangerous here
    because a curated hit is returned BEFORE retrieval, intent detection or any
    API call — nothing downstream can catch the mistake.

    "plan a digital campaign for <product A> of <brand>" and the same sentence
    with <product B> are the same sentence but for one word. They embed almost
    identically: the shared 9 words of structure dominate the one word that
    carries the entire meaning. So an answer approved for one product would be
    served, verbatim and confidently, for a different one.

    The guard is symmetric and generic: whatever each question NAMES, the other
    must name too. Ordinary words are free to differ, so honest rephrasings
    still match. No brand, product or domain is written here — the names are
    whatever the questions themselves supply.
    """
    from retrieval import same_subject
    return same_subject(incoming or "", stored or "")


def find_curated_answer(q_emb, query: Optional[str] = None,
                        threshold: float = CURATED_MATCH_THRESHOLD
                        ) -> Optional[Tuple[str, List[str], float]]:
    """
    Look for an approved answer to an equivalent question.

    Returns (answer, sources, similarity) or None. Only exercised on a very
    close match — see CURATED_MATCH_THRESHOLD — and, when `query` is supplied,
    only when both questions name the same subject. Pass `query`: without it
    the subject check cannot run and a near-identical question about a
    different product can collect the wrong approved answer.
    """
    store = _get_curated_store()
    if store is None:
        return None

    try:
        from utils import distance_to_similarity
        hits = store.similarity_search_by_vector_with_relevance_scores(
            embedding=q_emb[0].tolist() if hasattr(q_emb, "shape") else list(q_emb),
            k=3,
        )
    except Exception as e:
        logging.debug(f"[FEEDBACK] Curated lookup failed: {e}")
        return None

    for doc, raw in hits or []:
        sim = distance_to_similarity(raw)
        if sim < threshold:
            continue
        meta = doc.metadata or {}
        answer = meta.get("answer")
        if not answer:
            continue

        stored_q = meta.get("question") or doc.page_content or ""
        if query and not _names_agree(query, stored_q):
            logging.info(
                f"[FEEDBACK] Rejected curated hit (sim={sim:.3f}): {query[:48]!r} "
                f"and {stored_q[:48]!r} name different subjects.")
            continue

        try:
            sources = json.loads(meta.get("sources_json") or "[]")
        except Exception:
            sources = []
        logging.info(f"[FEEDBACK] Curated answer hit (sim={sim:.3f}).")
        return answer, sources, sim
    return None


def curated_count() -> int:
    store = _get_curated_store()
    if store is None:
        return 0
    try:
        return store._collection.count()
    except Exception:
        return 0


def clear_curated() -> int:
    """Delete every curated answer. Returns how many were removed."""
    store = _get_curated_store()
    if store is None:
        return 0
    try:
        ids = (store._collection.get(include=[]) or {}).get("ids") or []
        if ids:
            store._collection.delete(ids=ids)
        return len(ids)
    except Exception as e:
        logging.warning(f"[FEEDBACK] Clear failed: {e}")
        return 0


# ---------------------------------------------------------------
# Usage analytics
# ---------------------------------------------------------------
def usage_summary(limit: int = 1000) -> Dict:
    """Aggregate stats over recent interactions, for the sidebar / a report."""
    rows = load_interactions(limit=limit)
    if not rows:
        return {"total": 0}

    routes: Dict[str, int] = {}
    intents: Dict[str, int] = {}
    latencies = []
    for r in rows:
        routes[r.get("route") or "unknown"] = routes.get(r.get("route") or "unknown", 0) + 1
        intents[r.get("intent") or "unknown"] = intents.get(r.get("intent") or "unknown", 0) + 1
        if r.get("elapsed"):
            latencies.append(r["elapsed"])

    latencies.sort()
    fb = load_feedback(limit=limit)
    return {
        "total": len(rows),
        "routes": routes,
        "intents": intents,
        "median_latency": latencies[len(latencies) // 2] if latencies else None,
        "up": sum(1 for f in fb if f.get("rating") == "up"),
        "down": sum(1 for f in fb if f.get("rating") == "down"),
    }
