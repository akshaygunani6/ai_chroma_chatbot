# knowledge_graph.py
"""
Lightweight Knowledge Graph layer for your RAG system.

- Stores entities & relations as a NetworkX DiGraph.
- Built incrementally during indexing from scraped page text.
- Queried at runtime to:
    * provide structured context for the LLM
    * occasionally give direct answers for attribute lookups
"""

import os
import re
import json
import logging
import pickle
from typing import List, Dict, Any, Optional, Tuple

# -------------------------------------------------
# NetworkX import (+ gpickle compatibility)
# -------------------------------------------------
try:
    import networkx as nx
    try:
        # NetworkX 3.x style
        from networkx.readwrite import gpickle as nx_gpickle
        _HAS_NX_GPICKLE = True
    except Exception:
        # Probably NetworkX 2.x (has nx.read_gpickle / nx.write_gpickle)
        nx_gpickle = None
        _HAS_NX_GPICKLE = False
except ImportError:
    nx = None
    nx_gpickle = None
    _HAS_NX_GPICKLE = False
    logging.warning("networkx is not installed. Knowledge graph features will be disabled.")

from langchain_core.documents import Document

# We intentionally do NOT import llm_client in modules that might be used
# without it (e.g. minimal indexer); but we will try to use it if present.
try:
    from factory import llm_client, LLM_MODEL_NAME
except Exception:
    llm_client = None
    LLM_MODEL_NAME = None

# Where to persist the graph
KG_GRAPH_PATH = os.getenv("KG_GRAPH_PATH", "data/knowledge_graph.gpickle")

_graph: Optional["nx.DiGraph"] = None


# =================================================
# Core graph management
# =================================================
def _load_graph_from_disk() -> "nx.DiGraph":
    """
    Internal helper: load graph from KG_GRAPH_PATH using plain pickle.
    This avoids NetworkX version differences around gpickle helpers.
    """
    if not os.path.exists(KG_GRAPH_PATH):
        logging.info("[KG] No persisted KG found. Starting with empty graph.")
        return nx.DiGraph()

    logging.info(f"[KG] Loading knowledge graph from {KG_GRAPH_PATH}")
    try:
        with open(KG_GRAPH_PATH, "rb") as f:
            g = pickle.load(f)
        if not isinstance(g, nx.Graph) and not isinstance(g, nx.DiGraph):
            logging.warning("[KG] Loaded object is not a NetworkX graph. Starting fresh.")
            return nx.DiGraph()
        return g
    except Exception as e:
        logging.warning(f"[KG] Failed to load graph: {e}. Starting fresh.")
        return nx.DiGraph()

def _ensure_graph_loaded() -> Optional["nx.DiGraph"]:
    """Ensure the in-memory graph is loaded (or created)."""
    global _graph
    if nx is None:
        return None

    if _graph is not None:
        return _graph

    # Load or create
    _graph = _load_graph_from_disk()
    return _graph


def persist_graph() -> None:
    """Persist the in-memory graph to disk using plain pickle."""
    if nx is None:
        return

    g = _ensure_graph_loaded()
    if g is None:
        return

    try:
        dir_name = os.path.dirname(KG_GRAPH_PATH)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        with open(KG_GRAPH_PATH, "wb") as f:
            pickle.dump(g, f)

        logging.info(f"[KG] Graph persisted to {KG_GRAPH_PATH}")
    except Exception as e:
        logging.warning(f"[KG] Failed to persist graph: {e}")


# =================================================
# Triple extraction (indexing-time)
# =================================================
def _extract_triples_with_llm(
    text: str,
    source_url: Optional[str] = None,
    topic: Optional[str] = None,
    max_chars: int = 4000,
) -> List[Dict[str, Any]]:
    """
    Use the LLM to extract (subject, predicate, object) triples.

    Returns a list of dicts:
    {
      "subject": str,
      "predicate": str,
      "object": str,
      "subject_type": str | null,
      "object_type": str | null,
      "year": int | null,
      "confidence": float | null
    }
    """
    if llm_client is None or LLM_MODEL_NAME is None:
        logging.debug("[KG] LLM client not available; skipping triple extraction.")
        return []

    snippet = (text or "")[:max_chars]

    system_prompt = (
        "You are an information extraction engine that builds knowledge graphs.\n"
        "Given a text snippet, extract factual triples as JSON.\n"
        "Each triple should be an object with keys:\n"
        "  - subject (string)\n"
        "  - predicate (string)\n"
        "  - object (string)\n"
        "  - subject_type (string or null)\n"
        "  - object_type (string or null)\n"
        "  - year (integer or null)\n"
        "  - confidence (float from 0 to 1, or null)\n"
        "Return ONLY a JSON array, nothing else."
    )

    user_prompt = (
        f"Source URL: {source_url or 'unknown'}\n"
        f"Topic (if any): {topic or 'unknown'}\n\n"
        f"Text:\n{snippet}\n"
    )

    try:
        # Through the shared pool, so indexing shares the same quota accounting
        # and failover as the query path. Indexing makes one LLM call per page,
        # so it is the largest consumer of the daily allowance.
        from llm import chat as _llm_chat
        completion = _llm_chat(
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_prompt}],
            temperature=0.0, max_tokens=800,
        )
        resp = completion.choices[0].message.content or "[]"

        # Try to extract the JSON array from the response
        m = re.search(r"\[.*\]", resp, re.DOTALL)
        json_str = m.group(0) if m else "[]"
        triples = json.loads(json_str)
        if not isinstance(triples, list):
            return []
        return triples
    except Exception as e:
        logging.warning(f"[KG] Triple extraction failed: {e}")
        return []


def add_document_to_graph(
    source_url: str,
    text: str,
    topic: Optional[str] = None,
    max_triples: int = 80,
) -> None:
    """
    Called at indexing time.

    - Extract triples from a full page text.
    - Add nodes and edges to the KG (in-memory only; caller decides when to persist).
    """
    if nx is None:
        return

    g = _ensure_graph_loaded()
    if g is None:
        return

    triples = _extract_triples_with_llm(text, source_url=source_url, topic=topic)
    if not triples:
        return

    # Limit to avoid runaway graph size from a single page
    triples = triples[:max_triples]
    added_edges = 0

    for t in triples:
        try:
            subj = (t.get("subject") or "").strip()
            pred = (t.get("predicate") or "").strip()
            obj = (t.get("object") or "").strip()
            if not subj or not pred or not obj:
                continue

            subj_type = t.get("subject_type") or None
            obj_type = t.get("object_type") or None
            year = t.get("year")
            conf = t.get("confidence", 0.9)

            # Normalize a bit
            subj_norm = subj.strip()
            obj_norm = obj.strip()
            pred_norm = pred.strip()

            # Add/update nodes
            if not g.has_node(subj_norm):
                g.add_node(subj_norm, name=subj_norm, type=subj_type)
            else:
                if subj_type and not g.nodes[subj_norm].get("type"):
                    g.nodes[subj_norm]["type"] = subj_type

            if not g.has_node(obj_norm):
                g.add_node(obj_norm, name=obj_norm, type=obj_type)
            else:
                if obj_type and not g.nodes[obj_norm].get("type"):
                    g.nodes[obj_norm]["type"] = obj_type

            # Add edge with attributes
            g.add_edge(
                subj_norm,
                obj_norm,
                label=pred_norm,
                source_url=source_url,
                topic=topic,
                year=year,
                confidence=conf,
            )
            added_edges += 1
        except Exception as e:
            logging.debug(f"[KG] Failed to add triple {t}: {e}")
            continue

    logging.info(f"[KG] Added {added_edges} triples from {source_url}.")


# =================================================
# Query-time helpers
# =================================================
def _find_candidate_nodes(entity: str) -> List[str]:
    g = _ensure_graph_loaded()
    if g is None or not entity or g.number_of_nodes() == 0:
        return []

    entity_low = entity.lower()
    candidates: List[str] = []
    for node, data in g.nodes(data=True):
        name = str(data.get("name") or node)
        if entity_low in name.lower():
            candidates.append(node)
    return candidates


def _build_facts_for_nodes(
    nodes: List[str],
    max_hops: int = 2,
    max_facts: int = 120,
) -> Tuple[str, List[str]]:
    """
    Build a human-readable list of facts (edges) around a set of nodes.
    Returns (facts_text, source_urls).
    """
    g = _ensure_graph_loaded()
    if g is None or not nodes:
        return "", []

    if nx is None:
        return "", []

    facts: List[str] = []
    source_urls = set()

    try:
        # For each node, take its ego graph up to N hops
        for n in nodes:
            ego = nx.ego_graph(g, n, radius=max_hops)
            for u, v, data in ego.edges(data=True):
                label = data.get("label") or "related_to"
                year = data.get("year")
                line = f"{u} -[{label}"
                if year:
                    line += f" ({year})"
                line += f"]-> {v}"
                facts.append(line)

                url = data.get("source_url")
                if url:
                    source_urls.add(url)

                if len(facts) >= max_facts:
                    break
            if len(facts) >= max_facts:
                break
    except Exception as e:
        logging.warning(f"[KG] Failed to build ego facts: {e}")

    # de-duplicate while preserving order
    facts = list(dict.fromkeys(facts))
    return "\n".join(facts), list(source_urls)


def _find_direct_attribute_edge(
    entity_nodes: List[str],
    attribute: str,
) -> Optional[Dict[str, Any]]:
    """
    Very simple heuristic to find an edge that directly corresponds
    to the requested attribute (e.g., 'ceo', 'partner', 'capital', etc.).
    """
    g = _ensure_graph_loaded()
    if g is None or not entity_nodes or not attribute:
        return None

    attr_low = attribute.lower()
    best: Optional[Dict[str, Any]] = None

    for u, v, data in g.edges(data=True):
        if u not in entity_nodes and v not in entity_nodes:
            continue
        label = str(data.get("label") or "").lower()
        if not label:
            continue

        # loose string match
        if attr_low in label or label in attr_low:
            year = data.get("year") or 0
            conf = data.get("confidence") or 0.9
            score = (year, conf)
            if best is None or score > best["score"]:
                best = {
                    "u": u,
                    "v": v,
                    "data": data,
                    "score": score,
                }

    return best


def build_kg_context_for_query(
    query: str,
    entity: Optional[str] = None,
    attribute: Optional[str] = None,
    max_hops: int = 2,
) -> Tuple[Optional[Document], Optional[str]]:
    """
    Main entrypoint used by rag_core:

    Returns:
      (kg_context_document, direct_answer_or_None)

    - kg_context_document: a synthetic Document with a textual list of facts.
      It can be prepended to the RAG context.
    - direct_answer: for some attribute lookups we can give a direct,
      conflict-resolved KG-based answer (string) or None if we can't.
    """
    if nx is None:
        return None, None

    g = _ensure_graph_loaded()
    if g is None or g.number_of_nodes() == 0:
        return None, None

    if not entity:
        # No structured entity from intent engine; we only add
        # KG facts when we know *who/what* we are about.
        return None, None

    candidate_nodes = _find_candidate_nodes(entity)
    if not candidate_nodes:
        return None, None

    facts_text, source_urls = _build_facts_for_nodes(candidate_nodes, max_hops=max_hops)
    if not facts_text:
        return None, None

    header_lines: List[str] = []
    header_lines.append(
        f"Structured facts from the knowledge graph related to '{entity}':"
    )
    if attribute:
        header_lines.append(f"(User is asking about attribute: '{attribute}')")

    body = "\n".join(header_lines) + "\n\n" + facts_text
    kg_doc = Document(
        page_content=body,
        metadata={
            "source": "knowledge_graph",
            "entity": entity,
            "attribute": attribute,
            "kg_sources": source_urls,
        },
    )

    direct_answer: Optional[str] = None
    if attribute:
        best_edge = _find_direct_attribute_edge(candidate_nodes, attribute)
        if best_edge:
            u = best_edge["u"]
            v = best_edge["v"]
            data = best_edge["data"]
            label = data.get("label") or attribute
            year = data.get("year")
            src = data.get("source_url") or "unknown"

            # Generic but precise phrasing
            if u in candidate_nodes:
                other = v
            else:
                other = u

            if year:
                direct_answer = (
                    f"According to the knowledge graph, the '{attribute}' of '{entity}' "
                    f"is '{other}' (relation: '{label}', year: {year})."
                )
            else:
                direct_answer = (
                    f"According to the knowledge graph, the '{attribute}' of '{entity}' "
                    f"is '{other}' (relation: '{label}')."
                )
            direct_answer += f"\n\n(This is derived from structured data, primarily sourced from: {src})"

    return kg_doc, direct_answer
