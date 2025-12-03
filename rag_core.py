
# rag_core.py
"""
Online Query Application (Hybrid-Fallback Model).

- Uses universal intent engine (LLM-based) from utils.detect_intent_dynamic
- Progressive deepening:
  1. FAST snippet Google results -> LLM synthesis
  2. Optional DEEP Playwright scrape for open, complex queries
- Smart local vs web routing based on similarity + lexical overlap
- Redis answer caching
"""

import logging
import re
import json
import concurrent.futures
from typing import List, Dict, Tuple, Optional, Generator
from urllib.parse import urlparse
from datetime import datetime
import httpx
import time

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from factory import (
    chroma, embeddings, reranker, llm_client,
    USE_CROSS_ENCODER, LLM_MODEL_NAME
)

from utils import (
    embed_query_text, embed_texts, cosine_sim, _lexical_score,
    detect_intent_dynamic, google_search_sync, HEADERS, clean_html, fetch_page_robust_sync
)
import config
from cache_redis import cache_get_answer, cache_set_answer

from knowledge_graph import build_kg_context_for_query  # NEW

# Local last-query tracking (simple)
_LAST_QUERY_EMB: Optional[np.ndarray] = None
_LAST_QUERY_TEXT: Optional[str] = None


# -------------------------
# TOPIC CHANGE HELPERS
# -------------------------
def is_local_match_strong(scores: List[float]) -> float:
    if not scores:
        return 0.0
    return scores[0]


def topic_changed(q_emb: np.ndarray) -> Tuple[bool, float]:
    global _LAST_QUERY_EMB
    try:
        if _LAST_QUERY_EMB is None:
            return True, 0.0
        sim = float(cosine_sim(q_emb, _LAST_QUERY_EMB)[0, 0])
        logging.debug(f"Topic similarity to last query: {sim:.3f}")
        return sim < config.TOP_SIM_TOPIC_THRESHOLD, sim
    except Exception:
        return True, 0.0


def _update_last_query_state(query: str, q_emb: np.ndarray):
    global _LAST_QUERY_EMB, _LAST_QUERY_TEXT
    _LAST_QUERY_EMB = q_emb
    _LAST_QUERY_TEXT = query


# -------------------------
# SMART FACT SYNTHESIS
# -------------------------
def synthesize_smart_fact_answer(
    query: str,
    attribute: str,
    extraction_result: dict,
    is_local: bool = False
) -> Generator[str, None, None]:
    if not llm_client:
        logging.error("No LLM client available for smart synthesis.")
        yield "An error occurred during synthesis."
        return

    value = extraction_result.get('value', 'N/A')
    evidence = extraction_result.get('evidence', 'N/A')
    source_url = extraction_result.get('source_url', 'unknown')
    today_date = datetime.now().strftime("%B %d, %Y")

    if is_local:
        citation_instruction = "4.  **Be Precise:** Do not add any information not supported by the evidence."
        example_1_answer = "  - Your Answer: Vivek Dhawan is currently 63 years old, and will turn 64 later this year."
        example_2_answer = "  - Your Answer: Vivek Dhawan is 64 years old, as he was born on January 15, 1961."
        example_3_answer = "  - Your Answer: The capital of Finland is Helsinki."
    else:
        citation_instruction = (
            "4.  **Cite Your Source:** After your answer, provide the source URL in brackets, like this: [https://...].\n"
            "5.  **Be Precise:** Do not add any information not supported by the evidence."
        )
        example_1_answer = "  - Your Answer: Vivek Dhawan is currently 63 years old, and will turn 64 later this year. [https://...]"
        example_2_answer = "  - Your Answer: Vivek Dhawan is 64 years old, as he was born on January 15, 1961. [https://...]"
        example_3_answer = "  - Your Answer: The capital of Finland is Helsinki. [https://...]"

    system_prompt = (
        "You are a helpful reasoning engine. You receive:\n"
        f"- Question: {query}\n"
        f"- Attribute: {attribute}\n"
        f"- Extracted value: {value}\n"
        f"- Evidence text: {evidence}\n"
        f"- Today's date: {today_date}\n\n"
        "You must:\n"
        "1. Interpret the extracted value carefully.\n"
        "2. If it is a date of birth and the user asked for age, compute the age as of today.\n"
        "3. Give a single clear answer, in one or two sentences.\n"
        f"{citation_instruction}\n\n"
        "EXAMPLES (not related to this user question):\n"
        f"{example_1_answer}\n"
        f"{example_2_answer}\n"
        f"{example_3_answer}\n"
        "--- END EXAMPLES ---\n\n"
        "Your final, helpful answer:"
    )

    try:
        stream = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.0,
            max_tokens=600,
            stream=True
        )
        full_response = ""
        for chunk in stream:
            try:
                content = None
                if hasattr(chunk, "choices") and chunk.choices:
                    delta = getattr(chunk.choices[0], "delta", None)
                    if delta:
                        content = getattr(delta, "content", None)
                    else:
                        content = getattr(chunk.choices[0], "text", None)
                if content:
                    full_response += content
                    yield content
            except Exception:
                logging.debug("Non-fatal stream chunk parse error in smart fact synthesis.")
                continue

        if not is_local and isinstance(source_url, str) and source_url.startswith("http"):
            yield f"\n\n**Sources:**\n- {source_url}"
    except Exception as e:
        logging.warning(f"Smart Fact Synthesis LLM failed: {e}")
        yield f"I found this fact: {value}"
        if not is_local and isinstance(source_url, str) and source_url.startswith("http"):
            yield f" [{source_url}]"


# -------------------------
# RETRIEVAL + RERANKING
# -------------------------
def mmr_select(query: str, q_emb: np.ndarray, candidates: List[Document],
               k: int = config.MAX_CONTEXT_CHUNKS, lambda_mult: float = 0.5) -> List[Document]:
    if not candidates:
        return []
    texts = [d.page_content for d in candidates]
    text_embs = embed_texts(texts)
    if text_embs.size == 0:
        return []
    sims = cosine_sim(q_emb, text_embs)[0]
    selected_docs: List[Document] = []
    selected_embs: List[np.ndarray] = []
    remaining = set(range(len(candidates)))
    if not remaining:
        return []
    first_idx = int(np.argmax(sims))
    selected_docs.append(candidates[first_idx])
    selected_embs.append(text_embs[first_idx])
    remaining.remove(first_idx)

    while len(selected_docs) < min(k, len(candidates)) and remaining:
        mmr_scores = []
        sel_embs_stack = np.array(selected_embs)
        for i in list(remaining):
            relevance = sims[i]
            if sel_embs_stack.size > 0:
                try:
                    diversity_sims = cosine_sim(text_embs[i].reshape(1, -1), sel_embs_stack)
                    diversity = float(np.max(diversity_sims))
                except Exception:
                    diversity = 0.0
            else:
                diversity = 0.0
            mmr_score = (1 - lambda_mult) * relevance - lambda_mult * diversity
            mmr_scores.append((mmr_score, i))
        mmr_scores.sort(reverse=True, key=lambda x: x[0])
        sel_i = mmr_scores[0][1]
        selected_docs.append(candidates[sel_i])
        selected_embs.append(text_embs[sel_i])
        remaining.remove(sel_i)
    return selected_docs


def _rerank_web_results_fast(
    query: str,
    entity: Optional[str],
    raw_results: List[Dict],
    top_k: int = 6,
    min_score: float = 0.35,
) -> List[Dict]:
    """
    Fast, fully dynamic reranker for Google results.

    Uses:
      - semantic similarity (embeddings)
      - entity lexical signal (name in title/snippet)

    No cross-encoder and no hard-coded domain blocking.
    """

    if not raw_results:
        return []

    texts = []
    for r in raw_results:
        title = r.get("title") or ""
        snippet = r.get("snippet") or ""
        texts.append(f"{title} {snippet}".strip())

    # 1) Query embedding + semantic similarity
    try:
        q_emb = embed_query_text(query)  # shape (1, d)
        doc_embs = embed_texts(texts)    # shape (n, d)
        if doc_embs.size > 0:
            sem_scores = cosine_sim(q_emb, doc_embs)[0]  # (n,)
        else:
            sem_scores = np.zeros(len(raw_results), dtype=float)
    except Exception as e:
        logging.warning(f"[WEB] Semantic scoring failed: {e}")
        sem_scores = np.zeros(len(raw_results), dtype=float)

    # 2) Entity lexical score (how many times entity appears)
    ent_scores = np.zeros(len(raw_results), dtype=float)
    if entity:
        e_low = entity.lower()
        # also consider last name token if present
        tokens = [t for t in e_low.split() if t]
        last_name = tokens[-1] if tokens else None

        for i, r in enumerate(raw_results):
            title = (r.get("title") or "").lower()
            snippet = (r.get("snippet") or "").lower()
            score = 0.0
            if e_low in title:
                score += 1.5
            if e_low in snippet:
                score += 1.0
            if last_name and last_name in title:
                score += 0.5
            if last_name and last_name in snippet:
                score += 0.25
            ent_scores[i] = score

    # 3) Normalize helper
    def _norm(arr):
        arr = np.array(arr, dtype=float)
        if arr.size == 0:
            return arr
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-9:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn + 1e-12)

    sem_norm = _norm(sem_scores)
    ent_norm = _norm(ent_scores)

    # 4) Final score – tune weights as needed
    final_scores = 0.65 * sem_norm + 0.35 * ent_norm

    idxs = np.argsort(final_scores)[::-1]
    ranked: List[Dict] = []
    for i in idxs:
        if final_scores[i] < min_score:
            continue
        r = raw_results[i].copy()
        r["_score"] = float(final_scores[i])
        ranked.append(r)
        if len(ranked) >= top_k:
            break

    if ranked:
        logging.info(
            f"[WEB] Fast rerank: {len(raw_results)}→{len(ranked)} "
            f"(top={ranked[0].get('url')}, score={ranked[0]['_score']:.3f})"
        )
    else:
        logging.info("[WEB] Fast rerank dropped all results (no score above threshold).")

    return ranked


def combined_rerank(query: str, q_emb: np.ndarray, docs: List[Document],
                    alpha: float = 0.7, use_cross_encoder: bool = True) -> List[Document]:
    if not docs:
        return []
    texts = [d.page_content or "" for d in docs]
    lex_scores = _lexical_score(query, texts)
    sem_scores = None

    if use_cross_encoder and reranker:
        try:
            pairs = [(query, t) for t in texts]
            sem = reranker.predict(pairs)
            sem_scores = np.array(sem, dtype=float)
        except Exception as e:
            logging.warning(f"Cross-encoder predict failed: {e}")
            sem_scores = None

    if sem_scores is None:
        try:
            doc_embs = embed_texts(texts)
            sem_scores = cosine_sim(q_emb, doc_embs)[0] if doc_embs.size > 0 else np.zeros(len(texts), dtype=float)
        except Exception as e:
            logging.warning(f"Semantic embedding scoring failed: {e}")
            sem_scores = np.zeros(len(texts), dtype=float)

    def _normalize(arr: np.ndarray) -> np.ndarray:
        arr = np.array(arr, dtype=float)
        if arr.size == 0:
            return arr
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-9:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn + 1e-12)

    sem_norm = _normalize(sem_scores)
    lex_norm = _normalize(lex_scores)
    final_scores = alpha * sem_norm + (1.0 - alpha) * lex_norm
    idx_sorted = np.argsort(final_scores)[::-1]
    return [docs[i] for i in idx_sorted]


# -------------------------
# QA HELPERS
# -------------------------
def context_contains_attribute(attr: str, query: str, context_chunks: List[Document]) -> bool:
    if not context_chunks:
        return False
    attr_low = (attr or "").lower()
    for c in context_chunks:
        txt = (c.page_content or "").lower()
        if not txt:
            continue
        if attr_low and attr_low in txt:
            if any(tok in attr_low for tok in ("age", "born", "birth", "birthday", "dob", "year")):
                if config.NUMBER_REGEX.search(txt):
                    return True
            else:
                return True
        if "age" in attr_low or attr_low in ("age", "birth", "born", "birthday", "dob"):
            if config.NUMBER_REGEX.search(txt):
                return True
    return False


def synthesize_answer_with_llm(query: str, context: List[Document], is_local: bool = False) -> Generator[str, None, None]:
    if not context:
        yield "The provided context does not contain this information."
        return
    if not llm_client:
        logging.error("No LLM client available for synthesis.")
        yield "An error occurred during synthesis."
        return

    valid_sources = [
        c.metadata.get("source") for c in context
        if c.metadata.get("source") and isinstance(c.metadata.get("source"), str) and c.metadata.get("source").startswith("http")
    ]
    valid_sources = list(set(valid_sources))

    if not is_local and len(valid_sources) > 0:
        citation_instruction = "3. You MUST cite your sources. After a fact or paragraph, place the source URL in brackets, like this: [https://...]."
    else:
        citation_instruction = "3. Do NOT include any source citations."

    ctx_lines = []
    for c in context:
        src = c.metadata.get("source") if c.metadata else "unknown"
        txt = (c.page_content or "")[:1200].strip().replace("\n", " ")
        ctx_lines.append(f"[Source: {src}]\n{txt}")
    context_block = "\n\n".join(ctx_lines)[:config.MAX_TOKENS_CONTEXT * 4]

    system = (
        "You are a succinct, factual assistant. Answer ONLY using the given context.\n"
        "Never answer that you need more details or a specific question: the question IS already provided.\n"
        "If the answer is not in the context, say so explicitly.\n"
        f"{citation_instruction}"
    )
    user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"

    try:
        stream = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            temperature=0.05,
            max_tokens=600,
            stream=True
        )
        full_response = ""
        for chunk in stream:
            try:
                content = None
                if hasattr(chunk, "choices") and chunk.choices:
                    delta = getattr(chunk.choices[0], "delta", None)
                    if delta:
                        content = getattr(delta, "content", None)
                    else:
                        content = getattr(chunk.choices[0], "text", None)
                if content:
                    full_response += content
                    yield content
            except Exception:
                logging.debug("Non-fatal stream chunk parse error in factual synthesis.")
                continue

        if not is_local and valid_sources:
            source_list = "\n".join([f"- {s}" for s in valid_sources])
            yield f"\n\n**Sources:**\n{source_list}"
    except Exception as e:
        logging.warning(f"Factual Synthesis LLM failed: {e}")
        yield "An error occurred while generating the answer."


def synthesize_creative_answer_with_llm(query: str, context: List[Document], is_local: bool = False) -> Generator[str, None, None]:
    if not context:
        yield "The provided context does not have the specific details to answer this question well."
        return
    if not llm_client:
        logging.error("No LLM client available for creative synthesis.")
        yield "An error occurred during synthesis."
        return

    valid_sources = [
        c.metadata.get("source") for c in context
        if c.metadata.get("source") and isinstance(c.metadata.get("source"), str) and c.metadata.get("source").startswith("http")
    ]
    valid_sources = list(set(valid_sources))

    if not is_local and len(valid_sources) > 0:
        citation_instruction = "5. You MUST cite your sources. After a fact or paragraph, place the source URL in brackets, like this: [https://...]."
    else:
        citation_instruction = "5. Do NOT include any source citations."

    ctx_lines = []
    for c in context:
        src = c.metadata.get("source", "unknown")
        txt = (c.page_content or "").strip().replace("\n", " ")
        ctx_lines.append(f"[Source: {src}]\n{txt}")
    context_block = "\n\n".join(ctx_lines)[:(config.MAX_TOKENS_CONTEXT * 2)]

    system = (
        "You are a helpful, enthusiastic, and knowledgeable expert assistant.\n"
        "Use the context to deeply answer the question with clear structure and reasoning.\n"
        "Never say you need a more specific question—the question is already given.\n"
        f"{citation_instruction}"
    )
    user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\n\nHelpful Answer:"

    try:
        stream = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            temperature=0.2,
            max_tokens=1200,
            stream=True
        )
        full_response = ""
        for chunk in stream:
            try:
                content = None
                if hasattr(chunk, "choices") and chunk.choices:
                    delta = getattr(chunk.choices[0], "delta", None)
                    if delta:
                        content = getattr(delta, "content", None)
                    else:
                        content = getattr(chunk.choices[0], "text", None)
                if content:
                    full_response += content
                    yield content
            except Exception:
                logging.debug("Non-fatal stream chunk parse error in creative synthesis.")
                continue

        if not is_local and valid_sources:
            source_list = "\n".join([f"- {s}" for s in valid_sources])
            yield f"\n\n**Sources:**\n{source_list}"
    except Exception as e:
        logging.warning(f"Creative Synthesis LLM failed: {e}")
        yield "An error occurred while generating the answer."


# -------------------------
# EXTRACTOR PASS
# -------------------------
def _llm_extractor_pass(
    query: str,
    entity: Optional[str],
    attribute: Optional[str],
    context_chunks: List[Document]
) -> Optional[dict]:
    if not llm_client:
        logging.error("No LLM client available for extractor pass.")
        return None

    context_blob = ""
    source_map = {}
    for chunk in context_chunks:
        text = chunk.page_content
        source = chunk.metadata.get("source", "unknown")
        marker = f"[SOURCE: {source}]"
        context_blob += f"\n{marker}\n{text}\n"
        source_map[marker] = source

    system_prompt = (
        "You are a high-precision data extractor.\n"
        "You will be given multiple text snippets with markers like [SOURCE: ...].\n"
        "Your job is to find the best possible value for the requested attribute.\n"
        "Return ONLY a JSON object with:\n"
        "{\n"
        '  "found": bool,\n'
        '  "value": str | null,\n'
        '  "evidence": str | null,\n'
        '  "source_marker": str | null\n'
        "}\n"
    )

    user_prompt = (
        f"User is looking for a specific attribute: '{attribute}'\n"
        f"About the entity: '{entity}'\n"
        f"Original query: '{query}'\n\n"
        "--- START TEXT BLOB ---\n"
        f"{context_blob}\n"
        "--- END TEXT BLOB ---\n"
        "Scan the text and extract the information. Remember to respond ONLY with the JSON object."
    )

    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,
            max_tokens=400,
        )
        response_text = completion.choices[0].message.content
        m = re.search(r"\{.*\}", response_text, re.DOTALL)
        parsed_json = json.loads(m.group(0)) if m else {}
        if parsed_json.get("found"):
            marker = parsed_json.get("source_marker")
            parsed_json["source_url"] = source_map.get(marker, "unknown")
        return parsed_json
    except Exception as e:
        logging.error(f"Extractor LLM pass failed: {e}")
        return None

# -------------------------
# FAST (SNIPPET) LIVE FALLBACK
# -------------------------

def snippet_search_and_answer_live(
    query: str,
    entity: Optional[str],
    attribute: Optional[str],
    intent_type: Optional[str]
) -> Generator[str, None, None]:
    logging.info(f"LIVE SNIPPET FALLBACK: Performing snippet search for: {query}")
    yield "I didn't have that in my local knowledge base, so I performed a live web search... ⚡\n\n"

    # 🔍 Build a slightly smarter Google query for attribute lookups
    search_q = query
    if entity and attribute:
        attr = attribute.lower()
        # normalize some common attributes
        if any(k in attr for k in ("wife", "husband", "spouse", "partner")):
            attr_term = "spouse"
        elif "age" in attr or "old" in attr:
            attr_term = "age"
        elif any(k in attr for k in ("birth", "born", "birthday", "dob")):
            attr_term = "date of birth"
        elif "party" in attr:
            attr_term = "political party"
        else:
            attr_term = attr
        search_q = f"\"{entity}\" {attr_term}"

    logging.info(f"[WEB] Using search query: {search_q}")

    # 1) Call Google CSE
    try:
        raw_results = google_search_sync(search_q, max_results=10)
    except Exception as e:
        logging.error(f"Live Google search failed: {e}")
        yield "My apologies, the live web search failed."
        return

    # 2) If nothing, go straight to deep search
    if not raw_results or all(not r.get("snippet") for r in raw_results):
        logging.warning("Snippet search returned no usable results.")
        yield "I tried looking online but did not get enough information to answer. Let me try a deeper search... 🔍\n\n"
        for chunk in deep_search_and_answer_live(query, embed_query_text(query), entity, attribute, intent_type):
            yield chunk
        return

    # 3) Fast rerank to keep only truly relevant results (dynamic, no domain list)
    results = _rerank_web_results_fast(query=search_q, entity=entity, raw_results=raw_results, top_k=6, min_score=0.2)

    if not results or all(not r.get("snippet") for r in results):
        logging.warning("Snippet search returned no usable results after fast reranking.")
        yield "I tried looking online but did not get enough information to answer. Let me try a deeper search... 🔍\n\n"
        for chunk in deep_search_and_answer_live(query, embed_query_text(query), entity, attribute, intent_type):
            yield chunk
        return

    # 4) Build context chunks from the filtered results
    context_chunks: List[Document] = []
    sources_set = set()
    for res in results:
        url = res.get("url")
        snippet = res.get("snippet") or ""
        if not url or not isinstance(url, str):
            continue
        if not url.startswith("http"):
            continue
        doc = Document(page_content=snippet, metadata={"source": url})
        context_chunks.append(doc)
        sources_set.add(url)

    # 5) Attribute lookup path (use extractor pass)
    if entity and attribute and intent_type == "attribute_lookup":
        logging.info(f"Extractor Pass: Hunting for attribute='{attribute}' in snippets.")
        extraction_result = _llm_extractor_pass(query, entity, attribute, context_chunks)
        if extraction_result and extraction_result.get("found"):
            logging.info("Extractor Pass: SUCCESS")
            for chunk in synthesize_smart_fact_answer(query, attribute, extraction_result, is_local=False):
                yield chunk
            return
        else:
            logging.warning("Extractor Pass: FAILED. Fact not in snippets.")
            yield (
                f"I found information about '{entity}', but I could not find a specific answer for "
                f"their '{attribute}'.\n\nHere is a general summary of what I found:\n\n"
            )
            general_query = f"Tell me about {entity}"
            for chunk in synthesize_creative_answer_with_llm(general_query, context_chunks, is_local=False):
                yield chunk
            return

    # 6) Open / fact / recommendation style queries – synthesis
    if intent_type in ["open_question", "comparison", "definition", "fact_lookup", "recommendation"]:
        logging.info("Using CREATIVE synthesizer for open-ended snippet query.")
        yield "Here is a detailed breakdown I found:\n\n"
        for chunk in synthesize_creative_answer_with_llm(query, context_chunks, is_local=False):
            yield chunk
    else:
        logging.info("Using FACTUAL synthesizer for simple snippet query.")
        yield "Here's what I found:\n\n"
        for chunk in synthesize_answer_with_llm(query, context_chunks, is_local=False):
            yield chunk


# -------------------------
# DEEP (PLAYWRIGHT) LIVE FALLBACK
# -------------------------
def _deep_fetch_with_playwright(url: str) -> Tuple[str, str]:
    """
    Helper function for ProcessPoolExecutor.
    Uses Playwright sync API in a separate process.
    """
    from playwright.sync_api import sync_playwright

    logging.info(f"[Deep Fetch] Playwright fetch for URL: {url}")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
            context = browser.new_context(
                user_agent=HEADERS["User-Agent"],
                java_script_enabled=True
            )
            page = context.new_page()

            def handle_route(route):
                if route.request.resource_type in ("image", "media", "font", "stylesheet", "manifest"):
                    route.abort()
                else:
                    route.continue_()

            page.route("**/*", handle_route)

            page.goto(url, timeout=45000, wait_until="domcontentloaded")
            html = page.content()
            text = page.evaluate("() => document.body.innerText")

            browser.close()

            if not html or not text or len(text) < 100:
                return url, ""
            return url, clean_html(html)
    except Exception as e:
        logging.warning(f"Playwright sync fetch failed for {url}: {e}")
        return url, ""


def deep_search_and_answer_live(
    query: str,
    q_emb: np.ndarray,
    entity: Optional[str],
    attribute: Optional[str],
    intent_type: Optional[str]
) -> Generator[str, None, None]:
    logging.info(f"LIVE DEEP FALLBACK: Performing full scrape for: {query}")
    yield "This is a complex question, so I'm performing a deep search of live web pages... 🕵️‍♂️\n\n"

    try:
        results = google_search_sync(query, max_results=6)
        urls = [
            res["url"] for res in results
            if res.get("url") and isinstance(res.get("url"), str) and res.get("url").startswith("http")
        ]
    except Exception as e:
        logging.error(f"Live Google search failed: {e}")
        yield "My apologies, the live web search failed."
        return

    if not urls:
        yield "I couldn't find any relevant documents on the web for this query."
        return

    max_workers = min(3, len(urls))
    fetched_docs: List[Document] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    logging.info(f"Deep scraping {len(urls)} URLs using {max_workers} processes (Playwright-safe mode)...")

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_page_robust_sync, url): url for url in urls}

        for future in concurrent.futures.as_completed(futures):
            try:
                url_str, text = future.result(timeout=120)
                if text:
                    doc = Document(
                        page_content=text,
                        metadata={"source": url_str, "domain": urlparse(url_str).netloc}
                    )
                    chunks = splitter.split_documents([doc])
                    fetched_docs.extend(chunks)
            except Exception as e:
                failed_url = futures[future]
                logging.warning(f"⚠️ Deep fetch failed for {failed_url}: {e}")

    if not fetched_docs:
        yield "I found web pages but could not extract any readable content (likely due to JavaScript blocking)."
        return

    logging.info(f"Deep Fallback: Reranking {len(fetched_docs)} chunks...")
    yield "Web pages retrieved. Analyzing and synthesizing an answer...\n\n"

    try:
        ranked = combined_rerank(query, q_emb, fetched_docs, use_cross_encoder=USE_CROSS_ENCODER)
    except Exception as e:
        logging.warning(f"Reranking failed: {e}")
        ranked = fetched_docs

    context = [d for d in ranked if len(d.page_content) > 0][:config.MAX_CONTEXT_CHUNKS]

    if not context:
        yield "I found and processed web content, but none of it seemed relevant to the query."
        return

    logging.info("Using CREATIVE synthesizer for deep query.")
    for chunk in synthesize_creative_answer_with_llm(query, context, is_local=False):
        yield chunk


# -------------------------
# MAIN QUERY FUNCTION
# -------------------------
def answer_question_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Generator[str, None, None]:
    logging.info(f"[QUERY] {query}")

    # 1) Redis cache check
    cached = cache_get_answer(query)
    if cached:
        logging.info(f"Cache hit for query: {query}")
        yield f"⚡ Cached Answer:\n\n{cached}"
        return
    else:
        logging.info("Cache miss — proceeding with normal flow.")

    # 2) Embed query
    try:
        q_emb = embed_query_text(query)
    except Exception as e:
        logging.error(f"Failed to embed query: {e}")
        yield "There was an error processing the request."
        return

    try:
        new_topic, topic_sim = topic_changed(q_emb)
    except Exception:
        new_topic, topic_sim = True, 0.0

    try:
        _update_last_query_state(query, q_emb)
    except Exception:
        pass

    # 3) Local retrieval
    try:
        results = chroma.similarity_search_by_vector_with_relevance_scores(
            q_emb[0].tolist(),
            k=30
        )
        candidates = [doc for doc, score in results]
        scores = [score for doc, score in results]
    except Exception as e:
        logging.warning(f"Local retrieval failed: {e}")
        candidates, scores = [], []

    top_sim = is_local_match_strong(scores)
    logging.info(f"Local top similarity = {top_sim:.3f}")

    # 4) Intent detection (universal engine)
    try:
        entity, attribute, intent_type = detect_intent_dynamic(query, convo_history=convo_history)
    except Exception as e:
        logging.warning(f"Intent detection failed: {e}")
        entity, attribute, intent_type = None, None, "open_question"
    logging.info(f"Intent: entity='{entity}', attribute='{attribute}', type='{intent_type}'")

    # --- NEW: Knowledge Graph pre-check ---
    kg_context_doc = None
    kg_direct_answer = None
    try:
        kg_context_doc, kg_direct_answer = build_kg_context_for_query(
            query=query,
            entity=entity,
            attribute=attribute,
            max_hops=2,
        )
    except Exception as e:
        logging.debug(f"[KG] Failed to build KG context: {e}")
        kg_context_doc, kg_direct_answer = None, None

    # If we have a very structured attribute lookup and KG can answer it directly,
    # we can short-circuit here for maximum precision.
    if kg_direct_answer and intent_type == "attribute_lookup":
        logging.info("[KG] Returning direct attribute answer from knowledge graph.")
        try:
            cache_set_answer(query, kg_direct_answer)
        except Exception:
            pass
        yield kg_direct_answer
        return
    # --- END NEW ---

    is_open_or_comparative = (
        intent_type in [
            "open_question", "comparison", "definition",
            "recommendation", "fact_lookup", "news_query",
            "forecast", "stock_recommendation", "financial_advice", "opinion"
        ] or (intent_type == "attribute_lookup" and attribute is None)
    )
    is_lexically_weak = False

    if candidates:
        try:
            test_docs = candidates[:config.TOP_LEXICAL_DOCS]
            test_texts = [d.page_content or "" for d in test_docs]
            lex_scores = _lexical_score(query, test_texts)
            lex_max = float(np.max(lex_scores)) if lex_scores.size else 0.0

            if lex_max < config.LEXICAL_THRESHOLD:
                is_lexically_weak = True
                logging.warning(f"Lexical overlap is WEAK ({lex_max:.3f}). Local context may be irrelevant.")
            else:
                logging.info(f"Lexical overlap is strong ({lex_max:.3f}).")
        except Exception as e:
            logging.debug(f"Lexical verification failed: {e}")

    # 5) Go-to-Web decision
    if (top_sim < config.BEST_SCORE_WEAK) or is_lexically_weak or is_open_or_comparative:
        if top_sim < config.BEST_SCORE_WEAK:
            logging.warning(f"Local KB weak (top_sim={top_sim:.3f}). Forcing live fallback.")
        elif is_lexically_weak:
            logging.warning("Local KB strong but lexically irrelevant. Forcing live fallback.")
        elif is_open_or_comparative:
            logging.warning("Open or realtime query. Forcing live fallback for freshness.")

        # add to indexing queue for offline worker
        try:
            with open(config.INDEXING_QUEUE_FILE, "a") as f:
                f.write(f"{query}\n")
        except Exception as e:
            logging.debug(f"Failed to enqueue query for indexing: {e}")

        # FAST PASS
        logging.info("ROUTER: Fast snippet search (Pass 1).")
        full_response = ""
        try:
            for chunk in snippet_search_and_answer_live(query, entity, attribute, intent_type):
                full_response += chunk
                yield chunk
        except Exception as e:
            logging.warning(f"Snippet fallback raised: {e}")
            yield "An error occurred while performing the fast web fallback."

        if full_response.strip():
            cache_set_answer(query, full_response)
            logging.info(f"Cached snippet response for query: {query}")

        # DEEP PASS (for open-style queries)
        if is_open_or_comparative:
            logging.info("ROUTER: Deep scrape search (Pass 2).")
            yield "\n\n---\n*Performing a deeper analysis for more detail...* 🕵️‍♂️\n\n"
            try:
                deep_response = ""
                for chunk in deep_search_and_answer_live(query, q_emb, entity, attribute, intent_type):
                    deep_response += chunk
                    yield chunk
                if deep_response.strip():
                    cache_set_answer(query, deep_response)
                    logging.info(f"Cached deep response for query: {query}")
            except Exception as e:
                logging.warning(f"Deep fallback raised: {e}")
                yield "An error occurred while performing the deep web fallback."
        return

    # 6) FAST PATH (Local KB)
    logging.info("Local KB is strong and relevant. Answering from database.")
    full_response = ""

    if (top_sim > config.HIGH_CONFIDENCE_THRESHOLD and
        intent_type == "attribute_lookup" and
        not is_lexically_weak):
        logging.info(f"CONFIDENT SHORTCUT: Top score {top_sim:.3f} high. Skipping rerank.")
        context = candidates[:config.MAX_CONTEXT_CHUNKS]
    else:
        logging.info("UNCERTAIN PATH: Running MMR + reranking.")
        try:
            selected = mmr_select(query, q_emb, candidates)
            ranked = combined_rerank(query, q_emb, selected, use_cross_encoder=USE_CROSS_ENCODER)
            context = [d for d in ranked if len(d.page_content) > 0][:config.MAX_CONTEXT_CHUNKS]
        except Exception as e:
            logging.warning(f"Reranking failed: {e}")
            context = candidates[:config.MAX_CONTEXT_CHUNKS]

    if not context:
        logging.info("No context selected from rerank.")
        yield "The provided knowledge base does not contain this information."
        return

    # --- NEW: augment local context with KG facts if available ---
    try:
        if kg_context_doc is not None:
            logging.info("[KG] Augmenting local context with knowledge-graph facts.")
            context = [kg_context_doc] + context
    except Exception as e:
        logging.debug(f"[KG] Failed to augment context: {e}")
    # --- END NEW ---

    # Attribute/entity presence sanity checks
    try:
        if attribute and not context_contains_attribute(attribute, query, context):
            logging.warning(f"Attribute '{attribute}' not clearly found in final local context.")
            with open(config.INDEXING_QUEUE_FILE, "a") as f:
                f.write(f"{entity or ''} {attribute}\n")
        elif entity and not any(entity.lower() in (c.page_content or "").lower() for c in context):
            logging.warning(f"Entity '{entity}' not found clearly in final local context.")
    except Exception as e:
        logging.debug(f"Post-rerank verification failed: {e}")

    # Smart Local Answer
    if intent_type == "attribute_lookup" and entity and attribute:
        logging.info("Using Extractor Pass for local attribute...")
        try:
            extraction_result = _llm_extractor_pass(query, entity, attribute, context)
        except Exception as e:
            logging.warning(f"Local extractor pass raised: {e}")
            extraction_result = None

        if extraction_result and extraction_result.get("found"):
            logging.info("Local Extractor Pass: SUCCESS")
            try:
                for chunk in synthesize_smart_fact_answer(query, attribute, extraction_result, is_local=True):
                    full_response += chunk
                    yield chunk
                if full_response.strip():
                    cache_set_answer(query, full_response)
                return
            except Exception as e:
                logging.warning(f"Smart synthesis raised: {e}")
                yield "An error occurred while producing the smart fact answer."
                return
        else:
            logging.warning("Local extractor failed. Attempting regex fallback before summary.")
            fallback_value = None
            try:
                for c in context:
                    txt = c.page_content or ""
                    match = config.NUMBER_REGEX.search(txt)
                    if not match:
                        continue
                    num = match.group(0)
                    if any(k in attribute.lower() for k in ["age", "old", "born", "birthday", "dob"]):
                        if num.isdigit() and 0 < int(num) < 130:
                            fallback_value = num
                            break
                    elif any(k in attribute.lower() for k in ["year", "founded", "established"]):
                        if len(num) == 4 and num.isdigit() and 1800 <= int(num) <= 2100:
                            fallback_value = num
                            break
                if fallback_value:
                    response = (
                        f"{entity} is approximately {fallback_value} years old (based on local context)."
                        if "age" in attribute.lower()
                        else f"{entity}'s {attribute} is likely {fallback_value} (based on local context)."
                    )
                    cache_set_answer(query, response)
                    yield response
                    return
            except Exception as e:
                logging.debug(f"Regex fallback scan failed: {e}")
            logging.info("No numeric fallback found. Proceeding to general summary.")

    # Creative / Factual synthesizer (local)
    try:
        if intent_type in ["open_question", "comparison", "definition", "recommendation", "fact_lookup"]:
            for chunk in synthesize_creative_answer_with_llm(query, context, is_local=True):
                full_response += chunk
                yield chunk
        else:
            for chunk in synthesize_answer_with_llm(query, context, is_local=True):
                full_response += chunk
                yield chunk

        if full_response.strip():
            cache_set_answer(query, full_response)
            logging.info(f"Cached final answer for query: {query}")
    except Exception as e:
        logging.warning(f"Synthesis failed: {e}")
        yield "An error occurred while generating the answer."

