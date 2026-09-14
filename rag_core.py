# rag_core.py
"""
Online query pipeline.

Flow for a single question:

  cache -> embed -> local Chroma retrieval -> intent -> knowledge graph
        -> route (local KB | live web) -> rerank -> synthesize (streamed)

Design notes that matter when editing:

* Chroma returns squared-L2 DISTANCES. Everything is converted to cosine
  similarity via utils.distance_to_similarity() before being compared against a
  config threshold. Never compare a raw Chroma score to config.*_THRESHOLD.
* The live-web path READS THE PAGES. Google snippets are ~160 characters and
  are only used as a fallback for URLs that fail to fetch. Synthesizing from
  snippets alone was the main cause of vague and incorrect answers.
* Exactly one answer is produced per question. The old code emitted a fast
  snippet answer and then appended a second, independently-synthesized deep
  answer, which read as two contradictory replies stapled together.
* Status messages ("searching...", "reading pages...") are yielded to the UI but
  are NOT part of the cached answer. Only real answer text is cached, and only
  on success — never error text.
"""

import logging
import re
import json
import time
from typing import List, Dict, Tuple, Optional, Generator
from urllib.parse import urlparse
from datetime import datetime

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

from factory import (
    chroma, reranker, llm_client, get_text_splitter,
    USE_CROSS_ENCODER, LLM_MODEL_NAME
)

from utils import (
    embed_query_text, embed_texts, cosine_sim, _lexical_score,
    detect_intent_full, google_search_sync, web_search, detect_country,
    region_for, region_description, is_time_sensitive, is_cross_vendor_superlative,
    safety_topic, is_multi_part, looks_like_computation, looks_like_smalltalk,
    needs_source_breadth,
    fetch_pages_parallel, distance_to_similarity,
    extract_urls, asks_about_whole_site, discover_site_urls, subject_of_task,
    looks_like_code, strip_code, code_technologies,
    clarifying_question,
    name_specificity, variant_names,
)
import config
import prompts
from scoring import normalize_scores as _normalize
from cache import (cache_get_answer, cache_set_answer, cache_get_url, cache_set_url,
                   record_domain_result, domain_reliability)
from llm import QuotaExceeded, quota_message, create as _create, chat as _chat
from grounding import check_grounding, grounding_note
from retrieval import (BM25, reciprocal_rank_fusion, lexical_query_terms,
                       resolve_followup, strip_header, contextualize,
                       contains_term, casing_variants, substance_score,
                       spread_across_sources, tokenize,
                       freshness_score,
                       name_tokens)
from knowledge_graph import build_kg_context_for_query
import feedback

# Intents that want a broad, well-structured, multi-source answer.
OPEN_INTENTS = {"open_question", "comparison", "definition", "recommendation",
                "how_to", "task_request"}
# Intents whose answer goes stale quickly, so prefer the live web over local KB.
REALTIME_INTENTS = {"news_query", "recommendation"}


# -------------------------
# LLM streaming helper
# -------------------------
def _iter_llm_stream(stream) -> Generator[str, None, None]:
    """Yield text deltas from an OpenAI-compatible streaming completion."""
    for chunk in stream:
        try:
            if not getattr(chunk, "choices", None):
                continue
            choice = chunk.choices[0]
            delta = getattr(choice, "delta", None)
            content = getattr(delta, "content", None) if delta else getattr(choice, "text", None)
            if content:
                yield content
        except Exception:
            logging.debug("Non-fatal stream chunk parse error.")
            continue


def _stream_answer(messages: List[Dict], temperature: float,
                   max_tokens: int) -> Generator[str, None, None]:
    """
    Stream an answer, and guarantee we do not silently emit nothing.

    A reasoning model can burn its whole token budget on reasoning and emit zero
    content deltas. Rather than reporting "I could not generate an answer", fall
    back to one non-streaming call with a larger budget — that reliably returns
    the completed message even when the streamed deltas were empty.
    """
    produced = False
    try:
        for piece in _iter_llm_stream(_create(messages, temperature, max_tokens, stream=True)):
            produced = True
            yield piece
    except QuotaExceeded as q:
        # Do not retry: the allowance is already spent, and the daily cap does
        # not recover for hours. Tell the user plainly instead of failing quietly.
        logging.error(f"LLM quota exhausted ({q.scope}).")
        yield quota_message(q)
        return
    except Exception as e:
        logging.warning(f"Streaming call failed: {e}")

    if produced:
        return

    logging.warning("Stream produced no content; retrying non-streaming with a larger budget.")
    try:
        completion = _chat(messages, temperature, int(max_tokens * 1.5))
        choice = completion.choices[0]
        text = (choice.message.content or "").strip()
        if text:
            logging.info(f"Non-streaming retry recovered {len(text)} chars "
                         f"(finish_reason={choice.finish_reason}).")
            yield text
        else:
            logging.error(f"Retry also returned no content (finish_reason={choice.finish_reason}).")
    except QuotaExceeded as q:
        logging.error(f"LLM quota exhausted on retry ({q.scope}).")
        yield quota_message(q)
    except Exception as e:
        logging.error(f"Non-streaming retry failed: {e}")


# -------------------------
# Context assembly
# -------------------------
def _dedupe_docs(docs: List[Document]) -> List[Document]:
    """Drop near-identical chunks (same source + same opening text)."""
    seen = set()
    out = []
    for d in docs:
        text = (d.page_content or "").strip()
        if not text:
            continue
        key = (d.metadata.get("source") if d.metadata else None, text[:200].lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def _context_char_budget(max_tokens: int, overhead_tokens: int = 400) -> int:
    """
    Largest context (in characters) that keeps this request under the provider's
    per-minute token limit.

    Groq rejects a request with HTTP 413 when prompt_tokens + max_tokens exceeds
    the TPM allowance, so the completion budget has to be subtracted from the
    prompt budget rather than considered separately. Returns at least 2000 chars
    so a small completion budget cannot starve the context entirely.
    """
    allowance = config.LLM_TPM_LIMIT * config.LLM_TPM_HEADROOM
    prompt_tokens = allowance - max_tokens - overhead_tokens
    chars = int(max(prompt_tokens, 0) * config.CHARS_PER_TOKEN)
    return max(2000, min(config.MAX_CONTEXT_CHARS, chars))


# Everything in the request that is neither the system prompt nor the context:
# the user-prompt wrapper, the question itself, and the chat formatting the
# provider adds. Small and bounded, but it must not be zero — the whole point
# of measuring the system prompt is to stop guessing.
_PROMPT_FIXED_OVERHEAD_TOKENS = 200


def _prompt_overhead(system_prompt: str) -> int:
    """Tokens this request spends before a single character of context."""
    return int(len(system_prompt or "") / config.CHARS_PER_TOKEN) + _PROMPT_FIXED_OVERHEAD_TOKENS


def _chunk_pages(pages: List[Tuple[str, str]]) -> List[Document]:
    """
    Split fetched pages into chunks, each carrying its document identity.

    Shared by the web and site paths so both get contextual headers. Without
    one, a chunk from the middle of the NOVA-C Ester page and a chunk from the
    middle of the NOVA C page are near-identical text — the cross-encoder is
    then asked to rank two passages that differ only in words it cannot see,
    and picks essentially at random. The header is what it ranks on.

    Stripped again in `_build_context_block` before the model reads it.
    """
    # Token-aware: a character budget silently truncates at the embedding
    # model's sequence limit, and 15% of the stored corpus was over it.
    splitter = get_text_splitter()
    chunks: List[Document] = []
    for url, text in pages:
        doc = Document(page_content=text,
                       metadata={"source": url, "domain": urlparse(url).netloc})
        for c in splitter.split_documents([doc]):
            c.page_content = contextualize(c.page_content, url=url)
            chunks.append(c)
    return chunks


def _build_context_block(docs: List[Document], budget: Optional[int] = None) -> Tuple[str, List[str]]:
    """
    Render chunks into a source-attributed context block within the character
    budget, and return (block, ordered_unique_sources).

    The contextual header written at index time is stripped here — the single
    point where a chunk becomes model-visible text, so local, web and site
    paths are all covered by one rule. The header has done its work by this
    point (it steered the embedding at index time and the cross-encoder at
    query time); leaving it in would put two differently-formatted bracket
    lines on one chunk, which is an invitation for the model to copy one into
    the answer as though it were a citation.
    """
    limit = budget if budget is not None else config.MAX_CONTEXT_CHARS
    lines = []
    sources: List[str] = []
    used = 0
    for d in docs:
        src = (d.metadata or {}).get("source") or "unknown"
        text = strip_header((d.page_content or "")).strip()
        if not text:
            continue
        text = re.sub(r"\n{3,}", "\n\n", text)[:config.PER_CHUNK_CHARS]
        entry = f"[Source: {src}]\n{text}"
        if used + len(entry) > limit:
            # Partially include this chunk if there is meaningful room left,
            # rather than discarding it and wasting the remaining budget.
            room = limit - used
            if room < 400:
                break
            entry = entry[:room]
        lines.append(entry)
        used += len(entry)
        if isinstance(src, str) and src.startswith("http") and src not in sources:
            sources.append(src)
        if used >= limit:
            break
    return "\n\n---\n\n".join(lines), sources


def _unique_sources(docs: List[Document]) -> List[str]:
    """Ordered, de-duplicated http(s) sources from a set of chunks."""
    out: List[str] = []
    for d in docs:
        src = (d.metadata or {}).get("source")
        if isinstance(src, str) and src.startswith("http") and src not in out:
            out.append(src)
    return out


def _sources_block(sources: List[str]) -> str:
    if not sources:
        return ""
    return "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in sources)


# -------------------------
# Reranking
# -------------------------
def mmr_select(query: str, q_emb: np.ndarray, candidates: List[Document],
               k: int = None, lambda_mult: float = 0.5,
               cand_embs: Optional[np.ndarray] = None) -> List[Document]:
    """
    Maximal Marginal Relevance selection.

    `cand_embs` lets the caller pass embeddings it already computed. The old
    version always re-embedded every candidate here and again in
    combined_rerank, embedding the same 30 chunks two or three times per query.
    """
    k = k or config.MAX_CONTEXT_CHUNKS
    if not candidates:
        return []
    if cand_embs is None or getattr(cand_embs, "size", 0) == 0:
        cand_embs = embed_texts([d.page_content for d in candidates])
    if cand_embs.size == 0:
        return []

    sims = cosine_sim(q_emb, cand_embs)[0]
    first = int(np.argmax(sims))
    selected = [first]
    remaining = set(range(len(candidates))) - {first}

    while len(selected) < min(k, len(candidates)) and remaining:
        sel_stack = cand_embs[selected]
        best_score, best_idx = -np.inf, None
        for i in remaining:
            diversity = float(np.max(cosine_sim(cand_embs[i].reshape(1, -1), sel_stack)))
            score = (1 - lambda_mult) * sims[i] - lambda_mult * diversity
            if score > best_score:
                best_score, best_idx = score, i
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.discard(best_idx)

    return [candidates[i] for i in selected]


def mmr_diverse(docs: List[Document], k: int, lambda_mult: float = 0.45) -> List[Document]:
    """
    Pick `k` chunks that are both high-ranked and unlike each other.

    `docs` must already be ordered best-first; their position supplies the
    relevance term, so no query embedding is needed. Diversity is measured with
    TF-IDF cosine rather than the embedding model: this only needs to answer
    "is this passage saying something new", which term overlap captures well.

    The embedding-based mmr_select() re-embeds every candidate, which measured
    68.9s for a 24-chunk pool with BGE-large on CPU — most of the query time.
    This version is effectively free.
    """
    if not docs:
        return []
    if len(docs) <= k:
        return docs

    texts = [d.page_content or "" for d in docs]
    try:
        # TfidfVectorizer L2-normalizes rows, so X @ X.T is cosine similarity.
        X = TfidfVectorizer(stop_words="english", max_features=4096).fit_transform(texts)
        sims = (X @ X.T).toarray()
    except Exception as e:
        logging.debug(f"MMR TF-IDF failed ({e}); keeping rank order.")
        return docs[:k]

    relevance = np.linspace(1.0, 0.0, num=len(docs), dtype=float)
    selected = [0]
    remaining = set(range(1, len(docs)))

    while len(selected) < k and remaining:
        best_score, best_idx = -np.inf, None
        for i in remaining:
            diversity = max(sims[i][j] for j in selected)
            score = (1.0 - lambda_mult) * relevance[i] - lambda_mult * diversity
            if score > best_score:
                best_score, best_idx = score, i
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.discard(best_idx)

    return [docs[i] for i in selected]


def combined_rerank(query: str, q_emb: np.ndarray, docs: List[Document],
                    alpha: float = 0.7, use_cross_encoder: bool = True,
                    doc_embs: Optional[np.ndarray] = None) -> List[Document]:
    """Blend semantic relevance (cross-encoder or embeddings) with TF-IDF overlap."""
    if not docs:
        return []
    texts = [d.page_content or "" for d in docs]
    lex_scores = _lexical_score(query, texts)
    sem_scores = None

    if use_cross_encoder and reranker:
        try:
            sem_scores = np.array(reranker.predict([(query, t) for t in texts]), dtype=float)
        except Exception as e:
            logging.warning(f"Cross-encoder predict failed: {e}")

    if sem_scores is None:
        try:
            if doc_embs is None or getattr(doc_embs, "size", 0) == 0:
                doc_embs = embed_texts(texts)
            sem_scores = cosine_sim(q_emb, doc_embs)[0] if doc_embs.size > 0 else np.zeros(len(texts))
        except Exception as e:
            logging.warning(f"Semantic embedding scoring failed: {e}")
            sem_scores = np.zeros(len(texts))

    final = alpha * _normalize(sem_scores) + (1.0 - alpha) * _normalize(lex_scores)

    # Break ties towards the CONCRETE passage. Relevance and substance are
    # different properties and only the first is scored above: a cross-encoder
    # rates "Freelancing can be a great way to earn money while you travel" as
    # highly relevant to a question about earning money while travelling, and
    # it says nothing. Eight chunks like that produce a listicle, because a
    # listicle is all the evidence supports. Weighted small on purpose — this
    # orders passages that are already on topic, it never promotes an
    # off-topic one (invariant 25 still owns the relevance decision).
    if config.SUBSTANCE_WEIGHT > 0:
        subs = np.array([substance_score(t) for t in texts], dtype=float)
        final = final + config.SUBSTANCE_WEIGHT * subs

    # Prefer FRESH chunks, but only when the question is time-bound.
    #
    # Every chunk has carried an `indexed_at` timestamp since the beginning and
    # nothing ever read it: for "top gaining stocks today", a passage captured
    # three weeks ago and one captured this morning scored identically. The
    # corpus held exactly what was needed to prefer the fresher one.
    #
    # Conditional on purpose. For "what is the dosage of X" the older chunk is
    # just as true, and preferring recency there is pure noise — `is_time_sensitive`
    # already draws precisely this line (invariant 20).
    if config.FRESHNESS_WEIGHT > 0 and is_time_sensitive(query):
        ages = np.array([
            freshness_score((d.metadata or {}).get("indexed_at"),
                            half_life_days=config.FRESHNESS_HALF_LIFE_DAYS)
            for d in docs], dtype=float)
        final = final + config.FRESHNESS_WEIGHT * ages
        logging.debug(f"[RERANK] Freshness applied (time-sensitive query); "
                      f"newest={ages.max():.2f} oldest={ages.min():.2f}")

    return [docs[i] for i in np.argsort(final)[::-1]]


def _rerank_search_results(query: str, entity: Optional[str],
                           raw_results: List[Dict], top_k: int = 6) -> List[Dict]:
    """
    Rank Google results by title+snippet relevance before we spend time fetching.

    Scores are min-max normalized, so an absolute cut-off is meaningless here:
    after normalization the worst result is always 0.0 and the best is always
    1.0 regardless of whether every result is excellent or every result is
    garbage. The old `min_score` filter therefore discarded good results and
    kept bad ones at random. We rank and take top_k instead, and let the
    downstream chunk-level rerank do the real quality filtering.
    """
    if not raw_results:
        return []

    texts = [f"{r.get('title') or ''} {r.get('snippet') or ''}".strip() for r in raw_results]

    # Deliberately NOT using the embedding model here. Running BGE-large over ten
    # short title+snippet strings on CPU measured 14s — roughly a third of total
    # query latency — to reorder a list Google has already ranked well. TF-IDF
    # overlap plus an entity signal is effectively free and, combined with
    # Google's own ordering as a prior, ranks these just as usefully. The
    # expensive semantic model is still used downstream in combined_rerank, where
    # it operates on full page chunks and actually changes the answer.
    try:
        lex = _lexical_score(query, texts)
    except Exception as e:
        logging.warning(f"[WEB] Lexical scoring failed: {e}")
        lex = np.zeros(len(raw_results))

    # Google's original ordering, as a descending prior in [0, 1].
    rank_prior = np.linspace(1.0, 0.0, num=len(raw_results), dtype=float)

    ent = np.zeros(len(raw_results), dtype=float)
    if entity:
        e_low = entity.lower()
        tokens = [t for t in e_low.split() if t]
        last = tokens[-1] if tokens else None
        for i, r in enumerate(raw_results):
            title = (r.get("title") or "").lower()
            snip = (r.get("snippet") or "").lower()
            s = 0.0
            if e_low in title:
                s += 1.5
            if e_low in snip:
                s += 1.0
            if last and last in title:
                s += 0.5
            if last and last in snip:
                s += 0.25
            ent[i] = s

    # Penalise domains that cannot supply the structured facts these questions
    # need. Observed live: an Instagram post and a Play Store listing consumed
    # two of five fetch slots on a "best mutual funds" query, while the finance
    # sites that had the data were never reached. A penalty rather than a block,
    # so they still win when nothing better is available.
    penalty = np.zeros(len(raw_results), dtype=float)
    for i, r in enumerate(raw_results):
        host = _domain_of(r.get("url") or "")
        if any(host == d or host.endswith("." + d) for d in config.LOW_VALUE_DOMAINS):
            penalty[i] = 0.60
        elif any(host == d or host.endswith("." + d) for d in config.WEAK_DOMAINS):
            penalty[i] = 0.25

    # Learned reliability: domains that have repeatedly failed to yield content
    # are worth less than their relevance suggests, however well they match.
    # Unknown domains get no adjustment — a new source must not be punished for
    # being new.
    for i, r in enumerate(raw_results):
        host = _domain_of(r.get("url") or "")
        rate = domain_reliability(host)
        if rate is not None and rate < 0.5:
            penalty[i] = max(penalty[i], 0.35 * (1.0 - rate))

    # Curated authority: prefer primary/regulatory and established reference
    # sources when they are available, since "trusted source" is not something
    # relevance scoring can infer.
    trust = np.zeros(len(raw_results), dtype=float)
    # A domain the operator owns is the definitive source on its own products.
    # Searching the web for your own catalogue returns resellers and
    # marketplace listings, which routinely outrank the manufacturer on SEO —
    # observed live, with marketplace listings cited as sources for a company's
    # own product. Configured via OWN_DOMAINS; empty unless a deployment sets it.
    own = np.zeros(len(raw_results), dtype=float)
    for i, r in enumerate(raw_results):
        host = _domain_of(r.get("url") or "")
        if any(host == d or host.endswith("." + d) for d in config.TRUSTED_DOMAINS):
            trust[i] = 1.0
        elif host.endswith(".gov") or ".gov." in host or host.endswith(".edu"):
            trust[i] = 1.0
        if any(host == d or host.endswith("." + d) for d in config.OWN_DOMAINS):
            own[i] = 1.0

    # Exact product-name preference. A brand's variants all CONTAIN the queried
    # name — a catalogue may carry "X", "X Ester", "X 1000" and "X Chewable" —
    # so lexical and entity scoring cannot separate them, and search engines
    # rank by popularity, not exactness. Observed: a campaign planned for the
    # wrong variant. Extra qualifier words mean a sibling, not a better match.
    specificity = np.zeros(len(raw_results), dtype=float)
    if entity:
        for i, r in enumerate(raw_results):
            specificity[i] = name_specificity(entity, r.get("url") or "",
                                              r.get("title") or "")
        if float(np.max(specificity)) > 0:
            logging.info(f"[WEB] Exact-name preference active for {entity!r}")

    final = (0.32 * rank_prior + 0.22 * _normalize(lex) + 0.18 * _normalize(ent)
             + config.NAME_EXACT_BOOST * specificity
             + config.TRUSTED_BOOST * trust
             + config.OWN_DOMAIN_BOOST * own - penalty)
    # An owned domain is never demoted by the reliability learner: a temporary
    # fetch failure on your own site is an infrastructure problem to fix, not a
    # reason to stop citing yourself.
    final = np.where(own > 0, final + penalty, final)
    order = np.argsort(final)[::-1][:top_k]

    dropped = [_domain_of(raw_results[int(i)].get("url") or "")
               for i in np.argsort(final)[::-1][top_k:] if penalty[int(i)] > 0]
    if dropped:
        logging.info(f"[WEB] Deprioritised low-value domains: {', '.join(sorted(set(dropped)))}")

    ranked = []
    for i in order:
        r = raw_results[int(i)].copy()
        r["_score"] = float(final[int(i)])
        ranked.append(r)

    if ranked:
        logging.info(f"[WEB] Ranked {len(raw_results)} results, kept top {len(ranked)}: {ranked[0].get('url')}")
    return ranked


# -------------------------
# Synthesis
# -------------------------
# A bracketed run that is a citation placeholder rather than a real URL:
# [source], [1], 【source】, [citation needed], ...
_BRACKET_OPEN = "[【"
_BRACKET_CLOSE = {"[": "]", "【": "】"}
_MAX_BRACKET_SPAN = 200
_URL_RE = re.compile(r"https?://[^\s\]\)】]+|www\.[^\s\]\)】]+")
# Scheme-ful OR bare. Imported from scoring rather than written a third time —
# that pattern is already hardened against filenames and against a TLD matching
# inside an ordinary word ("total.income" -> total.in), which a naive bare-domain
# regex gets wrong (invariant 72).
from scoring import _URL_IN_TEXT_RE as _BARE_URL_RE


def _url_key(url: str) -> str:
    """
    Normalize a URL for comparison: drop scheme, 'www.', trailing slash, case.
    Lets 'https://Example.com/p/' match 'http://www.example.com/p'.
    """
    u = (url or "").strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


# Models emit typographic whitespace and hyphens that look identical to the
# normal characters but are not: U+202F narrow no-break space, U+00A0 no-break
# space, U+2011 non-breaking hyphen. Observed live as "Vivek Dhawan" and
# "3‑ounce". They break substring matching, copy-paste and search, and
# render inconsistently across terminals and fonts, for no benefit.
_UNICODE_FIXES = {
    " ": " ",   # no-break space
    " ": " ",   # narrow no-break space
    " ": " ",   # thin space
    " ": " ",   # figure space
    "‑": "-",   # non-breaking hyphen
    "​": "",    # zero-width space
    "﻿": "",    # zero-width no-break space
}
_UNICODE_RE = re.compile("|".join(map(re.escape, _UNICODE_FIXES)))


def normalize_text(text: str) -> str:
    """Replace look-alike typographic characters with their plain equivalents."""
    if not text:
        return text
    return _UNICODE_RE.sub(lambda m: _UNICODE_FIXES[m.group(0)], text)


# Some models emit their chain of thought as ordinary answer content. Observed:
# qwen3.6-27b writes a literal <think> block, and nemotron-3.5-lightning opens
# with "Here's a thinking process:" followed by numbered deliberation. Both are
# excluded from the chain, but free-tier model quality shifts week to week, so
# this is enforced at runtime rather than trusted to the model list.
_REASONING_OPENERS = (
    "<think>", "<thinking>", "<reasoning>",
    "here's a thinking process", "here is a thinking process",
    "here's my thinking process", "here is my thinking process",
    "let me think through", "thinking process:", "reasoning process:",
    "**thinking:**", "**reasoning:**",
)
_REASONING_CLOSERS = ("</think>", "</thinking>", "</reasoning>")
# How much of the answer to hold back while deciding whether it opens with
# leaked reasoning. Small enough not to be felt, large enough to see the marker.
_LEAK_PROBE_CHARS = 400


def strip_reasoning_preamble(text: str) -> str:
    """
    Remove a leaked chain-of-thought preamble from the START of an answer.

    Deliberately conservative: only fires when the text opens with a known
    marker, so ordinary prose that happens to discuss reasoning is untouched.
    """
    if not text:
        return text
    head = text[:_LEAK_PROBE_CHARS].lstrip().lower()
    if not any(head.startswith(m) for m in _REASONING_OPENERS):
        return text

    # Tagged block: drop everything through the closing tag.
    low = text.lower()
    for closer in _REASONING_CLOSERS:
        idx = low.find(closer)
        if idx != -1:
            return text[idx + len(closer):].lstrip()

    # Untagged: the deliberation runs until a blank line followed by real prose.
    parts = re.split(r"\n\s*\n", text, maxsplit=1)
    if len(parts) == 2 and parts[1].strip():
        logging.warning("Stripped a leaked reasoning preamble from the answer.")
        return parts[1].lstrip()
    return text


def _drop_leaked_reasoning(gen: Generator[str, None, None]) -> Generator[str, None, None]:
    """
    Streaming wrapper that buffers just enough of the head to detect leakage.

    Streaming cannot un-send text, so the first _LEAK_PROBE_CHARS characters are
    held back, inspected, and released either cleaned or intact. The rest passes
    through untouched.
    """
    buf, released = "", False
    for piece in gen:
        if released:
            yield piece
            continue
        buf += piece
        if len(buf) >= _LEAK_PROBE_CHARS:
            cleaned = strip_reasoning_preamble(buf)
            released = True
            if cleaned:
                yield cleaned
    if not released and buf:
        cleaned = strip_reasoning_preamble(buf)
        if cleaned:
            yield cleaned


def _domain_of(url: str) -> str:
    """Display domain for a citation link: lowercase, no 'www.', no port."""
    try:
        host = urlparse(url if "://" in url else f"https://{url}").netloc.lower()
        host = host.split("@")[-1].split(":")[0]
        if host.startswith("www."):
            host = host[4:]
        return host or url
    except Exception:
        return url


def _sanitize_citations(gen: Generator[str, None, None],
                        allowed_urls: Optional[List[str]] = None) -> Generator[str, None, None]:
    """
    Clean and reformat citations in a streamed answer.

    Four failure modes, all observed from live output:

    1. Placeholders — `[source]`, `[1]`, `【source】` instead of a URL. Noise,
       and unverifiable.
    2. Fabricated URLs — a plausible-looking address that was never retrieved.
       Worse than no citation, because it reads as authoritative. When
       `allowed_urls` is given, a citation survives only if it names a URL we
       actually read.
    3. Repetition — a twelve-item list where every single bullet carried the
       same healthline.com URL. The prompt asks the model not to do this and the
       model does it anyway, so it is enforced here instead: a URL is cited once,
       and again only after a different source has intervened.
    4. Raw URLs inline — a full URL mid-sentence is visually heavy. Surviving
       citations are rewritten to a compact markdown link showing the domain,
       e.g. ([healthline.com](https://...)), which stays clickable and
       verifiable but reads cleanly.

    Streaming-safe: a bracket can straddle chunk boundaries, so text after an
    unmatched opening bracket is held back until the bracket closes or the span
    exceeds _MAX_BRACKET_SPAN (at which point it is emitted verbatim, on the
    assumption it was never a citation).
    """
    allowed = {_url_key(u) for u in (allowed_urls or [])}
    cited: set = set()      # every URL cited so far in this answer
    last_cited = None       # the most recent one, to allow re-citing after a switch

    def _resolve(inner: str) -> Optional[str]:
        """The URL this citation refers to, or None if it should be dropped."""
        found = _URL_RE.findall(inner)
        if not found:
            return None                     # placeholder such as [source] or [1]
        for u in found:
            key = _url_key(u)
            if not allowed:
                return u                    # nothing to check against
            if any(key == a or key.startswith(a) or a.startswith(key) for a in allowed):
                return u
        logging.debug(f"Dropped fabricated citation (not in retrieved sources): {inner!r}")
        return None

    def _render(inner: str) -> str:
        """'' to drop the citation, otherwise the replacement text."""
        nonlocal last_cited
        url = _resolve(inner)
        if url is None:
            return ""
        key = _url_key(url)
        if key in cited and key == last_cited:
            return ""                       # consecutive repeat of the same source
        cited.add(key)
        last_cited = key
        href = url if "://" in url else f"https://{url}"
        return f" ([{_domain_of(url)}]({href}))"

    def _strip_bare_urls(text: str) -> str:
        """
        Drop a URL written in prose that was never retrieved.

        Everything above only inspects URLs inside brackets, so a bare address
        mid-sentence was never checked at all. Caught by the eval: a campaign
        plan cited `https://shorturl.at/U5LZI` — a link shortener the pipeline
        has never fetched, invented wholesale and printed as though it were a
        source. A confident citation to a page that was never read is the
        failure mode that costs the most trust (invariant 68), and a shortener
        is the worst version of it: the reader cannot even see where it goes.
        """
        if not allowed:
            return text

        def _keep(m: "re.Match") -> str:
            url = m.group(0).rstrip(".,;:)")
            if not url:
                return m.group(0)
            key = _url_key(url)
            if any(key == a or key.startswith(a) or a.startswith(key) for a in allowed):
                return m.group(0)
            logging.debug(f"Dropped bare fabricated URL: {url!r}")
            # Leave the sentence readable rather than a dangling fragment.
            return m.group(0)[len(url):]

        # BARE domains too, not just scheme-ful ones. `_URL_RE` requires
        # `https://` or `www.`, so an invented address written the way people
        # actually write them walked straight through: a campaign plan told the
        # reader to build a landing page on `megawecare.in/natb` — a domain that
        # does not exist, for a company whose site is `.com`. The reader would
        # have typed it into a browser and found nothing. `_BARE_URL_RE` is
        # scoring's hardened pattern, which already refuses filenames and TLDs
        # matched inside ordinary words (invariant 72).
        return _BARE_URL_RE.sub(_keep, text)

    buf = ""          # text held back inside an open bracket, including the bracket
    closing = None    # the closing char we are waiting for
    tail = ""         # a possible partial URL straddling this chunk boundary

    for piece in gen:
        if not piece:
            continue
        piece = normalize_text(piece)
        out = []      # accumulate so we emit one string per input chunk, not per char
        for ch in piece:
            if closing is None:
                if ch in _BRACKET_OPEN:
                    closing = _BRACKET_CLOSE[ch]
                    buf = ch
                else:
                    out.append(ch)
            else:
                buf += ch
                if ch == closing:
                    out.append(_render(buf[1:-1]))
                    buf, closing = "", None
                elif len(buf) > _MAX_BRACKET_SPAN:
                    out.append(buf)
                    buf, closing = "", None
        if out:
            # A URL can straddle chunk boundaries, so hold back the text after
            # the last whitespace until we know the token is complete.
            chunk = tail + "".join(out)
            cut = max(chunk.rfind(" "), chunk.rfind("\n"))
            if cut == -1 or len(chunk) - cut > _MAX_BRACKET_SPAN:
                emit, tail = chunk, ""
            else:
                emit, tail = chunk[:cut + 1], chunk[cut + 1:]
            if emit:
                yield _strip_bare_urls(emit)

    if tail:
        yield _strip_bare_urls(tail)
    if buf:
        yield _strip_bare_urls(buf)


# How much of the opening to hold back while deciding whether an answer is
# really a refusal. Long enough that a genuine answer clears it easily, short
# enough that the delay before the first visible token stays imperceptible.
_REFUSAL_PEEK_CHARS = 320

_REFUSAL_RE = re.compile(
    r"(?:do(?:es)?\s+not\s+contain|don'?t\s+contain|doesn'?t\s+contain"
    r"|no\s+(?:evidence|information|specific|details?|data)\b"
    r"|not\s+(?:listed|mentioned|found|detailed|available|provided)\s+in"
    r"|could\s+not\s+find|unable\s+to\s+find|nothing\s+in\s+the\s+(?:sources|context))",
    re.IGNORECASE,
)

# The answer telling the reader that the retrieved pages do NOT support the
# question. Distinct from _REFUSAL_RE: this can open a perfectly good answer
# that then corrects the premise and answers the real question (invariant 27),
# so it must not trigger a re-generation — but the pages it just disclaimed
# must not be presented as that answer's provenance either.
_DISCLAIMS_SOURCES_RE = re.compile(
    r"(?:not\s+(?:established|supported|substantiated|confirmed|addressed|discussed)"
    r"|no\s+(?:evidence|support|basis|information))"
    r"[^.\n]{0,60}?(?:in|by|from)\s+the\s+(?:provided\s+|retrieved\s+|given\s+)?"
    r"(?:sources?|context|pages?|documents?|data)",
    re.IGNORECASE,
)


def _disclaims_its_sources(text: str) -> bool:
    """
    Does the answer's OPENING say the retrieved pages do not support the question?

    Observed: asked why "girls" like momos, query-driven indexing had filled the
    corpus with pages sharing those words — a grief blog, a psychiatry residency
    page, a short story called "Frozen Momos". The answer correctly opened "the
    assumption ... is not established in the provided sources" and then answered
    the real question well — while eight irrelevant URLs were attached to it as
    provenance. Invariant 26 is explicit that those must be cleared: presenting
    pages the answer has just disowned is worse than showing none, because it
    invites the reader to trust them.

    Only the opening counts. A long answer that notes a gap in passing is still
    grounded in what it did use.
    """
    opening = (text or "").strip()[:_REFUSAL_PEEK_CHARS]
    return bool(_DISCLAIMS_SOURCES_RE.search(opening))


def _looks_like_refusal(text: str) -> bool:
    """
    Is this the model reporting that the sources fail, rather than answering?

    Only consulted on a SHORT answer. A long answer that happens to mention a
    gap somewhere is still an answer; a two-line "the sources do not contain
    this" is not, and shipping it wastes the reader's question entirely.
    """
    body = (text or "").strip()
    if not body or len(body) > _REFUSAL_PEEK_CHARS:
        return False
    return bool(_REFUSAL_RE.search(body))


def _kg_sources(kg_doc: Optional[Document], answer: str = "") -> List[str]:
    """
    The pages the graph's facts came from, so a KG answer can be checked.

    The graph records a source per triple; without surfacing them the answer is
    unverifiable and any URL it mentions looks fabricated. `answer` is scanned
    too because the KG renders its provenance INTO the sentence ("primarily
    sourced from: https://..."), and that URL is the real source — dropping it
    left the eval seeing a citation with zero sources recorded.
    """
    urls: List[str] = _URL_RE.findall(answer or "")
    if kg_doc is None:
        return _dedupe_urls(urls)
    meta = getattr(kg_doc, "metadata", None) or {}
    for key in ("source", "sources"):
        val = meta.get(key)
        if isinstance(val, str) and val.startswith("http"):
            urls.append(val)
        elif isinstance(val, (list, tuple)):
            urls += [u for u in val if isinstance(u, str) and u.startswith("http")]
    urls += _URL_RE.findall(getattr(kg_doc, "page_content", "") or "")
    return _dedupe_urls(urls)


def _dedupe_urls(urls: List[str]) -> List[str]:
    seen, out = set(), []
    for u in urls:
        k = _url_key(u)
        if k and k not in seen:
            seen.add(k)
            out.append(u)
    return out


def _context_is_relevant(query: str, docs: List[Document],
                         q_emb: Optional[np.ndarray] = None,
                         intent_type: Optional[str] = None) -> bool:
    """
    Did retrieval actually find anything on topic?

    Uses the CROSS-ENCODER, not embedding cosine. Measured on real pairs from
    this corpus, bi-encoder cosine cannot separate the two classes at all:

        cosine         relevant min= 0.548   irrelevant max= 0.614   OVERLAPS
        cosine+prefix  relevant min= 0.479   irrelevant max= 0.531   OVERLAPS
        cross-encoder  relevant min=-5.48    irrelevant max=-10.50   SEPARATES

    An irrelevant chunk scored *higher* than a relevant one under cosine, so no
    threshold on it can work. (The BGE query-instruction prefix made the
    separation worse, which is why it is not used.) The cross-encoder is trained
    for exactly this judgement and leaves a ~5 point gap.

    Fails open — when the reranker is unavailable, prefer grounded synthesis
    over silently switching to unsourced general knowledge.
    """
    if not docs:
        return False
    if not (USE_CROSS_ENCODER and reranker):
        logging.debug("No cross-encoder; skipping relevance gate (fail open).")
        return True
    try:
        texts = [(d.page_content or "")[:1000] for d in docs]
        scores = reranker.predict([(query, t) for t in texts])
        best = float(np.max(scores))
        # Advisory questions get a lower bar. The cross-encoder judges "does
        # this passage ANSWER this question"; reference documentation does not,
        # it supplies the facts an answer is BUILT from, and scores low for
        # exactly that reason. Measured: the official Next.js config docs —
        # the first search result, fetched cleanly — scored -1.87 and were
        # discarded at threshold 0.0, sending the answer to model memory.
        floor = (config.CE_RELEVANCE_MIN_ADVISORY
                 if intent_type in prompts.ADVISORY_INTENTS
                 else config.CE_RELEVANCE_MIN)
        relevant = best >= floor
        logging.info(f"Context relevance (cross-encoder best) = {best:.2f} "
                     f"[threshold {floor}] -> "
                     f"{'on topic' if relevant else 'OFF TOPIC'}")
        return relevant
    except Exception as e:
        logging.debug(f"Relevance check failed: {e}")
        return True


def _answer_from_general_knowledge(query: str, intent_type: str) -> Generator[str, None, None]:
    """Answer with no sources, clearly labelled. Never cites."""
    if not llm_client:
        yield "I could not find sources for this, and the language model is unavailable."
        return
    logging.info("Answering from general knowledge (no relevant sources found).")
    messages = [
        # Region matters MOST here: with no sources at all, nothing but the
        # prompt stops the model answering for whichever market its training
        # data leans towards. This is the path that produced a UK answer for a
        # user in India.
        {"role": "system", "content": prompts.general_knowledge_prompt(
            query, datetime.now().strftime("%B %d, %Y"), intent_type,
            region=region_description(region_for(query, config.USER_COUNTRY)),
            # Safety matters MORE here than on the sourced path, for the same
            # reason region does: there is no evidence to temper the answer,
            # so the prompt is the only thing between the reader and a
            # confident, unsourced reply to a question that carries real risk.
            safety=safety_topic(query),
            multi_part=is_multi_part(query),
            computation=looks_like_computation(query))},
        {"role": "user", "content": query},
    ]
    produced = False
    # allowed_urls=[] strips every citation: there are no sources to cite.
    for piece in _sanitize_citations(
        _drop_leaked_reasoning(
            _stream_answer(messages, temperature=0.3,
                           max_tokens=min(prompts.max_tokens_for(intent_type),
                                          config.LLM_MAX_TOKENS_DETAILED))),
        allowed_urls=[],
    ):
        produced = True
        yield piece
    if not produced:
        yield "I could not find relevant sources for this question, and could not answer it directly."


def _synthesize(query: str, context: List[Document], intent_type: str = "open_question",
                is_local: bool = False, realtime: bool = False,
                q_emb: Optional[np.ndarray] = None,
                stats: Optional[Dict] = None,
                require_relevance: bool = True) -> Generator[str, None, None]:
    """
    Stream an answer grounded in `context`, shaped by the question type.

    The answer shape comes from prompts.shape_for(intent_type): a fact question
    gets one bolded sentence, a comparison gets a table and a verdict, a how-to
    gets numbered steps. A single generic prompt produces the same shapeless
    prose for every question, which is what makes a RAG bot read as vague.
    """
    if not llm_client:
        logging.error("No LLM client available for synthesis.")
        yield "The language model is not configured, so I cannot answer right now."
        return

    # Nothing retrieved, or nothing on topic: answering from the noise that came
    # back is worse than answering from general knowledge and saying so.
    def _fall_back_to_general_knowledge():
        # The retrieved pages are not about this question, so they must not be
        # presented as its sources — listing them is what made the momos answer
        # cite a Reddit potty-training thread.
        if stats is not None:
            stats["route"] = "general"
            stats["sources"] = []
            stats["pages_read"] = 0

    if not context:
        _fall_back_to_general_knowledge()
        yield from _answer_from_general_knowledge(query, intent_type)
        return
    # require_relevance=False is for content the user explicitly pointed us at.
    # Asked how to improve engagement on a named site, the cross-encoder scores
    # its product pages as off-topic — correctly, in that they do not discuss
    # engagement tactics, but they are precisely the evidence the answer must
    # describe. Discarding them produced generic advice about a site the
    # assistant had just successfully read.
    if require_relevance and not _context_is_relevant(query, context, q_emb,
                                                     intent_type=intent_type):
        _fall_back_to_general_knowledge()
        yield from _answer_from_general_knowledge(query, intent_type)
        return

    max_tokens = min(prompts.max_tokens_for(intent_type), config.LLM_MAX_TOKENS_DETAILED)

    # Which market this answer is for. Derived here from the question plus the
    # deployment's own market rather than plumbed through every call site —
    # same approach as name_tokens above. A country NAMED in the question wins;
    # otherwise USER_COUNTRY applies, because most questions name no country
    # and without it the model defaults to a US/UK reading. The conditional
    # blocks alongside it are derived the same way; see
    # `prompts.answer_system_prompt` for why they are not always on.
    prompt_kwargs = dict(
        intent_type=intent_type,
        today=datetime.now().strftime("%B %d, %Y"),
        is_local=is_local,
        has_sources=bool(context),
        realtime=realtime,
        region=region_description(region_for(query, config.USER_COUNTRY)),
        has_context=bool(context),
        safety=safety_topic(query),
        multi_part=is_multi_part(query),
        computation=looks_like_computation(query),
    )
    # Size the context against the ACTUAL system prompt. `overhead_tokens`
    # defaulted to 400 while the assembled prompt has always been 1,200-1,800
    # and reaches ~2,700 with every conditional block on — so the budget
    # over-stated the room left for evidence by 800-2,300 tokens on EVERY
    # request, which is precisely the `prompt_tokens + max_tokens` overrun that
    # invariant 8 describes and Groq answers with HTTP 413.
    system = prompts.answer_system_prompt(**prompt_kwargs)
    budget = _context_char_budget(max_tokens, overhead_tokens=_prompt_overhead(system))
    context_block, sources = _build_context_block(context, budget=budget)
    logging.info(f"Context: {len(context_block)} chars (budget {budget}), "
                 f"{len(sources)} sources, intent={intent_type}, max_tokens={max_tokens}, "
                 f"system={_prompt_overhead(system)} tok")
    # The exact text the answer was written from. Diagnosing a wrong answer
    # without this is guesswork: good sources plus a bad answer is a prompt
    # problem, bad sources plus a bad answer is a retrieval problem, and the
    # two look identical from the outside. `ask.py --chunks` prints it.
    if stats is not None:
        stats["context_docs"] = list(context)
    if not context_block.strip():
        yield "I could not find information to answer this question."
        return

    # Rebuild only if rendering changed whether there is anything to cite. The
    # two versions differ by the citation block alone, which sits well inside
    # the margin `_prompt_overhead` already carries, so the budget above stands.
    if bool(sources) != prompt_kwargs["has_sources"]:
        prompt_kwargs["has_sources"] = bool(sources)
        system = prompts.answer_system_prompt(**prompt_kwargs)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompts.answer_user_prompt(query, context_block)},
    ]

    # Terse factual shapes benefit from near-zero temperature; structured
    # explanatory shapes read better with a little room.
    terse = intent_type in ("attribute_lookup", "fact_lookup")

    try:
        produced = False
        written: List[str] = []
        stream = _stream_answer(messages, temperature=0.05 if terse else 0.2,
                                max_tokens=max_tokens)

        # The opening is held back until we know it is not a refusal.
        #
        # The relevance gate can pass chunks that merely SHARE VOCABULARY with
        # the question — query-driven indexing had filled the corpus with pages
        # matching "girl", "psychology" and "momos" (a grief blog, an
        # anime-feminism essay, an Instagram post), local similarity scored
        # 0.784, and the model correctly reported that none of them answered
        # the question. That refusal then WAS the answer: 92 characters, eight
        # irrelevant sources attached. Invariant 26 says the honest move there
        # is general knowledge with an explicit unsourced label, and this is
        # the only place that can tell — the gate already said yes.
        #
        # Buffering just the opening keeps the swap possible without giving up
        # streaming: once the text is clearly an answer it is flushed and the
        # rest streams straight through.
        held, decided = "", False
        for piece in _sanitize_citations(_drop_leaked_reasoning(stream), allowed_urls=sources):
            if not decided:
                held += piece
                if len(held) < _REFUSAL_PEEK_CHARS:
                    continue
                decided = True
                written.append(held)
                produced = True
                yield held
                held = ""
                continue
            produced = True
            written.append(piece)
            yield piece

        if not decided and held:
            # The whole answer fit inside the peek window — short, and short is
            # what a refusal looks like.
            if _looks_like_refusal(held):
                logging.info("Sources produced only a refusal; answering from "
                             "general knowledge instead (invariant 26).")
                _fall_back_to_general_knowledge()
                yield from _answer_from_general_knowledge(query, intent_type)
                return
            produced = True
            written.append(held)
            yield held
        if not produced:
            yield ("I retrieved relevant pages but could not turn them into an answer. "
                   "Please try rephrasing the question.")
            return

        # Check what was actually written against what was actually retrieved.
        # This is the only safeguard that inspects the finished answer; the rest
        # all act beforehand, which is how invented ingredients and markets got
        # through. Free: string matching, no model call.
        # An answer that opens by disowning its sources must not carry them as
        # provenance (invariant 26). The premise correction itself is correct
        # and stays — what is wrong is the eight irrelevant URLs attached to it,
        # which invite the reader to go and trust them.
        if _disclaims_its_sources("".join(written)):
            logging.info("Answer disclaims its sources; clearing provenance.")
            # Clearing the STATS alone left the answer still printing its
            # "**Sources:**" block below, because that reads the local list.
            # Observed: an answer ending "...is not established by the provided
            # sources" followed by five URLs, while the UI badge said 0
            # sources. Contradicting itself in one screen is worse than either
            # behaviour alone — and the reader is invited to go and trust five
            # pages the answer has just disowned.
            sources = []
            if stats is not None:
                stats["sources"] = []
                stats["pages_read"] = 0
                stats["route"] = "general"

        if config.GROUNDING_CHECK_ENABLED:
            try:
                # For a question that asked what to ADD or CHANGE, only figures
                # are checkable. The recommendations are supposed to introduce
                # words the sources never used — that is the answer, not a
                # fabrication — and checking terms scored a good, specific
                # page-improvement answer at 33%, flagging "dosage",
                # "instructions" and "interactive". Invented FIGURES about a
                # real product stay in scope: invariant 39 does not relax.
                # Terms are only worth checking when the answer is about a
                # NAMED subject the sources describe — that is where an
                # invented ingredient, market or approval does real damage
                # (invariant 39). On a general question like "how to make money
                # while travelling" there is no subject to misrepresent, and
                # the term check flags ordinary English instead: `marketable`,
                # `freelance`, `graphic`, `design`. Figures stay checked in
                # every case, because a fabricated rate is a fabricated rate.
                # Detected structurally from the question itself (invariant 51)
                # rather than plumbed through: a capital mid-sentence, a digit,
                # or a URL host. Needs no new parameter and stays consistent
                # with how every other name decision in the project is made.
                named_subject = bool(name_tokens(query))
                report = check_grounding(
                    "".join(written), context_block,
                    advisory=(intent_type in prompts.ADVISORY_INTENTS
                              or not named_subject))
                if stats is not None:
                    stats["grounding"] = round(report["ratio"], 2)
                    stats["unverified"] = report["unsupported"][:10]
                logging.info(f"Groundedness: {report['ratio']:.0%} "
                             f"({len(report['supported'])}/{report['total']} claims "
                             f"found in sources)")
                if report["ratio"] < config.GROUNDING_MIN_RATIO:
                    note = grounding_note(report)
                    if note:
                        written.append(note)
                        yield note
            except Exception as e:
                logging.debug(f"Grounding check failed: {e}")

        if not is_local and sources:
            yield _sources_block(sources)
    except Exception as e:
        logging.warning(f"Synthesis failed: {e}")
        yield "I ran into an error while generating the answer. Please try again."


# Backwards-compatible names used elsewhere / by older callers.
def synthesize_answer_with_llm(query, context, is_local=False):
    return _synthesize(query, context, intent_type="fact_lookup", is_local=is_local)


def synthesize_creative_answer_with_llm(query, context, is_local=False):
    return _synthesize(query, context, intent_type="open_question", is_local=is_local)


def synthesize_smart_fact_answer(query: str, attribute: str, extraction: dict,
                                 is_local: bool = False) -> Generator[str, None, None]:
    """Turn a single extracted value into a natural sentence, deriving age from a DOB etc."""
    if not llm_client:
        yield f"{attribute}: {extraction.get('value', 'unknown')}"
        return

    value = extraction.get("value", "N/A")
    evidence = extraction.get("evidence", "N/A")
    source_url = extraction.get("source_url", "")
    today = datetime.now().strftime("%B %d, %Y")

    system = (
        f"You are a precise reasoning engine. Today's date is {today}.\n"
        f"Question: {query}\n"
        f"Requested attribute: {attribute}\n"
        f"Extracted value: {value}\n"
        f"Supporting evidence: {evidence}\n\n"
        "Write one or two sentences that answer the question directly.\n"
        "If the value is a date of birth and the question asks for age, compute the "
        "age as of today and state it.\n"
        "State only what the evidence supports. Do not speculate.\n"
        + ("Do not add a citation.\n" if is_local else
           "End with the source URL in square brackets.\n")
    )

    try:
        produced = False
        allowed = [source_url] if isinstance(source_url, str) and source_url.startswith("http") else []
        stream = _stream_answer([{"role": "system", "content": system}],
                                temperature=0.0, max_tokens=config.LLM_MAX_TOKENS_FACTUAL)
        for piece in _sanitize_citations(_drop_leaked_reasoning(stream), allowed_urls=allowed):
            produced = True
            yield piece
        if not produced:
            yield f"{attribute}: {value}"
        if not is_local and isinstance(source_url, str) and source_url.startswith("http"):
            yield _sources_block([source_url])
    except Exception as e:
        logging.warning(f"Smart fact synthesis failed: {e}")
        yield f"{attribute}: {value}"
        if not is_local and isinstance(source_url, str) and source_url.startswith("http"):
            yield _sources_block([source_url])


# -------------------------
# Attribute extraction
# -------------------------
def _llm_extractor_pass(query: str, entity: Optional[str], attribute: Optional[str],
                        context_chunks: List[Document]) -> Optional[dict]:
    """Pull one specific attribute value out of the context, with verbatim evidence."""
    if not llm_client or not context_chunks:
        return None

    blob_parts = []
    source_map = {}
    for i, chunk in enumerate(context_chunks):
        source = (chunk.metadata or {}).get("source", "unknown")
        marker = f"[SOURCE_{i}: {source}]"
        source_map[marker] = source
        source_map[f"SOURCE_{i}"] = source
        blob_parts.append(f"{marker}\n{(chunk.page_content or '')[:config.PER_CHUNK_CHARS]}")
    context_blob = "\n\n".join(blob_parts)[:config.MAX_CONTEXT_CHARS]

    system = prompts.extraction_system_prompt()
    user = (
        f"Entity: {entity}\nAttribute: {attribute}\nOriginal question: {query}\n\n"
        f"--- TEXT ---\n{context_blob}\n--- END TEXT ---"
    )

    try:
        completion = _chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0, max_tokens=config.LLM_MAX_TOKENS_EXTRACT, json_mode=True,
        )
        text = completion.choices[0].message.content or ""
        m = re.search(r"\{.*\}", text, re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {}
        if not parsed.get("found"):
            return parsed or None

        # Verify the evidence really came from the context; the model sometimes
        # reports found=true with invented supporting text.
        evidence = (parsed.get("evidence") or "").strip()
        if evidence:
            probe = re.sub(r"\s+", " ", evidence.lower())[:80]
            haystack = re.sub(r"\s+", " ", context_blob.lower())
            if probe and probe not in haystack:
                logging.warning("Extractor returned evidence not present in context; rejecting.")
                return {"found": False}

        marker = parsed.get("source_marker") or ""
        parsed["source_url"] = source_map.get(marker) or source_map.get(marker.strip("[]").split(":")[0], "unknown")
        return parsed
    except Exception as e:
        logging.error(f"Extractor LLM pass failed: {e}")
        return None


# -------------------------
# Live web path
# -------------------------
_ATTR_SEARCH_TERMS = (
    (("wife", "husband", "spouse", "partner", "married"), "spouse"),
    (("age", "how old"), "age"),
    (("birth", "born", "birthday", "dob"), "date of birth"),
    (("party", "political"), "political party"),
    (("ceo", "chief executive"), "CEO"),
    (("founded", "established", "founding"), "founded year"),
    (("headquarter", "hq", "based"), "headquarters"),
    (("price", "cost", "pricing"), "price"),
)


# The indexer's backlog is append-only and nothing ever deduplicated it.
# Observed in the live file: 14 lines holding two verbatim duplicate pairs, so
# the indexer spent a full search-and-fetch cycle re-indexing pages it already
# had — and `_indexed_urls` is process-local (known issue 1), so a restart
# between the two made it worse.
_QUEUE_MAX_LINES = 500


def _queue_key(line: str) -> str:
    """Normalized form used to decide whether two queue entries are the same."""
    return " ".join((line or "").lower().split())


def _enqueue_for_indexing(topic: str) -> bool:
    """
    Append a search TOPIC to the indexer's backlog, at most once.

    Two things are deliberate. It enqueues the built SEARCH QUERY rather than
    the user's raw question: the queue held entries like "can you help me to
    create a online digital campaign for NAT B product for megawecare", and
    indexing a TASK searches the task — which invariant 38 measured returning
    LinkedIn profiles and marketing blogs instead of the product page. And it
    is capped, because an append-only file that every web-routed question
    writes to grows without bound and the indexer only ever drains the head.
    """
    topic = (topic or "").strip()
    if not topic:
        return False
    # A topic too thin to search is worse than no topic: the indexer spends a
    # full search-and-fetch cycle on it and back-fills the corpus with
    # whatever generic pages matched. Observed from the live queue — "online
    # digital marketing campaign strategy for health and wellness products"
    # reduces to "health wellness" once the task wording is stripped, which
    # names nothing and would pull in the entire wellness-blog internet.
    # Length alone cannot judge this: "NAT B megawecare" is two tokens and an
    # excellent topic, "health wellness" is two tokens and would pull in the
    # entire wellness-blog internet. What separates them is whether the topic
    # NAMES something — structurally detected, no vocabulary (invariant 51).
    if len(tokenize(topic)) < 3 and not name_tokens(topic):
        logging.debug(f"[Queue] Too generic to index, skipping: {topic!r}")
        return False
    try:
        try:
            with open(config.INDEXING_QUEUE_FILE, "r", encoding="utf-8") as f:
                lines = [ln.rstrip("\n") for ln in f]
        except FileNotFoundError:
            lines = []

        key = _queue_key(topic)
        if any(_queue_key(ln) == key for ln in lines):
            logging.debug(f"[Queue] Already queued, skipping: {topic!r}")
            return False

        lines.append(topic)
        if len(lines) > _QUEUE_MAX_LINES:
            # Drop from the FRONT: the head is what the indexer drains next, so
            # trimming the tail would discard the newest topics and leave a
            # backlog that never reaches them.
            lines = lines[-_QUEUE_MAX_LINES:]
        with open(config.INDEXING_QUEUE_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        logging.info(f"[Queue] Queued for indexing: {topic!r}")
        return True
    except Exception as e:
        logging.debug(f"Failed to enqueue for indexing: {e}")
        return False


def _build_search_query(query: str, intent: dict) -> str:
    entity = intent.get("entity")
    attribute = intent.get("attribute")
    if entity and attribute:
        attr_low = attribute.lower()
        term = attribute
        for keys, mapped in _ATTR_SEARCH_TERMS:
            if any(k in attr_low for k in keys):
                term = mapped
                break
        return f'"{entity}" {term}'
    # A task request must be grounded in facts about its SUBJECT, so research the
    # subject rather than the task. Searching "digital marketing campaign plan for
    # Zyntrix 400" returned LinkedIn profiles and academic papers; searching
    # "Zyntrix 400 Vitalis Health" returns the manufacturer's own product page first.
    # The model is told this too, but it got it wrong on exactly this query, so
    # the deterministic path wins.
    if intent.get("intent_type") == "task_request":
        subject = subject_of_task(query, entity)
        if subject and len(subject) >= 3:
            logging.info(f"[WEB] task_request -> researching subject: {subject!r}")
            return subject

    candidate = intent.get("search_query")
    if isinstance(candidate, str) and candidate.strip():
        candidate = candidate.strip()
        # "Which bank is cheapest" cannot be answered from a BANK's pages, and
        # a bank's pages are exactly what the search returns. Measured on
        # "which bank gives minimum interest car loan in 2026": six vendor
        # sites, none publishing a rival's rate and most hiding their own
        # behind "Click Here" on a client-rendered page. The answer was
        # accurate and useless — it reported that no rate appeared anywhere.
        # Adding a comparison term moved an aggregator with a real table to
        # first place. A comparison is a different KIND of document from a
        # product page, and only one of them can rank anything.
        if (is_cross_vendor_superlative(query)
                and not re.search(r"\b(?:compar|versus|vs\b|rank)", candidate, re.I)):
            candidate = f"{candidate} comparison"
            logging.info(f"[WEB] Cross-vendor superlative -> {candidate!r}")
        return candidate
    return query


def _read_batch(batch: List[Dict]) -> List[Tuple[str, str]]:
    """Fetch one batch of results, using the URL cache where possible."""
    to_fetch, cached_docs = [], []
    for r in batch:
        url = r.get("url")
        if not url or not isinstance(url, str) or not url.startswith("http"):
            continue
        hit = cache_get_url(url)
        if hit and hit[0] and len(hit[0]) >= config.WEB_MIN_PAGE_CHARS:
            cached_docs.append((url, hit[0]))
        else:
            to_fetch.append(url)

    if cached_docs:
        logging.info(f"[WEB] {len(cached_docs)} page(s) served from URL cache.")

    fetched = []
    outcome: Dict[str, str] = {}
    if to_fetch:
        fetched = fetch_pages_parallel(
            to_fetch,
            max_workers=config.WEB_FETCH_TOP_N,
            timeout=config.WEB_FETCH_TIMEOUT,
            min_pages=config.WEB_MIN_PAGES,
            report=outcome,
        )
        for url, text in fetched:
            if text and len(text) >= config.WEB_MIN_PAGE_CHARS:
                cache_set_url(url, text)

    good = cached_docs + [(u, t) for u, t in fetched if t and len(t) >= config.WEB_MIN_PAGE_CHARS]

    # Record what actually worked, so ranking learns which sources are reachable.
    # Only genuine attempts count: a URL we skipped because we already had enough
    # pages says nothing about that domain, and marking it failed would demote a
    # perfectly good source (groww.in was penalised this way before the fix).
    for url, state in outcome.items():
        if state == "skipped":
            continue
        try:
            record_domain_result(_domain_of(url), state == "ok")
        except Exception:
            pass

    return good


def _fetch_and_chunk(results: List[Dict], broad: bool = False
                     ) -> Tuple[List[Document], List[Dict]]:
    """
    Read the top-ranked result pages and split them into chunks.

    `broad` raises both the batch size and the bar for "enough pages", for
    questions that RANK ACROSS PROVIDERS. Measured on "which bank has the
    lowest car loan interest rate in India": Google returned 10 comparison
    results, this opened 5, four were readable — and because 4 >= the ordinary
    `WEB_MIN_PAGES` of 3, the overflow wave below never ran and results 6-10
    were never opened. No aggregator lists every bank, so the answer named the
    two banks the surviving pages happened to carry and stopped. For a ranking
    question the second wave is not a rescue, it is the point.

    If the first batch yields too few readable pages, a SECOND wave fetches the
    next block of search results rather than answering from whatever scraps
    loaded. Observed live: a finance query read 2 of 5 pages — the sites holding
    the data blocked automated access — and the answer was then built from an
    unrelated blog, reporting that no data existed when results 6-10 had it.
    Bot-blocking is common enough on exactly the data-rich domains these
    questions need that widening the net is the difference between an answer and
    an apology.

    Returns (chunks, results_that_failed_to_fetch). Failed URLs fall back to
    their Google snippet so no result is lost entirely.
    """
    top_n = config.WEB_FETCH_TOP_N_BROAD if broad else config.WEB_FETCH_TOP_N
    min_pages = config.WEB_MIN_PAGES_BROAD if broad else config.WEB_MIN_PAGES
    if broad:
        logging.info(f"[WEB] Ranking question: reading up to {top_n} pages "
                     f"(want {min_pages}+) instead of {config.WEB_FETCH_TOP_N}.")

    first = results[:top_n]
    pages = _read_batch(first)
    attempted = list(first)

    if len(pages) < min_pages and len(results) > top_n:
        overflow = results[top_n:top_n + top_n]
        if overflow:
            logging.info(f"[WEB] Only {len(pages)} readable page(s); trying "
                         f"{len(overflow)} more search result(s).")
            pages += _read_batch(overflow)
            attempted += overflow

    got = {u for u, _ in pages}
    failed = [r for r in attempted if r.get("url") not in got]

    chunks = _chunk_pages(pages)

    logging.info(f"[WEB] Read {len(pages)}/{len(attempted)} pages -> {len(chunks)} chunks.")
    return chunks, failed


def site_answer(query: str, urls: List[str], intent: dict, q_emb: np.ndarray,
                stats: Optional[Dict] = None) -> Generator[str, None, None]:
    """
    Answer from a site the user named in the question.

    A URL in the question means "read this", not "search for this". Sending it
    to Google returns pages *about* the domain, or nothing, and the assistant
    then answers from general knowledge having never opened the site — which is
    exactly what happened when asked how to improve engagement on a site whose
    address was given in the question.

    When the question concerns the whole site, the sitemap supplies the other
    pages: the homepage alone cannot say what a company sells or how its
    catalogue is organised.
    """
    targets = list(urls)
    if asks_about_whole_site(query) or intent.get("intent_type") in OPEN_INTENTS:
        try:
            discovered = discover_site_urls(urls[0], limit=config.SITE_DISCOVER_LIMIT)
            for u in discovered:
                if u not in targets:
                    targets.append(u)
            logging.info(f"[SITE] {len(discovered)} page(s) discovered for {urls[0]}")
        except Exception as e:
            logging.warning(f"[SITE] Discovery failed: {e}")

    targets = targets[:config.SITE_CRAWL_PAGES]
    logging.info(f"[SITE] Reading {len(targets)} page(s).")

    report: Dict[str, str] = {}
    pages = fetch_pages_parallel(targets, timeout=config.WEB_FETCH_TIMEOUT,
                                 min_pages=len(targets), report=report)
    for url, state in report.items():
        if state != "skipped":
            try:
                record_domain_result(_domain_of(url), state == "ok")
            except Exception:
                pass

    if not pages:
        host = _domain_of(urls[0])
        yield (f"I could not read **{host}**. The address may be wrong, the site may be "
               f"unreachable, or it may block automated access. Please check the URL, or "
               f"paste the page content here and I will work from that.")
        return

    chunks = _dedupe_docs(_chunk_pages(pages))
    logging.info(f"[SITE] Read {len(pages)}/{len(targets)} page(s) -> {len(chunks)} chunks.")

    try:
        ranked = combined_rerank(query, q_emb, chunks, use_cross_encoder=USE_CROSS_ENCODER)
        if len(ranked) > config.MAX_CONTEXT_CHUNKS:
            ranked = mmr_diverse(ranked[:config.MMR_POOL],
                                 k=config.MAX_CONTEXT_CHUNKS,
                                 lambda_mult=config.MMR_DIVERSITY)
    except Exception as e:
        logging.warning(f"[SITE] Rerank failed: {e}")
        ranked = chunks
    context = ranked[:config.MAX_CONTEXT_CHUNKS]

    if stats is not None:
        stats["route"] = "site"
        stats["sources"] = _unique_sources(context)
        stats["pages_read"] = len(pages)

    intent_type = intent.get("intent_type") or "open_question"
    if stats is not None:
        stats["intent"] = intent_type
    # The site content IS the evidence here, so the relevance gate is bypassed.
    yield from _synthesize(query, context, intent_type=intent_type,
                           is_local=False, realtime=False, q_emb=q_emb, stats=stats,
                           require_relevance=False)


# Intents whose answer is a single short fact. Only these can possibly be
# satisfied by a ~160-character search snippet.
_SNIPPET_ELIGIBLE_INTENTS = {"attribute_lookup", "fact_lookup"}

# Wording that guarantees a snippet cannot be enough, whatever the intent says:
# each of these needs figures, several items, or reasoning over a whole page.
_NEEDS_DEPTH_RE = re.compile(
    r"\b(?:compare|versus|\bvs\b|difference|list|top\s+\d+|best|ranking|rank|"
    r"how\s+(?:do|to|can|should)|why|explain|analy[sz]e|review|audit|plan|"
    r"strategy|campaign|steps|guide|pros\s+and\s+cons|breakdown|all\s+the)\b",
    re.IGNORECASE,
)


def _subject_hint(query: str) -> str:
    """A short label for what is being asked, when no attribute was parsed."""
    words = [w for w in re.split(r"\W+", query or "") if len(w) > 2]
    return " ".join(words[:6]) or "answer"


def _snippets_may_suffice(query: str, intent: dict) -> bool:
    """
    Could a search snippet plausibly hold the whole answer?

    Conservative on purpose. A wrong "yes" only costs a cheap extractor call
    that then fails its own verbatim check and falls through to the full read;
    a wrong "no" costs the user 12-30 seconds on every simple question.
    """
    if not config.SNIPPET_FIRST_ENABLED:
        return False
    if intent.get("intent_type") not in _SNIPPET_ELIGIBLE_INTENTS:
        return False
    if intent.get("requires_realtime"):
        # Prices and rankings move; a cached snippet may be stale.
        return False
    if _NEEDS_DEPTH_RE.search(query or ""):
        return False
    if len((query or "").split()) > config.SNIPPET_MAX_QUERY_WORDS:
        return False
    return True


def web_answer(query: str, intent: dict, q_emb: np.ndarray,
               stats: Optional[Dict] = None) -> Generator[str, None, None]:
    """
    Single live-web answer: search -> rank -> READ the pages -> rerank chunks ->
    synthesize. Yields answer text only; the caller emits status messages.
    """
    search_q = _build_search_query(query, intent)
    logging.info(f"[WEB] Search query: {search_q}")

    # Bias the search to the region the question is about, and to recent pages
    # when the question is time-bound. Without either, a query about Indian
    # mutual fund returns for a specific month came back with evergreen US
    # articles from Vanguard and Forbes.
    country = detect_country(query) or config.SEARCH_COUNTRY or None
    realtime = bool(intent.get("requires_realtime"))
    date_restrict = config.SEARCH_DATE_RESTRICT if realtime else None
    if country or date_restrict:
        logging.info(f"[WEB] Search filters: gl={country or '-'} dateRestrict={date_restrict or '-'}")

    try:
        raw_results = web_search(search_q, max_results=config.WEB_SEARCH_RESULTS,
                                         country=country, date_restrict=date_restrict)
        # A freshness filter can over-restrict; fall back to an unfiltered search
        # rather than reporting that nothing exists.
        if not raw_results and date_restrict:
            logging.info("[WEB] Date-restricted search returned nothing; retrying without it.")
            raw_results = web_search(search_q, max_results=config.WEB_SEARCH_RESULTS,
                                             country=country)
    except Exception as e:
        logging.error(f"Google search failed: {e}")
        yield "The live web search failed, so I could not look this up. Please try again."
        return

    if not raw_results:
        yield f"I searched the web for '{search_q}' but did not find any usable results."
        return

    # Which search engine actually answered. Recorded so the UI and `ask.py`
    # can show it: with a fallback in play, two identical-looking answers can
    # come from different engines, and "why did this answer change?" is
    # unanswerable without it.
    if stats is not None:
        stats["search_provider"] = raw_results[0].get("provider") or "unknown"
        stats["search_query"] = search_q

    # --- Snippet-first shortcut for narrow factual questions -------------
    # Reading five pages costs 12-30s. For "who is the CEO of X" the answer is
    # usually sitting in the search snippet already, and scraping to confirm what
    # we can already see is waste the user feels on every question.
    #
    # This is safe ONLY because it is verified, not assumed. Snippet-only
    # synthesis was this project's original quality bug — 160 characters is not
    # enough to write from. The shortcut therefore runs the strict extractor,
    # which must quote its evidence VERBATIM from the snippet text; if the value
    # is not literally there, the extractor returns found=false and we fall
    # through to the full read. A shortcut that could invent would be worse than
    # no shortcut.
    if _snippets_may_suffice(query, intent):
        snippet_docs = [
            Document(page_content=f"{r.get('title') or ''}\n{r.get('snippet') or ''}".strip(),
                     metadata={"source": r["url"]})
            for r in raw_results[:config.SNIPPET_CANDIDATES]
            if r.get("url") and (r.get("snippet") or r.get("title"))
        ]
        if snippet_docs:
            t_snip = time.time()
            extraction = None
            try:
                extraction = _llm_extractor_pass(query, intent.get("entity"),
                                                 intent.get("attribute") or _subject_hint(query),
                                                 snippet_docs)
            except Exception as e:
                logging.debug(f"[WEB] Snippet extraction failed: {e}")

            if extraction and extraction.get("found"):
                src = extraction.get("source_url")
                logging.info(f"[WEB] Answered from search snippets in "
                             f"{time.time() - t_snip:.1f}s — no page fetch needed.")
                if stats is not None:
                    stats["route"] = "snippet"
                    stats["sources"] = [src] if isinstance(src, str) and src.startswith("http") else []
                    stats["pages_read"] = 0
                yield from synthesize_smart_fact_answer(
                    query, intent.get("attribute") or "answer", extraction, is_local=False)
                return
            logging.info("[WEB] Snippets did not contain a verifiable answer; reading pages.")

    # Rank the whole result set, not just the first batch: _fetch_and_chunk may
    # need a second wave when the top pages block automated access.
    ranked = _rerank_search_results(search_q, intent.get("entity"), raw_results,
                                    top_k=config.WEB_SEARCH_RESULTS)
    if not ranked:
        ranked = raw_results[:config.WEB_FETCH_TOP_N]

    broad = needs_source_breadth(query, intent.get("intent_type"))
    chunks, failed = _fetch_and_chunk(ranked, broad=broad)
    if stats is not None:
        stats["pages_read"] = len({(d.metadata or {}).get("source") for d in chunks})

    # Snippet fallback for pages we could not read.
    for r in failed:
        snippet = (r.get("snippet") or "").strip()
        url = r.get("url")
        if snippet and url:
            title = r.get("title") or ""
            chunks.append(Document(page_content=f"{title}\n{snippet}", metadata={"source": url}))

    if not chunks:
        yield ("I found web results but could not read any of the pages — they are likely "
               "blocking automated access. Try rephrasing the question.")
        return

    chunks = _dedupe_docs(chunks)

    # Relevance-only ranking fills the context with near-duplicate passages about
    # the same few items. Asked for "protein-rich foods", it returned 8 chunks
    # covering the same handful and silently dropped the highest-protein
    # options entirely. MMR over the top slice buys coverage within the same
    # token budget, which matters most for list-shaped intents.
    try:
        ranked_chunks = combined_rerank(query, q_emb, chunks, use_cross_encoder=USE_CROSS_ENCODER)
        if len(ranked_chunks) > config.MAX_CONTEXT_CHUNKS:
            pool = ranked_chunks[:config.MMR_POOL]
            diverse = mmr_diverse(pool, k=config.MAX_CONTEXT_CHUNKS,
                                  lambda_mult=config.MMR_DIVERSITY)
            if diverse:
                logging.info(f"[WEB] MMR selected {len(diverse)} diverse chunks from "
                             f"{len(pool)} (of {len(ranked_chunks)} ranked).")
                ranked_chunks = diverse
        # Reading more pages is wasted if the context then quotes two of them.
        # Measured on the car-loan question: four comparison pages were read and
        # the top eight chunks came from TWO, so the answer could only name the
        # banks those two listed. MMR cannot express this — two chunks from one
        # page can be lexically diverse and still leave five pages unread. Runs
        # AFTER MMR so it reorders a set that is already near-duplicate-free.
        if broad and ranked_chunks:
            spread = spread_across_sources(
                ranked_chunks,
                [(d.metadata or {}).get("source", "") for d in ranked_chunks],
                k=config.MAX_CONTEXT_CHUNKS,
                max_per_key=config.BREADTH_MAX_CHUNKS_PER_SOURCE)
            if spread:
                before = len({(d.metadata or {}).get("source")
                              for d in ranked_chunks[:config.MAX_CONTEXT_CHUNKS]})
                after = len({(d.metadata or {}).get("source")
                             for d in spread[:config.MAX_CONTEXT_CHUNKS]})
                logging.info(f"[WEB] Source spread: {before} -> {after} distinct "
                             f"source(s) in the context.")
                ranked_chunks = spread
    except Exception as e:
        logging.warning(f"Chunk rerank failed: {e}")
        ranked_chunks = chunks
    context = ranked_chunks[:config.MAX_CONTEXT_CHUNKS]
    if stats is not None:
        stats["sources"] = _unique_sources(context)

    # Near-name siblings are a trust problem, not a ranking detail: answering
    # about NOVA-C Ester when NOVA C was asked for is wrong in a way the reader
    # cannot see. Name the alternatives so they can redirect.
    entity_for_variants = intent.get("entity")
    if entity_for_variants:
        siblings = variant_names(
            entity_for_variants,
            [((d.metadata or {}).get("source", ""), (d.metadata or {}).get("title", ""))
             for d in context]
        ) or variant_names(
            entity_for_variants,
            [(r.get("url") or "", r.get("title") or "") for r in ranked[:8]]
        )
        if siblings:
            listed = ", ".join(f"**{v.split(':')[0].strip()}**" for v in siblings[:4])
            yield (f"*Note: this brand also has {listed}. The answer below is about "
                   f"**{entity_for_variants}** — tell me if you meant one of the others.*\n\n")

    intent_type = intent.get("intent_type")
    entity, attribute = intent.get("entity"), intent.get("attribute")

    # Attribute lookups: try precise extraction first, over full page text.
    if intent_type == "attribute_lookup" and entity and attribute:
        extraction = _llm_extractor_pass(query, entity, attribute, context)
        if extraction and extraction.get("found"):
            logging.info("[WEB] Extractor pass succeeded.")
            yield from synthesize_smart_fact_answer(query, attribute, extraction, is_local=False)
            return
        logging.info("[WEB] Extractor pass found nothing; falling back to synthesis.")

    realtime = bool(intent.get("requires_realtime")) or intent_type in REALTIME_INTENTS
    yield from _synthesize(query, context, intent_type=intent_type,
                           is_local=False, realtime=realtime, q_emb=q_emb, stats=stats)


# -------------------------
# Main entry point
# -------------------------
def _lexical_candidates(terms: List[str], limit: int) -> List[Document]:
    """
    Documents containing the query's distinctive terms VERBATIM.

    The second retrieval channel. Chroma's `$contains` is an exact substring
    filter over stored text, which is precisely the signal a dense vector
    cannot represent: "zyntrix" either appears on the page or it does not.

    Ordered by term count — a chunk matching every distinctive term outranks
    one matching a single term — because `$contains` is a filter, not a ranker,
    and returns matches in insertion order otherwise.

    Degrades to [] on any failure. This is an ADDITIVE channel: losing it costs
    recall, never correctness, so it must never be able to break a query.
    """
    if not terms:
        return []
    try:
        collection = chroma._collection
    except Exception:
        return []

    # Scan wider than we return: the hit COUNT per term is a free document-
    # frequency estimate, and it is only informative while under the cap.
    probe = max(limit * 3, 60)

    def _scan(term: str, cap: int) -> Tuple[List[Tuple[str, dict]], bool]:
        """
        Word-boundary matches for `term`, plus whether the window filled up.

        `$contains` matches bytes and does not fold case, so a lowercased query
        token never matches the capitalised text it is looking for. Ask about
        every plausible spelling in one filter.
        """
        variants = casing_variants(term)
        where = ({"$contains": variants[0]} if len(variants) == 1
                 else {"$or": [{"$contains": v} for v in variants]})
        got = collection.get(where_document=where,
                             include=["documents", "metadatas"], limit=cap)
        docs = got.get("documents") or []
        metas = got.get("metadatas") or []
        # `$contains` is a raw SUBSTRING filter, so it matched "nat" inside
        # "natural" and "liver" inside "delivers". Re-check on a word boundary
        # before anything is allowed into the pool.
        kept = [(text, meta or {}) for text, meta in zip(docs, metas)
                if text and contains_term(text, term)]
        return kept, len(docs) >= cap

    pools: Dict[str, List[Tuple[str, dict]]] = {}
    capped: Dict[str, bool] = {}
    for term in terms:
        try:
            hits, hit_cap = _scan(term, probe)
            # A FULL window means the count is unmeasured, and both decisions
            # below depend on the count: whether the term is absent, and
            # whether it is too common to be a key. Re-scan wide enough to
            # settle it. Measured: the first 60 substring hits for "nat" were
            # all "national"/"international", so the channel called it absent
            # while 423 chunks carried the real word; and "nat b" — a product
            # name — was called corpus-wide on 60 hits out of 2,899 chunks.
            if hit_cap and config.LEXICAL_PROBE_MAX > probe:
                hits, hit_cap = _scan(term, config.LEXICAL_PROBE_MAX)
                logging.info(f"[HYBRID] {term!r} unmeasured at {probe}; "
                             f"re-scanned to {config.LEXICAL_PROBE_MAX} -> {len(hits)} hits")
            pools[term] = hits
            capped[term] = hit_cap
        except Exception as e:
            logging.debug(f"[HYBRID] $contains failed for {term!r}: {e}")
            continue

    # A term with no hits at all means the thing the user named is simply not
    # in this corpus, and the lexical channel must then return NOTHING rather
    # than fall back to whatever generic term did match. Measured live: for
    # "Hepalin Forte liver" the corpus held no "hepalin" and no "forte", so the
    # channel keyed on "liver" alone and contributed three protein-metabolism
    # papers — actively worse than returning nothing, because RRF then promotes
    # them and they dilute the off-topic gate that would have sent the query to
    # the web. The dense channel is what provides recall here; this one is the
    # precision channel and should stay silent when it has nothing to say.
    missing = [t for t in terms if not pools.get(t)]
    if missing:
        logging.info(f"[HYBRID] {missing} absent from the corpus; lexical channel silent.")
        return []

    # --- Which terms actually discriminate? Ask the corpus, not a word list. -
    # No fixed list can answer this, because it is not a property of the
    # language: "supplement" is filler in a pharmacy catalogue and a strong key
    # in a news corpus. The hit counts just measured ARE document frequency, so
    # the loaded data itself says which terms are too widespread to require —
    # dynamically, for any corpus, with nothing to configure per deployment.
    try:
        total = collection.count() or 0
    except Exception:
        total = 0

    # Still capped after the wide re-scan means df is genuinely unmeasured, and
    # a term with that many hits is too widespread to be worth requiring. Note
    # this must test the CAP, not a raw count: comparing the hit count against
    # the probe size called any term with 60 matches corpus-wide, which on a
    # 2,899-chunk store is 2% — it discarded product names as filler.
    common = {t for t, docs in pools.items()
              if capped.get(t)
              or (total and len(docs) / total > config.LEXICAL_MAX_DF)}

    discriminating = {t: d for t, d in pools.items() if t not in common}
    if not discriminating:
        # Every term is everywhere. There is no name to key on, so this is a
        # topical question, which is exactly what the dense channel is for.
        logging.info(f"[HYBRID] all of {sorted(common)} are corpus-wide; dense only.")
        return []
    if common:
        logging.info(f"[HYBRID] {sorted(common)} too common in this corpus to be a key.")

    # The rarest term is the discriminating one, and the hit counts say which
    # it is — document frequency, for free, no index to maintain. Requiring it
    # is what stops a chunk that merely contains the common word from entering
    # the pool: for "Nova C vitamin" the channel returned PubMed abstracts
    # matching "vitamin" alone, and RRF promoted them to the top three. This
    # channel exists to find the NAMED thing; a hit that misses the name is not
    # a hit. Corpus-wide terms still count toward ranking below, just not
    # toward admission.
    primary = min(discriminating, key=lambda t: len(discriminating[t]))
    others = [t for t in discriminating if t != primary]
    logging.debug(
        f"[HYBRID] df: { {t: len(d) for t, d in pools.items()} } -> primary={primary!r}")

    # AND-semantics, not OR: a chunk must contain EVERY distinctive term.
    # One short token is not evidence — "nat" appears as a whole word
    # throughout PubMed reference lists ("Nova Commun", "Nat Rev Endocrinol"),
    # so an OR pool pulled 16 unrelated abstracts in for "Nova C vitamin" and
    # RRF put them first. Co-occurrence of every term is what makes a lexical
    # hit mean something. Strict on purpose: dense retrieval already supplies
    # recall, so this channel is free to trade it away for precision.
    hits: Dict[str, Tuple[Document, int]] = {}
    for text, meta in pools[primary]:
        key = text[:200]
        if key in hits:
            continue
        if not all(contains_term(text, t) for t in others):
            continue
        hits[key] = (Document(page_content=text, metadata=meta), len(terms))

    ranked = sorted(hits.values(), key=lambda p: -p[1])
    return [doc for doc, _ in ranked[:limit]]


def _hybrid_retrieve(query: str, q_emb, entity: Optional[str] = None
                     ) -> Tuple[List[Document], List[float], float]:
    """
    Dense + lexical retrieval, fused by Reciprocal Rank Fusion.

    Returns (documents, dense_similarities, top_similarity) so the caller's
    routing logic keeps working unchanged — `top_sim` still means "how good was
    the best DENSE match", which is what `BEST_SCORE_WEAK` was calibrated
    against. Fusion changes the ORDER and the membership of the candidate pool,
    not the routing threshold; conflating the two would silently re-tune a
    threshold that has a measured justification behind it.

    Documents found only by the lexical channel carry a dense similarity of 0.0.
    That is honest — no vector comparison was made — and harmless, because the
    cross-encoder reranks the pool afterwards and is the actual quality filter
    (invariant 25).
    """
    dense: List[Document] = []
    dense_sims: List[float] = []
    try:
        results = chroma.similarity_search_by_vector_with_relevance_scores(
            q_emb[0].tolist(), k=config.LOCAL_RETRIEVAL_K
        )
        dense = [doc for doc, _ in results]
        # Chroma gives squared-L2 distances; convert before any threshold check.
        dense_sims = [distance_to_similarity(score) for _, score in results]
    except Exception as e:
        logging.warning(f"Local retrieval failed: {e}")

    top_sim = max(dense_sims) if dense_sims else 0.0

    if not config.HYBRID_RETRIEVAL:
        return dense, dense_sims, top_sim

    terms = lexical_query_terms(query, entity=entity,
                                limit=config.LEXICAL_QUERY_TERMS)
    lexical = _lexical_candidates(terms, limit=config.LEXICAL_RETRIEVAL_K)
    if not lexical:
        logging.info(f"[HYBRID] lexical channel found nothing for {terms}")
        return dense, dense_sims, top_sim

    # BM25 ranks the lexical pool properly; `$contains` only filtered it.
    # Chunks BM25 scores at zero are DROPPED, not kept in their arbitrary
    # `$contains` order. An earlier version fell back to the unranked pool when
    # BM25 returned nothing, which handed RRF a list of irrelevant chunks in
    # insertion order and let it promote them to the top — measured live, the
    # top three results for "Hepalin Forte liver" became a protein-foods blog.
    # An empty lexical channel is the correct outcome when nothing matches.
    try:
        bm25 = BM25([d.page_content or "" for d in lexical])
        order = bm25.top_n(query, config.LEXICAL_RETRIEVAL_K)
        lexical = [lexical[i] for i in order]
    except Exception as e:
        logging.debug(f"[HYBRID] BM25 scoring failed: {e}")
        lexical = []

    if not lexical:
        logging.info("[HYBRID] lexical channel scored nothing; dense only.")
        return dense, dense_sims, top_sim

    # Fuse on content, not on object identity: the same chunk arrives as two
    # distinct Document instances from the two channels, and fusing by identity
    # would score it twice as two separate documents instead of rewarding the
    # agreement between channels — the exact opposite of the intent.
    by_key: Dict[str, Document] = {}
    sim_by_key: Dict[str, float] = {}

    def key_of(doc: Document) -> str:
        return (doc.page_content or "")[:200]

    dense_ranking = []
    for doc, sim in zip(dense, dense_sims):
        k = key_of(doc)
        by_key.setdefault(k, doc)
        sim_by_key[k] = max(sim_by_key.get(k, 0.0), sim)
        dense_ranking.append(k)

    lexical_ranking = []
    for doc in lexical:
        k = key_of(doc)
        by_key.setdefault(k, doc)
        sim_by_key.setdefault(k, 0.0)
        lexical_ranking.append(k)

    fused = reciprocal_rank_fusion(
        [dense_ranking, lexical_ranking],
        weights=[config.DENSE_WEIGHT, config.LEXICAL_WEIGHT],
    )

    docs = [by_key[k] for k, _ in fused if k in by_key]
    sims = [sim_by_key.get(k, 0.0) for k, _ in fused if k in by_key]

    new = sum(1 for k in lexical_ranking if k not in set(dense_ranking))
    logging.info(
        f"[HYBRID] dense={len(dense)} lexical={len(lexical)} "
        f"(+{new} the vector search missed) terms={terms} -> {len(docs)} fused"
    )
    return docs, sims, top_sim


def answer_question_dynamic(query: str, convo_history: Optional[List[str]] = None,
                            stats: Optional[Dict] = None) -> Generator[str, None, None]:
    """
    Answer a question, streaming text chunks.

    Yields both status lines and answer text; only answer text is cached.

    `stats` is an optional dict the caller supplies; it is populated in place
    with route, intent, timing and sources so a UI can show provenance without
    parsing the answer text. Passed in rather than stored on the module so
    concurrent sessions cannot overwrite each other's metadata.
    """
    t_start = time.time()
    s = stats if stats is not None else {}
    s.update({"route": None, "intent": None, "entity": None, "sources": [],
              "elapsed": None, "cached": False, "top_sim": 0.0, "pages_read": 0})
    query = (query or "").strip()
    if not query:
        yield "Please ask a question."
        return

    logging.info(f"[QUERY] {query}")

    # --- Follow-up resolution -------------------------------------------
    # Done FIRST, before the cache is consulted, because "what about its
    # dosage?" is not a cache key — the same four words mean something
    # different in every conversation, so caching or retrieving on them
    # directly is wrong in both directions.
    resolved = resolve_followup(query, history=convo_history)
    if resolved != query:
        logging.info(f"[FOLLOW-UP] Resolved to: {resolved!r}")
        s["resolved_query"] = resolved
        query = resolved

    # --- Messages that need no retrieval ---------------------------------
    # "hi" is not a research question, and routing it like one costs an intent
    # call, a web search for the word "hi", several page fetches and a
    # synthesis — 5-9k tokens of a 200,000/day cap (invariant 32), to answer a
    # greeting from whatever the web says. Checked AFTER follow-up resolution
    # so a resolved question is never mistaken for smalltalk, and before the
    # cache because the reply is free either way.
    chat = looks_like_smalltalk(query)
    if chat:
        reply = prompts.smalltalk_answer(chat)
        if reply:
            logging.info(f"[SMALLTALK] {chat}; answered without retrieval.")
            s.update({"route": "smalltalk", "intent": "open_question",
                      "elapsed": time.time() - t_start})
            yield reply
            return

    cached = cache_get_answer(query)
    if cached:
        logging.info("Cache hit.")
        s.update({"route": "cache", "cached": True, "elapsed": time.time() - t_start})
        yield cached
        return

    # --- Pasted code is CONTEXT, not the query ---------------------------
    # A message that pastes a config file is a question about the technology in
    # it. Embedding sixty lines of JavaScript puts the query vector somewhere
    # unrelated to what was asked, and sending it to a search engine is worse.
    # `query` stays intact — the model must still see the code — but retrieval,
    # intent detection and search work from the PROSE plus the dependency names.
    #
    # Observed: a pasted `next.config.js` produced advice to "use the `domains`
    # list instead of `remotePatterns`" (backwards — `domains` is the deprecated
    # one) and to "enable HTTP/2 Server Push" (removed from Chrome in 2022).
    # Neither was grounded in anything, because nothing had searched for
    # Next.js at all.
    has_code = looks_like_code(query)
    retrieval_text = strip_code(query) if has_code else query
    technologies = code_technologies(query) if has_code else []
    if has_code:
        logging.info(f"[CODE] Question carries code; technologies={technologies}, "
                     f"retrieving on: {retrieval_text[:70]!r}")
        s["technologies"] = technologies

    try:
        q_emb = embed_query_text(retrieval_text)
    except Exception as e:
        logging.error(f"Failed to embed query: {e}")
        yield "There was an error processing your question."
        return

    # --- A site named in the question ------------------------------------
    # Checked before retrieval and before search: the user has told us exactly
    # where to look, so looking anywhere else is wasted effort and a worse answer.
    named_urls = extract_urls(query) if config.SITE_MODE_ENABLED else []
    if named_urls:
        logging.info(f"[SITE] Question names {len(named_urls)} URL(s); reading directly.")
        s["route"] = "site"
        host = _domain_of(named_urls[0])
        yield f"*Reading {host} directly.*\n\n"
        parts: List[str] = []
        try:
            for piece in site_answer(query, named_urls, intent_for_site(query, convo_history),
                                     q_emb, stats=s):
                parts.append(piece)
                yield piece
        except Exception as e:
            logging.exception(f"Site read failed: {e}")
            yield "Something went wrong while reading that site. Please try again."
            return
        s["elapsed"] = time.time() - t_start
        _maybe_cache(query, parts)
        return

    # --- Verified answer memory -----------------------------------------
    # An answer a human approved for an equivalent question beats anything we
    # can re-derive, and costs nothing. Checked before retrieval, intent
    # detection or any API call.
    try:
        # `query` is required, not optional: without it the subject check
        # cannot run and a structurally identical question about a different
        # product collects the wrong approved answer, before any retrieval.
        curated = feedback.find_curated_answer(q_emb, query=query)
    except Exception as e:
        logging.debug(f"Curated lookup failed: {e}")
        curated = None

    if curated:
        answer, curated_sources, sim = curated
        s.update({"route": "curated", "sources": curated_sources,
                  "pages_read": len(curated_sources), "top_sim": round(sim, 3),
                  "elapsed": time.time() - t_start})
        logging.info(f"Answering from verified memory (sim={sim:.3f}).")
        yield answer
        if curated_sources:
            yield _sources_block(curated_sources)
        return

    # --- Local retrieval (hybrid: dense + lexical, fused by RRF) ---------
    candidates, sims, top_sim = _hybrid_retrieve(query, q_emb)
    s["top_sim"] = round(float(top_sim), 3)
    logging.info(f"Local top similarity = {top_sim:.3f} over {len(candidates)} candidates")

    # --- Intent ----------------------------------------------------------
    try:
        intent = detect_intent_full(retrieval_text, convo_history=convo_history)
    except Exception as e:
        logging.warning(f"Intent detection failed: {e}")
        intent = {"entity": None, "attribute": None, "intent_type": "open_question",
                  "topic": None, "requires_realtime": False,
                  "search_query": retrieval_text}

    # Search for the TECHNOLOGY, not the pasted source. "improve website speed"
    # returns marketing listicles; "next next-intl improve website speed"
    # returns the framework's own performance documentation, which is what
    # stops the answer recommending a deprecated API from memory.
    if technologies:
        # ONLY the primary technology — the first entry, which comes from the
        # config filename and so names the framework itself. Adding every
        # dependency skews the search towards whichever one happens to be
        # listed: prepending `next-intl` to a question about performance
        # returned a localization tutorial as the top result. A framework's
        # plugins are rarely what a question is about; the framework is.
        primary = technologies[0]
        sq = (intent.get("search_query") or retrieval_text).strip()
        if primary.lower() not in sq.lower():
            intent["search_query"] = f"{primary} {sq}".strip()
            logging.info(f"[CODE] Search query -> {intent['search_query']!r}")

    entity, attribute = intent.get("entity"), intent.get("attribute")
    intent_type = intent.get("intent_type")
    s.update({"intent": intent_type, "entity": entity, "attribute": attribute})
    logging.info(f"Intent: entity={entity!r} attribute={attribute!r} type={intent_type!r}")

    # --- Ask rather than guess -------------------------------------------
    # Only where guessing is genuinely worse than asking: the user wants
    # something produced or recommended and there is no subject anywhere — not
    # in the intent, not a URL, not a capitalised name, and nothing on topic in
    # the corpus. Answering that would be a generic checklist dressed up as
    # advice. Deliberately rare: a clarifying question the user could have been
    # spared reads as evasion, so with any subject in hand we answer and state
    # the assumption instead.
    ask = clarifying_question(query, intent_type, entity,
                              has_context=bool(candidates) and top_sim >= config.BEST_SCORE_WEAK)
    if ask:
        logging.info("Asking a clarifying question instead of guessing.")
        s.update({"route": "clarify", "elapsed": time.time() - t_start})
        yield ask
        return

    # --- Knowledge graph -------------------------------------------------
    kg_doc, kg_direct = None, None
    try:
        kg_doc, kg_direct = build_kg_context_for_query(
            query=query, entity=entity, attribute=attribute, max_hops=2
        )
    except Exception as e:
        logging.debug(f"[KG] context build failed: {e}")

    if kg_direct and intent_type == "attribute_lookup":
        logging.info("[KG] Direct attribute answer.")
        # The graph stores the page each triple came from, and that URL ends up
        # in the answer text. Yielding it raw bypassed _sanitize_citations
        # entirely, so this path emitted a citation while recording ZERO
        # sources — the answer looked sourced and the UI showed nothing to
        # check it against. Caught by the eval. Every path that can emit a URL
        # must go through the sanitizer and must declare its sources.
        kg_sources = _kg_sources(kg_doc, kg_direct)
        s.update({"route": "knowledge-graph", "sources": kg_sources,
                  "pages_read": len(kg_sources), "elapsed": time.time() - t_start})
        cleaned = "".join(_sanitize_citations(iter([kg_direct]),
                                              allowed_urls=kg_sources))
        cache_set_answer(query, cleaned)
        yield cleaned
        return

    # --- Routing ---------------------------------------------------------
    lexical_max = 0.0
    if candidates:
        try:
            texts = [d.page_content or "" for d in candidates[:config.TOP_LEXICAL_DOCS]]
            lex = _lexical_score(query, texts)
            lexical_max = float(np.max(lex)) if lex.size else 0.0
        except Exception as e:
            logging.debug(f"Lexical check failed: {e}")

    is_lexically_weak = bool(candidates) and lexical_max < config.LEXICAL_THRESHOLD
    needs_fresh = intent_type in REALTIME_INTENTS or intent.get("requires_realtime")
    local_is_weak = top_sim < config.BEST_SCORE_WEAK

    go_web = local_is_weak or is_lexically_weak or needs_fresh
    logging.info(
        f"Routing: top_sim={top_sim:.3f} lex={lexical_max:.3f} "
        f"weak={local_is_weak} lex_weak={is_lexically_weak} fresh={needs_fresh} -> "
        f"{'WEB' if go_web else 'LOCAL'}"
    )

    answer_parts: List[str] = []

    def _run_web(reason: str):
        """
        The live-web branch, as a generator so the local path can fall through
        to it when its own retrieval turns out to be off topic.
        """
        s["route"] = "web"
        yield f"*Searching the web — {reason}.*\n\n"
        # Queue the topic so the offline indexer can back-fill the local KB and
        # the same question is answered locally next time.
        _enqueue_for_indexing(_build_search_query(query, intent))
        yield from web_answer(query, intent, q_emb, stats=s)

    if go_web:
        reason = ("no strong local match" if local_is_weak else
                  "local matches were off-topic" if is_lexically_weak else
                  "this needs current information")
        try:
            for piece in _run_web(reason):
                answer_parts.append(piece)
                yield piece
        except Exception as e:
            logging.exception(f"Web path failed: {e}")
            yield "Something went wrong during the web search. Please try again."
            return

        s["elapsed"] = time.time() - t_start
        _maybe_cache(query, answer_parts)
        return

    # --- Local answer ----------------------------------------------------
    s["route"] = "local"
    logging.info("Answering from local knowledge base.")
    try:
        cand_embs = embed_texts([d.page_content for d in candidates])
    except Exception as e:
        logging.debug(f"Candidate embedding failed: {e}")
        cand_embs = None

    if top_sim > config.HIGH_CONFIDENCE_THRESHOLD and intent_type == "attribute_lookup" and not is_lexically_weak:
        logging.info(f"High-confidence shortcut (top_sim={top_sim:.3f}); skipping rerank.")
        context = candidates[:config.MAX_CONTEXT_CHUNKS]
    else:
        try:
            selected = mmr_select(query, q_emb, candidates, cand_embs=cand_embs)
            context = combined_rerank(query, q_emb, selected,
                                      use_cross_encoder=USE_CROSS_ENCODER)[:config.MAX_CONTEXT_CHUNKS]
        except Exception as e:
            logging.warning(f"Rerank failed: {e}")
            context = candidates[:config.MAX_CONTEXT_CHUNKS]

    context = _dedupe_docs(context)

    # The local corpus matched numerically but may still be about something else
    # entirely. When it is, the WEB is the next place to look — falling straight
    # through to unsourced general knowledge skips the one source that actually
    # has the answer. Observed: asked to plan a campaign for "Zyntrix 400 of Mega
    # We Care", local retrieval scored 0.648, the gate correctly rejected it, and
    # the assistant invented the product rather than searching for it — while the
    # manufacturer's own product page was the first hit for "Zyntrix 400 Vitalis Health".
    if not context or not _context_is_relevant(query, context, q_emb,
                                               intent_type=intent_type):
        logging.info("Local context is off topic; searching the web instead.")
        try:
            for piece in _run_web("nothing on topic in the knowledge base"):
                answer_parts.append(piece)
                yield piece
        except Exception as e:
            logging.exception(f"Web fallback failed: {e}")
            yield "Something went wrong during the web search. Please try again."
            return
        s["elapsed"] = time.time() - t_start
        _maybe_cache(query, answer_parts)
        return

    s["sources"] = _unique_sources(context)
    s["pages_read"] = len(s["sources"])

    if kg_doc is not None:
        logging.info("[KG] Augmenting local context with graph facts.")
        context = [kg_doc] + context

    if intent_type == "attribute_lookup" and entity and attribute:
        extraction = None
        try:
            extraction = _llm_extractor_pass(query, entity, attribute, context)
        except Exception as e:
            logging.warning(f"Local extractor pass failed: {e}")
        if extraction and extraction.get("found"):
            logging.info("Local extractor pass succeeded.")
            for piece in synthesize_smart_fact_answer(query, attribute, extraction, is_local=True):
                answer_parts.append(piece)
                yield piece
            s["elapsed"] = time.time() - t_start
            _maybe_cache(query, answer_parts)
            return
        logging.info("Local extractor found nothing; falling back to synthesis.")

    try:
        for piece in _synthesize(query, context, intent_type=intent_type,
                                 is_local=True, q_emb=q_emb, stats=s):
            answer_parts.append(piece)
            yield piece
        s["elapsed"] = time.time() - t_start
        _maybe_cache(query, answer_parts)
    except Exception as e:
        logging.exception(f"Local synthesis failed: {e}")
        yield "An error occurred while generating the answer."


_FAILURE_MARKERS = (
    "could not find", "could not read", "did not find", "went wrong",
    "an error occurred", "ran into an error", "search failed",
    # Both numbers, and the other shapes a "no answer here" reply takes. The
    # singular alone was listed, so "the provided sources do NOT contain any
    # specific UI design principles" was cached for 24h as though it were a
    # real answer — and then served instantly on every repeat of the question,
    # hiding the underlying retrieval bug behind a fast, confident non-answer.
    "does not contain", "do not contain", "don't contain", "doesn't contain",
    "not contain any", "no specific", "not listed in", "not mentioned in",
    "not found in the", "not detailed in", "no information about",
    "not configured", "please try again",
    # Quota refusals are transient by definition. Caching one for 24h would keep
    # serving "daily limit reached" long after the limit had reset. Keep these in
    # step with llm.quota_message — test_quota_messages_stay_out_of_the_answer_cache
    # fails if the wording drifts out of range, which it already did once.
    "usage limit reached", "too many requests", "temporarily unavailable",
    "daily allowance", "every available model",
)


def intent_for_site(query: str, convo_history) -> dict:
    """Intent for a site question, degrading to a safe default if parsing fails."""
    try:
        return detect_intent_full(query, convo_history=convo_history)
    except Exception as e:
        logging.warning(f"Intent detection failed: {e}")
        return {"entity": None, "attribute": None, "intent_type": "open_question",
                "topic": None, "requires_realtime": False, "search_query": query}


def _maybe_cache(query: str, parts: List[str]) -> None:
    """Cache only substantive answers — never errors, apologies or empty output."""
    answer = "".join(parts).strip()
    if len(answer) < 80:
        logging.debug("Not caching: answer too short.")
        return
    head = answer[:300].lower()
    if any(marker in head for marker in _FAILURE_MARKERS):
        logging.debug("Not caching: answer looks like a failure message.")
        return
    cache_set_answer(query, answer)
    logging.info("Cached answer.")
