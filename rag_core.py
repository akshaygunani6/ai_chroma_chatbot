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
    chroma, reranker, llm_client,
    USE_CROSS_ENCODER, LLM_MODEL_NAME
)

from utils import (
    embed_query_text, embed_texts, cosine_sim, _lexical_score,
    detect_intent_full, google_search_sync, detect_country,
    fetch_pages_parallel, distance_to_similarity,
)
import config
import prompts
from scoring import normalize_scores as _normalize
from cache import (cache_get_answer, cache_set_answer, cache_get_url, cache_set_url,
                   record_domain_result, domain_reliability)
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


def _create(messages: List[Dict], temperature: float, max_tokens: int,
            stream: bool = False, json_mode: bool = False):
    """
    Call the LLM, degrading gracefully when optional params are unsupported.

    `reasoning_effort` and `response_format` are both rejected by some
    providers/models, so each is attempted and dropped on failure rather than
    being allowed to fail the request.
    """
    base = dict(model=LLM_MODEL_NAME, messages=messages,
                temperature=temperature, max_tokens=max_tokens, stream=stream)
    if json_mode:
        base["response_format"] = {"type": "json_object"}

    if config.LLM_REASONING_EFFORT:
        try:
            return llm_client.chat.completions.create(
                **base, reasoning_effort=config.LLM_REASONING_EFFORT
            )
        except Exception as e:
            logging.debug(f"reasoning_effort unsupported ({e}); retrying without it.")
    try:
        return llm_client.chat.completions.create(**base)
    except Exception as e:
        if json_mode:
            logging.debug(f"JSON mode unsupported ({e}); retrying without it.")
            base.pop("response_format", None)
            return llm_client.chat.completions.create(**base)
        raise


def _chat(messages: List[Dict], temperature: float, max_tokens: int, json_mode: bool = False):
    """Non-streaming completion."""
    return _create(messages, temperature, max_tokens, stream=False, json_mode=json_mode)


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


def _build_context_block(docs: List[Document], budget: Optional[int] = None) -> Tuple[str, List[str]]:
    """
    Render chunks into a source-attributed context block within the character
    budget, and return (block, ordered_unique_sources).
    """
    limit = budget if budget is not None else config.MAX_CONTEXT_CHARS
    lines = []
    sources: List[str] = []
    used = 0
    for d in docs:
        src = (d.metadata or {}).get("source") or "unknown"
        text = (d.page_content or "").strip()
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
    for i, r in enumerate(raw_results):
        host = _domain_of(r.get("url") or "")
        if any(host == d or host.endswith("." + d) for d in config.TRUSTED_DOMAINS):
            trust[i] = 1.0
        elif host.endswith(".gov") or ".gov." in host or host.endswith(".edu"):
            trust[i] = 1.0

    final = (0.40 * rank_prior + 0.26 * _normalize(lex) + 0.22 * _normalize(ent)
             + config.TRUSTED_BOOST * trust - penalty)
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

    buf = ""          # text held back inside an open bracket, including the bracket
    closing = None    # the closing char we are waiting for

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
            yield "".join(out)

    if buf:
        yield buf


def _context_is_relevant(query: str, docs: List[Document],
                         q_emb: Optional[np.ndarray] = None) -> bool:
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
        relevant = best >= config.CE_RELEVANCE_MIN
        logging.info(f"Context relevance (cross-encoder best) = {best:.2f} "
                     f"[threshold {config.CE_RELEVANCE_MIN}] -> "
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
        {"role": "system", "content": prompts.general_knowledge_prompt(
            query, datetime.now().strftime("%B %d, %Y"), intent_type)},
        {"role": "user", "content": query},
    ]
    produced = False
    # allowed_urls=[] strips every citation: there are no sources to cite.
    for piece in _sanitize_citations(
        _stream_answer(messages, temperature=0.3,
                       max_tokens=min(prompts.max_tokens_for(intent_type),
                                      config.LLM_MAX_TOKENS_DETAILED)),
        allowed_urls=[],
    ):
        produced = True
        yield piece
    if not produced:
        yield "I could not find relevant sources for this question, and could not answer it directly."


def _synthesize(query: str, context: List[Document], intent_type: str = "open_question",
                is_local: bool = False, realtime: bool = False,
                q_emb: Optional[np.ndarray] = None,
                stats: Optional[Dict] = None) -> Generator[str, None, None]:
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
    if not _context_is_relevant(query, context, q_emb):
        _fall_back_to_general_knowledge()
        yield from _answer_from_general_knowledge(query, intent_type)
        return

    max_tokens = min(prompts.max_tokens_for(intent_type), config.LLM_MAX_TOKENS_DETAILED)
    budget = _context_char_budget(max_tokens)
    context_block, sources = _build_context_block(context, budget=budget)
    logging.info(f"Context: {len(context_block)} chars (budget {budget}), "
                 f"{len(sources)} sources, intent={intent_type}, max_tokens={max_tokens}")
    if not context_block.strip():
        yield "I could not find information to answer this question."
        return

    system = prompts.answer_system_prompt(
        intent_type=intent_type,
        today=datetime.now().strftime("%B %d, %Y"),
        is_local=is_local,
        has_sources=bool(sources),
        realtime=realtime,
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompts.answer_user_prompt(query, context_block)},
    ]

    # Terse factual shapes benefit from near-zero temperature; structured
    # explanatory shapes read better with a little room.
    terse = intent_type in ("attribute_lookup", "fact_lookup")

    try:
        produced = False
        stream = _stream_answer(messages, temperature=0.05 if terse else 0.2,
                                max_tokens=max_tokens)
        for piece in _sanitize_citations(stream, allowed_urls=sources):
            produced = True
            yield piece
        if not produced:
            yield ("I retrieved relevant pages but could not turn them into an answer. "
                   "Please try rephrasing the question.")
            return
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
        for piece in _sanitize_citations(stream, allowed_urls=allowed):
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
    candidate = intent.get("search_query")
    if isinstance(candidate, str) and candidate.strip():
        return candidate.strip()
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


def _fetch_and_chunk(results: List[Dict]) -> Tuple[List[Document], List[Dict]]:
    """
    Read the top-ranked result pages and split them into chunks.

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
    first = results[:config.WEB_FETCH_TOP_N]
    pages = _read_batch(first)
    attempted = list(first)

    if len(pages) < config.WEB_MIN_PAGES and len(results) > config.WEB_FETCH_TOP_N:
        overflow = results[config.WEB_FETCH_TOP_N:config.WEB_FETCH_TOP_N + config.WEB_FETCH_TOP_N]
        if overflow:
            logging.info(f"[WEB] Only {len(pages)} readable page(s); trying "
                         f"{len(overflow)} more search result(s).")
            pages += _read_batch(overflow)
            attempted += overflow

    got = {u for u, _ in pages}
    failed = [r for r in attempted if r.get("url") not in got]

    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks: List[Document] = []
    for url, text in pages:
        doc = Document(page_content=text, metadata={"source": url, "domain": urlparse(url).netloc})
        chunks.extend(splitter.split_documents([doc]))

    logging.info(f"[WEB] Read {len(pages)}/{len(attempted)} pages -> {len(chunks)} chunks.")
    return chunks, failed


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
        raw_results = google_search_sync(search_q, max_results=config.WEB_SEARCH_RESULTS,
                                         country=country, date_restrict=date_restrict)
        # A freshness filter can over-restrict; fall back to an unfiltered search
        # rather than reporting that nothing exists.
        if not raw_results and date_restrict:
            logging.info("[WEB] Date-restricted search returned nothing; retrying without it.")
            raw_results = google_search_sync(search_q, max_results=config.WEB_SEARCH_RESULTS,
                                             country=country)
    except Exception as e:
        logging.error(f"Google search failed: {e}")
        yield "The live web search failed, so I could not look this up. Please try again."
        return

    if not raw_results:
        yield f"I searched the web for '{search_q}' but did not find any usable results."
        return

    # Rank the whole result set, not just the first batch: _fetch_and_chunk may
    # need a second wave when the top pages block automated access.
    ranked = _rerank_search_results(search_q, intent.get("entity"), raw_results,
                                    top_k=config.WEB_SEARCH_RESULTS)
    if not ranked:
        ranked = raw_results[:config.WEB_FETCH_TOP_N]

    chunks, failed = _fetch_and_chunk(ranked)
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
    except Exception as e:
        logging.warning(f"Chunk rerank failed: {e}")
        ranked_chunks = chunks
    context = ranked_chunks[:config.MAX_CONTEXT_CHUNKS]
    if stats is not None:
        stats["sources"] = _unique_sources(context)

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

    cached = cache_get_answer(query)
    if cached:
        logging.info("Cache hit.")
        s.update({"route": "cache", "cached": True, "elapsed": time.time() - t_start})
        yield cached
        return

    try:
        q_emb = embed_query_text(query)
    except Exception as e:
        logging.error(f"Failed to embed query: {e}")
        yield "There was an error processing your question."
        return

    # --- Verified answer memory -----------------------------------------
    # An answer a human approved for an equivalent question beats anything we
    # can re-derive, and costs nothing. Checked before retrieval, intent
    # detection or any API call.
    try:
        curated = feedback.find_curated_answer(q_emb)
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

    # --- Local retrieval -------------------------------------------------
    candidates: List[Document] = []
    sims: List[float] = []
    try:
        results = chroma.similarity_search_by_vector_with_relevance_scores(
            q_emb[0].tolist(), k=config.LOCAL_RETRIEVAL_K
        )
        candidates = [doc for doc, _ in results]
        # Chroma gives squared-L2 distances; convert before any threshold check.
        sims = [distance_to_similarity(score) for _, score in results]
    except Exception as e:
        logging.warning(f"Local retrieval failed: {e}")

    top_sim = max(sims) if sims else 0.0
    s["top_sim"] = round(float(top_sim), 3)
    logging.info(f"Local top similarity = {top_sim:.3f} over {len(candidates)} candidates")

    # --- Intent ----------------------------------------------------------
    try:
        intent = detect_intent_full(query, convo_history=convo_history)
    except Exception as e:
        logging.warning(f"Intent detection failed: {e}")
        intent = {"entity": None, "attribute": None, "intent_type": "open_question",
                  "topic": None, "requires_realtime": False, "search_query": query}
    entity, attribute = intent.get("entity"), intent.get("attribute")
    intent_type = intent.get("intent_type")
    s.update({"intent": intent_type, "entity": entity, "attribute": attribute})
    logging.info(f"Intent: entity={entity!r} attribute={attribute!r} type={intent_type!r}")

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
        s.update({"route": "knowledge-graph", "elapsed": time.time() - t_start})
        cache_set_answer(query, kg_direct)
        yield kg_direct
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

    if go_web:
        s["route"] = "web"
        reason = ("no strong local match" if local_is_weak else
                  "local matches were off-topic" if is_lexically_weak else
                  "this needs current information")
        yield f"*Searching the web — {reason}.*\n\n"

        # Queue the query so the offline indexer can back-fill the local KB.
        try:
            with open(config.INDEXING_QUEUE_FILE, "a", encoding="utf-8") as f:
                f.write(f"{intent.get('search_query') or query}\n")
        except Exception as e:
            logging.debug(f"Failed to enqueue for indexing: {e}")

        try:
            for piece in web_answer(query, intent, q_emb, stats=s):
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
    if not context:
        yield "My knowledge base does not contain information on this."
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
    "does not contain", "not configured", "please try again",
)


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
