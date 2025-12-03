# utils.py
"""
Shared helper functions (async-first, ScrapingBee fallback, clean HTML, embedding helpers, lexical scoring,
and universal intent engine). Designed to be a drop-in replacement for previous utils.py with
an async-first fetch strategy and a sync wrapper for backward compatibility.
"""

from __future__ import annotations

import re
import os
import time
import json as _json
import logging
import threading
import asyncio
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import httpx
import requests
import trafilatura
from urllib.parse import quote_plus, urlparse
from bs4 import BeautifulSoup

# Playwright for robust dynamic fetches (async)
from playwright.async_api import async_playwright

# sklearn used for lexical scoring fallback
from sklearn.feature_extraction.text import TfidfVectorizer

# local imports (adjust paths/names to your project)
import config
from factory import (
    get_spacy_model,
    embeddings,
    EMBEDDING_DIM,
    reranker,
    llm_client,
    LLM_MODEL_NAME,
)

# -------------------------
# module-level state & constants
# -------------------------
_indexed_urls = set()
_indexed_urls_lock = threading.Lock()

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
}

# -------------------------
# small helpers
# -------------------------
def _retry(func=None, *, tries: int = 3, delay: float = 1.0, backoff: float = 2.0, allowed_exceptions=(Exception,)):
    """Simple retry decorator (synchronous)."""
    def decorator(f):
        def wrapped(*args, **kwargs):
            _tries = tries
            _delay = delay
            last_exc = None
            while _tries > 0:
                try:
                    return f(*args, **kwargs)
                except allowed_exceptions as e:
                    last_exc = e
                    _tries -= 1
                    if _tries <= 0:
                        break
                    time.sleep(_delay)
                    _delay *= backoff
            raise last_exc
        return wrapped
    if func:
        return decorator(func)
    return decorator

# -------------------------
# Google Custom Search helpers (sync + async)
# -------------------------
def google_search_sync(query: str, max_results: int = 10) -> List[dict]:
    if not getattr(config, "GOOGLE_API_KEY", None) or not getattr(config, "CUSTOM_GOOGLE_CX", None):
        raise RuntimeError("Google API key / CX not configured")

    base = "https://www.googleapis.com/customsearch/v1"
    params = {
        "q": query,
        "key": config.GOOGLE_API_KEY,
        "cx": config.CUSTOM_GOOGLE_CX,
        "num": min(max_results, 10),
    }
    try:
        with httpx.Client(timeout=10.0, headers=HEADERS, follow_redirects=True) as client:
            resp = client.get(base, params=params)
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logging.warning(f"google_search_sync failed: {e}")
        return []

    out = []
    for item in data.get("items", []):
        link = item.get("link")
        snippet = item.get("snippet")
        title = item.get("title") or ""
        display_link = item.get("displayLink") or ""
        if link and (snippet or title):
            out.append({"url": link, "snippet": snippet or "", "title": title, "display_link": display_link})
    return out


async def google_search_async(query: str, max_results: int = 10) -> List[dict]:
    if not getattr(config, "GOOGLE_API_KEY", None) or not getattr(config, "CUSTOM_GOOGLE_CX", None):
        raise RuntimeError("Google API key / CX not configured")

    base = "https://www.googleapis.com/customsearch/v1"
    params = {
        "q": query,
        "cx": config.CUSTOM_GOOGLE_CX,
        "key": config.GOOGLE_API_KEY,
        "num": min(max_results, 10),
    }

    attempts = 3
    delay = 1.0
    last_exc = None
    while attempts > 0:
        try:
            async with httpx.AsyncClient(timeout=15.0, headers=HEADERS, follow_redirects=True) as client:
                resp = await client.get(base, params=params)
                resp.raise_for_status()
                data = resp.json()
            out = []
            for item in data.get("items", []):
                link = item.get("link")
                snippet = item.get("snippet")
                title = item.get("title") or ""
                display_link = item.get("displayLink") or ""
                if link and (snippet or title):
                    out.append({"url": link, "snippet": snippet or "", "title": title, "display_link": display_link})
            return out
        except Exception as e:
            last_exc = e
            attempts -= 1
            if attempts <= 0:
                logging.warning(f"google_search_async failed after retries: {e}")
                raise
            await asyncio.sleep(delay)
            delay *= 2.0

# -------------------------
# ScrapingBee helper (sync)
# -------------------------
def fetch_via_scrapingbee_sync(url: str, api_key: Optional[str] = None, render_js: bool = True, timeout: int = 30) -> str:
    key = api_key or getattr(config, "SCRAPINGBEE_API_KEY", None) or os.getenv("SCRAPINGBEE_API_KEY")
    if not key:
        raise RuntimeError("SCRAPINGBEE_API_KEY not set (env or config.SCRAPINGBEE_API_KEY).")
    base = "https://app.scrapingbee.com/api/v1/"
    params = {"api_key": key, "url": url, "render_js": "true" if render_js else "false"}
    headers = {"User-Agent": HEADERS.get("User-Agent"), "Accept": "text/html,application/xhtml+xml"}
    resp = requests.get(base, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text or ""

# -------------------------
# Async-fast fetch (httpx) with ScrapingBee fallback via thread
# -------------------------
async def fetch_page_fast_async(url: str) -> Tuple[str, str]:
    """
    Fast async fetch using httpx. If blocked or content too small, falls back to ScrapingBee
    executed in a thread to avoid blocking the event loop.
    Returns (url, cleaned_html_text) or (url, "") on failure.
    """
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS, follow_redirects=True) as client:
            r = await client.get(url)
            if r.status_code == 200:
                html = r.text or ""
                if html and len(html) > 800:
                    cleaned = clean_html(html)
                    if cleaned and len(cleaned) > 80:
                        return url, cleaned
            # If blocked/403 or small content, fall through to scrapingbee fallback
    except Exception as e:
        logging.debug(f"fetch_page_fast_async primary httpx failed for {url}: {e}")

    # If we get here, either non-200 or content too small — try ScrapingBee fallback in thread
    scrapingbee_key = getattr(config, "SCRAPINGBEE_API_KEY", None) or os.getenv("SCRAPINGBEE_API_KEY")
    if not scrapingbee_key:
        return url, ""

    loop = asyncio.get_event_loop()
    def _sb_sync():
        try:
            return fetch_via_scrapingbee_sync(url, api_key=scrapingbee_key, render_js=True, timeout=20) or ""
        except Exception:
            return ""

    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            sb_html = await loop.run_in_executor(ex, _sb_sync)
        if sb_html:
            cleaned = clean_html(sb_html)
            if cleaned and len(cleaned) > 80:
                return url, cleaned
            # as a last resort return visible text from bs4
            soup = BeautifulSoup(sb_html, "html.parser")
            for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form", "input"]):
                tag.extract()
            visible = " ".join(soup.get_text(separator=" ").split())
            if visible and len(visible) > 200:
                return url, visible
    except Exception as e:
        logging.debug(f"ScrapingBee fallback failed for {url}: {e}")

    return url, ""

# -------------------------
# Playwright robust async + sync wrapper
# -------------------------
async def fetch_page_robust_async(url: str) -> Tuple[str, str]:
    """
    Playwright-based robust fetch (async). Returns (url, cleaned_text) or (url, "").
    This disables heavy resources and tries to wait for content.
    """
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
            context = await browser.new_context(user_agent=HEADERS["User-Agent"])
            page = await context.new_page()
            # block heavy resources
            async def route_cb(route, request):
                if request.resource_type in ("image", "stylesheet", "media", "font", "script", "manifest"):
                    await route.abort()
                else:
                    await route.continue_()
            await page.route("**/*", route_cb)
            # navigate
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            # try to wait for typical selectors (non-fatal)
            try:
                await page.wait_for_selector("main, article, p, h1, h2", timeout=8000)
            except Exception:
                pass
            html = await page.content()
            await browser.close()
            if not html:
                return url, ""
            cleaned = clean_html(html)
            return url, cleaned or ""
    except Exception as e:
        logging.debug(f"fetch_page_robust_async failed for {url}: {e}")
        return url, ""

def fetch_page_robust_sync(url: str) -> Tuple[str, str]:
    """
    Sync wrapper for fetch_page_robust_async — safe to call from sync code or processes.
    """
    try:
        return asyncio.run(fetch_page_robust_async(url))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(fetch_page_robust_async(url))
        finally:
            try:
                loop.close()
            except Exception:
                pass

# -------------------------
# Sync wrapper (backwards compatibility)
# -------------------------
def fetch_page_sync(url: str, verify: bool = True, timeout: int = 12) -> Tuple[str, str]:
    """
    Synchronous wrapper that prefers async-fast path, then Playwright robust, then ScrapingBee fallback.
    Returns (url, cleaned_text) where cleaned_text == "" on failure.
    Use fetch_page_fast_async directly in async contexts for better throughput.
    """
    last_exc = None

    # 1) Try async fast path on a fresh event loop
    try:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            url_ret, html = loop.run_until_complete(fetch_page_fast_async(url))
        finally:
            try:
                loop.close()
            except Exception:
                pass
        if html:
            return url_ret, html
    except Exception as e:
        last_exc = e
        logging.debug(f"fetch_page_sync: fast_async failed: {e}")

    # 2) Try robust playwright sync
    try:
        url_ret, html = fetch_page_robust_sync(url)
        if html:
            return url_ret, html
    except Exception as e:
        last_exc = e
        logging.debug(f"fetch_page_sync: robust_sync failed: {e}")

    # 3) Final fallback directly call ScrapingBee sync (defensive)
    scrapingbee_key = getattr(config, "SCRAPINGBEE_API_KEY", None) or os.getenv("SCRAPINGBEE_API_KEY")
    if scrapingbee_key:
        try:
            sb_html = fetch_via_scrapingbee_sync(url, api_key=scrapingbee_key, render_js=True, timeout=max(20, timeout))
            if sb_html:
                cleaned = clean_html(sb_html)
                if cleaned:
                    return url, cleaned
                # fallback to visible text
                soup = BeautifulSoup(sb_html, "html.parser")
                for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form", "input"]):
                    tag.extract()
                visible = " ".join(soup.get_text(separator=" ").split())
                if visible:
                    return url, visible
        except Exception as e:
            last_exc = e
            logging.debug(f"fetch_page_sync: scrapingbee final fallback failed: {e}")

    logging.warning(f"fetch_page_sync failed for {url}; last_exc={repr(last_exc)[:200]}")
    return url, ""

# Backwards compatibility: export old fetch_page name
fetch_page = fetch_page_sync

# -------------------------
# clean_html and extraction
# -------------------------
def clean_html(html: str) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        try:
            tag.decompose()
        except Exception:
            pass
    main = soup.find("main") or soup.find("article") or soup.body or soup
    if main is None:
        return ""
    texts: List[str] = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "section", "article"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        lower = text.lower()
        if len(text.split()) < 3 and getattr(config, "NUMBER_REGEX", None) and config.NUMBER_REGEX.search(text):
            texts.append(text)
            continue
        if len(text.split()) < 5:
            continue
        if any(bad in lower for bad in ["cookie", "subscribe", "terms", "privacy", "advertisement", "careers"]):
            continue
        texts.append(text)
    return "\n\n".join(texts)

# -------------------------
# Embedding helpers
# -------------------------
def embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, EMBEDDING_DIM))
    emb = embeddings.embed_documents(texts)
    arr = np.array(emb)
    if arr.ndim == 1:
        arr = np.atleast_2d(arr)
    return arr

def embed_query_text(query: str) -> np.ndarray:
    emb = embeddings.embed_query(query)
    arr = np.array(emb)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    else:
        arr = np.atleast_2d(arr)
    return arr

def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a is None or b is None:
        return np.zeros((0, 0))
    if a.size == 0 or b.size == 0:
        m = 0 if a.size == 0 else a.shape[0]
        n = 0 if b.size == 0 else b.shape[0]
        return np.zeros((m, n))
    a_norms = np.linalg.norm(a, axis=1, keepdims=True)
    b_norms = np.linalg.norm(b, axis=1, keepdims=True)
    a_norms[a_norms == 0] = 1.0
    b_norms[b_norms == 0] = 1.0
    a_unit = a / a_norms
    b_unit = b / b_norms
    return np.dot(a_unit, b_unit.T)

# -------------------------
# Lexical / hybrid scoring
# -------------------------
def _lexical_score(query: str, texts: List[str]) -> np.ndarray:
    try:
        if not texts or not query:
            return np.zeros((len(texts),), dtype=float)
        vec = TfidfVectorizer(stop_words="english", max_features=4096)
        docs = texts + [query]
        X = vec.fit_transform(docs)
        if X.shape[0] <= 1:
            return np.zeros((len(texts),), dtype=float)
        q_vec = X[-1]
        doc_vecs = X[:-1]
        sims = (doc_vecs @ q_vec.T).toarray().reshape(-1)
        doc_norms = np.sqrt(doc_vecs.multiply(doc_vecs).sum(axis=1)).A1 + 1e-9
        q_norm = np.sqrt(q_vec.multiply(q_vec).sum()) + 1e-9
        sims = sims / (doc_norms * q_norm)
        sims = np.nan_to_num(sims)
        return sims
    except Exception as e:
        logging.debug(f"_lexical_score fallback: {e}")
        q_tokens = set([t for t in query.lower().split() if len(t) > 2])
        scores = []
        for t in texts:
            toks = set([x for x in t.lower().split() if len(x) > 2])
            if not toks:
                scores.append(0.0)
            else:
                inter = q_tokens.intersection(toks)
                denom = max(1, len(q_tokens.union(toks)))
                scores.append(len(inter) / denom)
        return np.array(scores, dtype=float)

def hybrid_snippet_score(query: str, query_emb: np.ndarray, snippets: List[str]) -> List[tuple]:
    if not snippets:
        return []
    try:
        emb_snips = embed_texts(snippets)
        sem_sims = cosine_sim(query_emb, emb_snips).reshape(-1)
    except Exception:
        sem_sims = np.zeros(len(snippets))

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform([query] + snippets)
        lex_sims = (tfidf[0] @ tfidf[1:].T).toarray().reshape(-1)
    except Exception:
        lex_sims = np.zeros(len(snippets))

    quality_scores = []
    for snip in snippets:
        length_score = min(len(snip) / 200, 1.0)
        garbage_penalty = 1.0
        if len(re.findall(r"http|www|\.com", snip.lower())) > 0:
            garbage_penalty *= 0.5
        if len(re.findall(r"\d", snip)) > len(snip) * 0.3:
            garbage_penalty *= 0.7
        quality_scores.append(length_score * garbage_penalty)
    quality_scores = np.array(quality_scores)

    def norm(x):
        if len(x) == 0:
            return x
        mn, mx = np.min(x), np.max(x)
        if mx - mn < 1e-8:
            return np.zeros_like(x)
        return (x - mn) / (mx - mn)

    sem_norm = norm(sem_sims)
    lex_norm = norm(lex_sims)
    qual_norm = norm(quality_scores)
    final_scores = (0.55 * sem_norm) + (0.30 * lex_norm) + (0.15 * qual_norm)

    ranking = list(enumerate(final_scores))
    ranking.sort(key=lambda x: x[1], reverse=True)
    return ranking

# -------------------------
# Intent parsing (spaCy + LLM)
# -------------------------
def parse_query_with_spacy_safe(query: str):
    nlp = get_spacy_model()
    if not nlp:
        return None, None, None, 0.0
    try:
        doc = nlp(query)
        ents = [ent for ent in doc.ents if ent.label_ in ("PERSON", "ORG", "GPE", "PRODUCT", "NORP", "WORK_OF_ART")]
        entity = ents[0].text if ents else None
        attr = None
        intent = None
        q_low = query.lower().strip()

        if re.search(r"(how old|age of|what.*age|born|date of birth|dob|birthday|\bage\b\??$)", q_low):
            attr = "age"
            intent = "attribute_lookup"

        if not attr:
            root = [t for t in doc if t.dep_ == "ROOT"]
            if root:
                root = root[0]
                for child in root.children:
                    if child.dep_ in ("dobj", "pobj", "attr", "acomp", "compound", "nsubjpass"):
                        cand = " ".join([tok.text for tok in child.subtree]).strip()
                        if len(cand) <= 40 and cand.lower() != (entity or "").lower():
                            attr = cand
                            intent = "attribute_lookup"
                            break
            if not attr:
                for nc in doc.noun_chunks:
                    txt = nc.text.strip()
                    if entity and txt.lower() in (entity.lower() or ""):
                        continue
                    if len(txt.split()) <= 4:
                        attr = txt
                        intent = "attribute_lookup"
                        break

        conf = 0.0
        if entity and attr:
            conf = 0.95
        elif entity and not attr:
            conf = 0.6
        elif attr and not entity:
            conf = 0.5
        return entity, attr, intent, conf
    except Exception as e:
        logging.debug(f"spaCy parse failed: {e}")
        return None, None, None, 0.0

def _safe_extract_json(text: str) -> dict:
    if not text:
        return {}
    m = re.search(r"\{[\s\S]*\}", text)
    json_text = m.group(0) if m else text
    for _ in range(3):
        try:
            return _json.loads(json_text)
        except Exception:
            idx = json_text.rfind("}")
            if idx == -1:
                break
            json_text = json_text[:idx+1]
    logging.debug("LLM JSON extraction failed; returning empty dict.")
    return {}

def universal_intent_parse_llm(query: str, convo_history=None) -> Optional[dict]:
    if not llm_client:
        logging.warning("No LLM client available for universal intent parsing.")
        return None

    history_str = ""
    if convo_history:
        history_str = "\n".join(convo_history[-5:])

    system_prompt = """
You are an advanced semantic intent extraction engine.
You MUST output ONLY a JSON object with the shape:
{
  "entity": str | null,
  "attribute": str | null,
  "intent_type": one of [...],
  "topic": str | null,
  "requires_realtime": bool,
  "requires_web_search": bool
}
(Only output the JSON)
"""

    user_prompt = f"User question:\n\"\"\"{query}\"\"\"\n\nRecent conversation:\n\"\"\"{history_str}\"\"\""

    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.0,
            max_tokens=300,
        )
        text = completion.choices[0].message.content.strip()
        parsed = _safe_extract_json(text)
        if not parsed:
            return None
        return parsed
    except Exception as e:
        logging.warning(f"Universal intent LLM parse failed: {e}")
        return None

def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    spa_ent, spa_attr, spa_intent, spa_conf = parse_query_with_spacy_safe(query)
    parsed = universal_intent_parse_llm(query, convo_history=convo_history)
    if parsed:
        ent = parsed.get("entity") or spa_ent
        attr = parsed.get("attribute") or spa_attr
        intent_type = parsed.get("intent_type") or spa_intent or "open_question"
        logging.debug(f"Universal intent parsed: {parsed}")
        return ent, attr, intent_type
    if spa_conf >= 0.6 and spa_intent:
        logging.debug(f"spaCy-only intent (conf={spa_conf:.2f})")
        return spa_ent, spa_attr, spa_intent
    logging.debug("Defaulting to open_question")
    return spa_ent, spa_attr, "open_question"

# -------------------------
# convenience exports
# -------------------------
__all__ = [
    "google_search_sync", "google_search_async",
    "fetch_via_scrapingbee_sync",
    "fetch_page_fast_async", "fetch_page_robust_async", "fetch_page_robust_sync",
    "fetch_page_sync", "fetch_page",
    "clean_html", "embed_texts", "embed_query_text", "cosine_sim",
    "hybrid_snippet_score", "_lexical_score",
    "parse_query_with_spacy_safe", "detect_intent_dynamic", "universal_intent_parse_llm",
]
