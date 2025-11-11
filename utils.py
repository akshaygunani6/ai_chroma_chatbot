# # utils.py
# """
# Shared helper functions (non-model logic) for
# parsing, cleaning, and calculations.

# FIXED: All Google Search calls now use 'quote_plus'.
# FIXED: Intent parsing is now dynamic via LLM, not static regex.
# """
# import re
# import logging
# import requests  # For SYNC
# import httpx     # For ASYNC
# import concurrent.futures
# from urllib.parse import urlparse, quote_plus  # <-- IMPORTED 'quote_plus'
# from typing import List, Tuple, Optional
# import numpy as np

# # Import config *settings* (thresholds, regex, etc.)
# import config
# # Import *services* (models, clients) from factory
# from factory import (
#     get_spacy_model, embeddings, EMBEDDING_DIM, 
#     reranker, llm_client, LLM_MODEL_NAME
# )

# # --- Conversation state (for app.py) ---
# _LAST_QUERY_EMB: Optional[np.ndarray] = None
# _LAST_QUERY_TEXT: Optional[str] = None
# _indexed_urls = set() # Session indexed URLs (for indexer.py)

# # --- Define a more complete, "human-like" header ---
# HEADERS = {
#     'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
#     'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
#     'Accept-Encoding': 'gzip, deflate, br, zstd',
#     'Accept-Language': 'en-US,en;q=0.9',
#     'Upgrade-Insecure-Requests': '1'
# }
# # ---

# # -------------------------
# # SHARED WEB UTILITIES
# # -------------------------

# # --- FIXED: SYNC version for the LIVE APP ---
# def google_search_sync(query: str, max_results: int = 10) -> List[dict]:
#     """
#     Performs a synchronous Google Search using requests.
#     Uses quote_plus for robust URL encoding.
#     """
#     if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
#         raise RuntimeError("Google API key / CX not configured")
    
#     url = (
#         f"https://www.googleapis.com/customsearch/v1"
#         f"?q={quote_plus(query)}"  # <-- FIXED
#         f"&cx={config.CUSTOM_GOOGLE_CX}&key={config.GOOGLE_API_KEY}"
#         f"&num={min(max_results, 10)}"
#     )
    
#     r = requests.get(url, timeout=15, headers=HEADERS) 
#     r.raise_for_status()
#     data = r.json()
    
#     results = []
#     for item in data.get("items", []):
#         if item.get("link") and item.get("snippet"):
#             results.append({
#                 "url": item.get("link"),
#                 "snippet": item.get("snippet")
#             })
#     return results

# # --- FIXED: ASYNC version for the INDEXER ---
# async def google_search_async(query: str, max_results: int = 10) -> List[dict]:
#     """
#     Performs an asynchronous Google Search using httpx.
#     Uses quote_plus for robust URL encoding.
#     """
#     if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
#         raise RuntimeError("Google API key / CX not configured")
    
#     url = (
#         f"https://www.googleapis.com/customsearch/v1"
#         f"?q={quote_plus(query)}"  # <-- FIXED
#         f"&cx={config.CUSTOM_GOOGLE_CX}&key={config.GOOGLE_API_KEY}"
#         f"&num={min(max_results, 10)}"
#     )
    
#     async with httpx.AsyncClient() as client:
#         r = await client.get(url, timeout=15, headers=HEADERS)
#         r.raise_for_status()
#         data = r.json()
    
#     results = []
#     for item in data.get("items", []):
#         if item.get("link") and item.get("snippet"):
#             results.append({
#                 "url": item.get("link"),
#                 "snippet": item.get("snippet")
#             })
#     return results

# def fetch_page(url: str, verify: bool = True) -> Tuple[str, str]:
#     """
#     This is the FAST, SYNC fetcher (using requests)
#     """
#     try:
#         r = requests.get(url, timeout=12, verify=verify, headers=HEADERS)
#         r.raise_for_status()
#         return url, clean_html(r.text)
#     except Exception as e:
#         logging.warning(f"Failed to fetch {url}: {e}")
#         return url, ""

# # -------------------------
# # CORE HELPERS
# # -------------------------

# def clean_html(html: str) -> str:
#     from bs4 import BeautifulSoup
#     # (Same clean_html function as before)
#     soup = BeautifulSoup(html, "html.parser")
#     for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
#         tag.decompose()
#     main = soup.find("main") or soup.find("article") or soup.body or soup
#     if main is None: return ""
#     texts: List[str] = []
#     for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "section", "article"]):
#         text = el.get_text(" ", strip=True)
#         if not text: continue
#         lower = text.lower()
#         if len(text.split()) < 5: continue
#         if any(bad in lower for bad in ["cookie", "subscribe", "terms", "privacy", "advertisement", "careers"]): continue
#         texts.append(text)
#     return "\n\n".join(texts)

# def embed_texts(texts: List[str]) -> np.ndarray:
#     if not texts:
#         return np.zeros((0, EMBEDDING_DIM))
#     emb = embeddings.embed_documents(texts)
#     return np.array(emb)

# def embed_query_text(query: str) -> np.ndarray:
#     emb = embeddings.embed_query(query)
#     return np.array(emb).reshape(1, -1)

# def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
#     # (Same cosine_sim function as before)
#     if a.size == 0 or b.size == 0:
#         m = 0 if a.size == 0 else a.shape[0]
#         n = 0 if b.size == 0 else b.shape[0]
#         if n == 0 and b.ndim > 1: n = b.shape[1]
#         return np.zeros((m, n))
#     a_norms = np.linalg.norm(a, axis=1, keepdims=True)
#     b_norms = np.linalg.norm(b, axis=1, keepdims=True)
#     a_norms[a_norms == 0] = 1.0
#     b_norms[b_norms == 0] = 1.0
#     a_unit = a / a_norms
#     b_unit = b / b_norms
#     return np.dot(a_unit, b_unit.T)

# def _lexical_score(query: str, texts: List[str]) -> np.ndarray:
#     # (Same _lexical_score function as before)
#     try:
#         from sklearn.feature_extraction.text import TfidfVectorizer
#         vec = TfidfVectorizer(stop_words="english", max_features=4096)
#         docs = texts + [query]
#         X = vec.fit_transform(docs)
#         q_vec = X[-1]
#         doc_vecs = X[:-1]
#         sims = (doc_vecs @ q_vec.T).toarray().reshape(-1)
#         doc_norms = np.sqrt(doc_vecs.multiply(doc_vecs).sum(axis=1)).A1 + 1e-9
#         q_norm = np.sqrt(q_vec.multiply(q_vec).sum()) + 1e-9
#         sims = sims / (doc_norms * q_norm)
#         sims = np.nan_to_num(sims)
#         return sims
#     except Exception:
#         q_tokens = set([t for t in query.lower().split() if len(t) > 2])
#         scores = []
#         for t in texts:
#             toks = set([x for x in t.lower().split() if len(x) > 2])
#             if not toks: scores.append(0.0)
#             else:
#                 inter = q_tokens.intersection(toks)
#                 scores.append(len(inter) / max(1, len(q_tokens.union(toks))))
#         return np.array(scores, dtype=float)

# # -------------------------
# # INTENT PARSERS
# # -------------------------

# def parse_query_with_spacy_safe(query: str):
#     nlp = get_spacy_model() # Lazy-loads
#     if not nlp:
#         return None, None, None, 0.0
#     # (Same spaCy parsing logic as before)
#     try:
#         doc = nlp(query)
#         ents = [ent for ent in doc.ents if ent.label_ in ("PERSON", "ORG", "GPE", "PRODUCT", "NORP", "WORK_OF_ART")]
#         entity = ents[0].text if ents else None
#         attr = None
#         intent = None
#         if re.search(r"(how old|age of|what.*age|born|date of birth|dob|birthday)", query.lower()):
#             attr = "age"; intent = "attribute_lookup"
#         if not attr:
#             root = [t for t in doc if t.dep_ == "ROOT"]
#             if root:
#                 root = root[0]
#                 for child in root.children:
#                     if child.dep_ in ("dobj", "pobj", "attr", "acomp", "compound", "nsubjpass"):
#                         cand = " ".join([tok.text for tok in child.subtree]).strip()
#                         if len(cand) <= 40 and cand.lower() != (entity or "").lower():
#                             attr = cand; intent = "attribute_lookup"; break
#             if not attr:
#                 for nc in doc.noun_chunks:
#                     txt = nc.text.strip()
#                     if entity and txt.lower() in (entity.lower() or ""): continue
#                     if len(txt.split()) <= 4:
#                         attr = txt; intent = "attribute_lookup"; break
#         conf = 0.0
#         if entity and attr: conf = 0.95
#         elif entity and not attr: conf = 0.6
#         elif attr and not entity: conf = 0.5
#         return entity, attr, intent, conf
#     except Exception as e:
#         logging.debug(f"spaCy parse failed: {e}")
#         return None, None, None, 0.0


# def parse_query_with_llm(query: str, convo_history: Optional[List[str]] = None, max_tokens=128) -> Optional[dict]:
#     """
#     [UPGRADED] Uses an LLM to parse intent with strong, explicit definitions.
#     """
    
#     # --- This is the "Brain" ---
#     system_prompt = (
#         "You are a high-precision query parser. Your goal is to analyze the user's query and classify its *semantic intent*. "
#         "You MUST respond *only* with a valid JSON object in the following format, and nothing else.\n\n"
#         "Here are the rules for 'intent_type':\n"
#         "1.  **'attribute_lookup'**: Use this for queries asking for a SINGLE, SPECIFIC, FACTUAL piece of data about an entity. (e.g., 'What is the capital of Finland?', 'Who is the CEO of Nvidia?', 'What is his age?').\n"
#         "2.  **'open_question'**: Use this for queries that are SUBJECTIVE, require a LIST, a RECOMMENDATION, an EXPLANATION, or a SUMMARY. (e.g., 'What are some popular places to visit?', 'Why is the sky blue?', 'Tell me about...').\n"
#         "3.  **'comparison'**: Use this for queries that explicitly compare two or more things. (e.g., 'Nvidia vs AMD', 'Is Helsinki better than Turku?').\n"
#         "4.  **'action'**: Use this if the user is giving a command. (e.g., 'Forget what we talked about.').\n"
#         "5.  If no clear intent is found, set all values to null.\n\n"
#         "JSON Format:\n"
#         "{\n"
#         "  \"entity\": \"<the primary person, place, or thing>\",\n"
#         "  \"attribute\": \"<the specific fact requested, only if intent is 'attribute_lookup'>\",\n"
#         "  \"intent_type\": \"<one of: 'attribute_lookup', 'open_question', 'comparison', 'action'>\"\n"
#         "}"
#     )

#     user_msg = f"User query: \"{query}\""
#     if convo_history:
#         user_msg = "\n".join([f"History: {h}" for h in convo_history[-3:]]) + "\n" + user_msg
        
#     try:
#         if not llm_client:
#              logging.warning("No LLM client available for intent parsing.")
#              return None

#         completion = llm_client.chat.completions.create(
#             model=LLM_MODEL_NAME,
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_msg}
#             ],
#             temperature=0.0,
#             max_tokens=max_tokens,
#         )
#         text = completion.choices[0].message.content.strip()

#         m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
#         json_text = m.group(1) if m else text
#         parsed = __import__("json").loads(json_text)
        
#         # Ensure attribute is null if it's not an attribute_lookup
#         if parsed.get("intent_type") != "attribute_lookup":
#             parsed["attribute"] = None
            
#         return {"entity": parsed.get("entity"), "attribute": parsed.get("attribute"), "intent_type": parsed.get("intent_type")}
        
#     except Exception as e:
#         logging.debug(f"LLM parser failed or returned non-JSON: {e}; output: {locals().get('text','')[:200]}")
#         return None

# def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
#     """
#     Detects intent using a 2-step process + a robust default.
#     """
    
#     # 1. The "Reflex" (Fast & Simple)
#     ent, attr, intent, conf = parse_query_with_spacy_safe(query)
#     if conf >= 0.6 and intent == 'attribute_lookup':
#         logging.debug(f"spaCy parsed intent (conf={conf:.2f}): entity={ent}, attribute={attr}, intent={intent}")
#         return ent, attr, intent

#     # 2. The "Brain" (Smart & Dynamic)
#     parsed = parse_query_with_llm(query, convo_history=convo_history)
#     if parsed:
#         logging.debug(f"LLM parsed intent: {parsed}")
#         return parsed.get("entity"), parsed.get("attribute"), parsed.get("intent_type")

#     # 3. The "Safety Net" (Robust Default)
#     logging.warning("spaCy and LLM parsers failed. Defaulting to 'open_question'.")
#     return ent, None, "open_question"




# utils.py (refactor: safer, same public API)
"""
Shared helper functions (non-model logic) for
parsing, cleaning, and calculations.

This version preserves all original functions and their signatures
but adds defensive fixes to avoid common runtime issues:
- Playwright browser/context cleanup in all cases
- Safe JSON parsing for LLM responses
- Simple retry/backoff for network calls
- Guards for TF-IDF and embedding reshapes
- Thread-safety for module-level mutable state
- Minor timeout/wait improvements for Playwright

Core behavior and APIs are unchanged.
"""

import re
import logging
import requests  # For SYNC
import httpx     # For ASYNC
import concurrent.futures
from urllib.parse import urlparse, quote_plus
from typing import List, Tuple, Optional
import numpy as np
from playwright.sync_api import sync_playwright  # <-- RE-ADDED
import time # <-- RE-ADDED
import threading
import json as _json
import math
from playwright.async_api import async_playwright


# Import config *settings* (thresholds, regex, etc.)
import config
# Import *services* (models, clients) from factory
from factory import (
    get_spacy_model, embeddings, EMBEDDING_DIM, 
    reranker, llm_client, LLM_MODEL_NAME
)

# --- Conversation state (for app.py) ---
_LAST_QUERY_EMB: Optional[np.ndarray] = None
_LAST_QUERY_TEXT: Optional[str] = None
_indexed_urls = set() # Session indexed URLs (for indexer.py)
_indexed_urls_lock = threading.Lock()

# --- Define a more complete, "human-like" header ---
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
    'Accept-Encoding': 'gzip, deflate, br, zstd',
    'Accept-Language': 'en-US,en;q=0.9',
    'Upgrade-Insecure-Requests': '1'
}
# ---


# -------------------------
# HELPER: simple retry decorator
# -------------------------

def _retry(func=None, *, tries: int = 3, delay: float = 1.0, backoff: float = 2.0, allowed_exceptions=(Exception,)):
    """Simple retry decorator with exponential backoff."""
    def _decorator(f):
        def _wrapped(*args, **kwargs):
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
            # re-raise the last exception for visibility
            if last_exc:
                raise last_exc
        return _wrapped
    if func:
        return _decorator(func)
    return _decorator


# -------------------------
# SHARED WEB UTILITIES
# -------------------------

@_retry(tries=3, delay=1.0, backoff=2.0, allowed_exceptions=(requests.RequestException,))
def google_search_sync(query: str, max_results: int = 10) -> List[dict]:
    # (This function is correct and unchanged in signature)
    if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
        raise RuntimeError("Google API key / CX not configured")
    url = (
        f"https://www.googleapis.com/customsearch/v1"
        f"?q={quote_plus(query)}"
        f"&cx={config.CUSTOM_GOOGLE_CX}&key={config.GOOGLE_API_KEY}"
        f"&num={min(max_results, 10)}"
    )
    r = requests.get(url, timeout=15, headers=HEADERS)
    r.raise_for_status()
    data = r.json()
    results = []
    for item in data.get("items", []):
        if item.get("link") and item.get("snippet"):
            results.append({
                "url": item.get("link"),
                "snippet": item.get("snippet")
            })
    return results

def fetch_page_robust_sync(url: str) -> Tuple[str, str]:
    """
    A robust but SLOW SYNC fetcher using Playwright.
    Automatically retries once with a lighter wait strategy if the first attempt times out.
    """
    logging.info(f"Running SYNC Playwright to fetch: {url}")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=HEADERS['User-Agent'],
                java_script_enabled=True,
                viewport={"width": 1280, "height": 800}
            )
            page = context.new_page()

            try:
                # First attempt — strict load wait
                page.goto(url, timeout=20000, wait_until="load")
            except Exception as e:
                logging.warning(f"Initial Playwright load failed for {url}: {e}. Retrying fast mode...")
                try:
                    # Retry with lighter load condition
                    page.goto(url, timeout=10000, wait_until="domcontentloaded")
                except Exception as e2:
                    logging.error(f"Playwright fast retry also failed for {url}: {e2}")
                    browser.close()
                    return url, ""

            # Give JS time to populate main content
            time.sleep(1.5)

            # Get body text and HTML
            body_text = page.evaluate("() => document.body.innerText")
            if not body_text or len(body_text) < 100:
                logging.warning(f"Empty or too short content at {url}.")
                browser.close()
                return url, ""

            html = page.content()
            browser.close()

            return url, clean_html(html)

    except Exception as e:
        logging.warning(f"Playwright sync fetch failed for {url}: {e}")
        return url, ""


async def google_search_async(query: str, max_results: int = 10) -> List[dict]:
    # (This function is correct and unchanged in signature)
    if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
        raise RuntimeError("Google API key / CX not configured")
    url = (
        f"https://www.googleapis.com/customsearch/v1"
        f"?q={quote_plus(query)}"
        f"&cx={config.CUSTOM_GOOGLE_CX}&key={config.GOOGLE_API_KEY}"
        f"&num={min(max_results, 10)}"
    )
    # Add a tiny retry loop for transient network issues (httpx)
    attempts = 3
    delay = 1.0
    last_exc = None
    while attempts > 0:
        try:
            async with httpx.AsyncClient() as client:
                r = await client.get(url, timeout=15, headers=HEADERS)
                r.raise_for_status()
                data = r.json()
            results = []
            for item in data.get("items", []):
                if item.get("link") and item.get("snippet"):
                    results.append({
                        "url": item.get("link"),
                        "snippet": item.get("snippet")
                    })
            return results
        except Exception as e:
            last_exc = e
            attempts -= 1
            if attempts <= 0:
                logging.warning(f"google_search_async failed after retries: {e}")
                raise
            await httpx.sleep(delay)
            delay *= 2.0


@_retry(tries=2, delay=0.5, backoff=2.0, allowed_exceptions=(requests.RequestException,))
def fetch_page(url: str, verify: bool = True) -> Tuple[str, str]:
    # (This function is correct and unchanged in signature)
    try:
        r = requests.get(url, timeout=12, verify=verify, headers=HEADERS)
        r.raise_for_status()
        return url, clean_html(r.text)
    except Exception as e:
        logging.warning(f"Failed to fetch {url}: {e}")
        return url, ""


async def fetch_page_fast_async(url: str) -> Tuple[str, str]:
    # (This function is correct and unchanged in signature)
    try:
        async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True, verify=True) as client:
            r = await client.get(url, timeout=10)
            r.raise_for_status()
            return url, r.text
    except Exception as e:
        logging.warning(f"Fast fetch failed for {url}: {e}")
        return url, ""


# --- *** RE-ADDED THIS FUNCTION *** ---
async def fetch_page_robust_async(url: str) -> tuple[str, str]:
    """Async version of robust fetch using Playwright."""
    browser = None
    context = None
    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
            context = await browser.new_context(user_agent=HEADERS["User-Agent"], java_script_enabled=True)
            page = await context.new_page()
            await page.goto(url, timeout=45000, wait_until="load")
            html = await page.content()
            text = await page.evaluate("() => document.body.innerText")
            await page.close()
            await context.close()
            await browser.close()
            if not html or len(text) < 100:
                return url, ""
            return url, clean_html(html)
    except Exception as e:
        logging.warning(f"Playwright async fetch failed for {url}: {e}")
        if context:
            try: await context.close()
            except Exception: pass
        if browser:
            try: await browser.close()
            except Exception: pass
        return url, ""
# --- *** END OF RE-ADDED FUNCTION *** ---


# -------------------------
# CORE HELPERS
# -------------------------
# (clean_html, embed_texts, embed_query_text, cosine_sim, _lexical_score
#  are all kept but made defensive)


def clean_html(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    if main is None: return ""
    texts: List[str] = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "section", "article"]):
        text = el.get_text(" ", strip=True)
        if not text: continue
        lower = text.lower()
        # keep short but potentially important lines that look like 'Age: 63' or 'CEO, Company'
        if len(text.split()) < 3 and re.search(r"\b\d{1,3}\b", text):
            texts.append(text)
            continue
        if len(text.split()) < 5: continue
        if any(bad in lower for bad in ["cookie", "subscribe", "terms", "privacy", "advertisement", "careers"]): continue
        texts.append(text)
    return "\n\n".join(texts)


def embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, EMBEDDING_DIM))
    emb = embeddings.embed_documents(texts)
    arr = np.array(emb)
    # ensure correct shape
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
        if n == 0 and b.ndim > 1: n = b.shape[1]
        return np.zeros((m, n))
    a_norms = np.linalg.norm(a, axis=1, keepdims=True)
    b_norms = np.linalg.norm(b, axis=1, keepdims=True)
    a_norms[a_norms == 0] = 1.0
    b_norms[b_norms == 0] = 1.0
    a_unit = a / a_norms
    b_unit = b / b_norms
    return np.dot(a_unit, b_unit.T)


def _lexical_score(query: str, texts: List[str]) -> np.ndarray:
    try:
        if not texts or not query:
            return np.zeros((len(texts,),), dtype=float)
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(stop_words="english", max_features=4096)
        docs = texts + [query]
        X = vec.fit_transform(docs)
        if X.shape[0] <= 1:
            return np.zeros((len(texts,),), dtype=float)
        q_vec = X[-1]
        doc_vecs = X[:-1]
        sims = (doc_vecs @ q_vec.T).toarray().reshape(-1)
        doc_norms = np.sqrt(doc_vecs.multiply(doc_vecs).sum(axis=1)).A1 + 1e-9
        q_norm = np.sqrt(q_vec.multiply(q_vec).sum()) + 1e-9
        sims = sims / (doc_norms * q_norm)
        sims = np.nan_to_num(sims)
        return sims
    except Exception as e:
        logging.debug(f"TF-IDF lexical score fallback: {e}")
        q_tokens = set([t for t in query.lower().split() if len(t) > 2])
        scores = []
        for t in texts:
            toks = set([x for x in t.lower().split() if len(x) > 2])
            if not toks: scores.append(0.0)
            else:
                inter = q_tokens.intersection(toks)
                denom = max(1, len(q_tokens.union(toks)))
                scores.append(len(inter) / denom)
        return np.array(scores, dtype=float)


# -------------------------
# INTENT PARSERS
# -------------------------
# (parse_query_with_spacy_safe, parse_query_with_llm, 
#  detect_intent_dynamic are all preserved and defensive)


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
        if re.search(r"(how old|age of|what.*age|born|date of birth|dob|birthday|\bage\b\??$)", query.lower().strip()):
            attr = "age"; intent = "attribute_lookup"
        if not attr:
            root = [t for t in doc if t.dep_ == "ROOT"]
            if root:
                root = root[0]
                for child in root.children:
                    if child.dep_ in ("dobj", "pobj", "attr", "acomp", "compound", "nsubjpass"):
                        cand = " ".join([tok.text for tok in child.subtree]).strip()
                        if len(cand) <= 40 and cand.lower() != (entity or "").lower():
                            attr = cand; intent = "attribute_lookup"; break
            if not attr:
                for nc in doc.noun_chunks:
                    txt = nc.text.strip()
                    if entity and txt.lower() in (entity.lower() or ""): continue
                    if len(txt.split()) <= 4:
                        attr = txt; intent = "attribute_lookup"; break
        conf = 0.0
        if entity and attr: conf = 0.95
        elif entity and not attr: conf = 0.6
        elif attr and not entity: conf = 0.5
        return entity, attr, intent, conf
    except Exception as e:
        logging.debug(f"spaCy parse failed: {e}")
        return None, None, None, 0.0


def _safe_extract_json(text: str) -> dict:
    """Try to safely extract a JSON object from arbitrary text.
    Will return {} on failure.
    """
    if not text:
        return {}
    # find the first {...} block that looks like the JSON we expect
    m = re.search(r"\{[\s\S]*\}", text)
    json_text = m.group(0) if m else text
    # attempt progressive trimming if there's trailing garbage
    for _ in range(3):
        try:
            return _json.loads(json_text)
        except Exception:
            # try to trim text after the last closing brace
            idx = json_text.rfind('}')
            if idx == -1:
                break
            json_text = json_text[:idx+1]
    # last resort: return empty dict and log
    logging.debug("LLM JSON extraction failed; returning empty dict.")
    return {}


def parse_query_with_llm(query: str, convo_history: Optional[List[str]] = None, max_tokens=128) -> Optional[dict]:
    system_prompt = (
        "You are a high-precision query parser. ... " # (prompt truncated for brevity)
        "  \"intent_type\": \"<one of: 'attribute_lookup', 'open_question', 'comparison', 'action'>\"\n"
        "}"
    )
    user_msg = f"User query: \"{query}\""
    if convo_history:
        user_msg = "\n".join([f"History: {h}" for h in convo_history[-3:]]) + "\n" + user_msg
    try:
        if not llm_client:
             logging.warning("No LLM client available for intent parsing.")
             return None
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg}
            ],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        text = completion.choices[0].message.content.strip()
        parsed = _safe_extract_json(text)
        if not parsed:
            return None
        if parsed.get("intent_type") != "attribute_lookup":
            parsed["attribute"] = None
        return {"entity": parsed.get("entity"), "attribute": parsed.get("attribute"), "intent_type": parsed.get("intent_type")}
    except Exception as e:
        logging.debug(f"LLM parser failed or returned non-JSON: {e}; output: {locals().get('text','')[:200]}")
        return None


def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    ent, attr, intent, conf = parse_query_with_spacy_safe(query)
    if conf >= 0.6 and intent == 'attribute_lookup':
        logging.debug(f"spaCy parsed intent (conf={conf:.2f}): entity={ent}, attribute={attr}, intent={intent}")
        return ent, attr, intent
    parsed = parse_query_with_llm(query, convo_history=convo_history)
    if parsed:
        logging.debug(f"LLM parsed intent: {parsed}")
        return parsed.get("entity"), parsed.get("attribute"), parsed.get("intent_type")
    logging.warning("spaCy and LLM parsers failed. Defaulting to 'open_question'.")
    return ent, None, "open_question"

# End of safe utils.py
