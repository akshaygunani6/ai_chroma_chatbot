# # utils.py (refactor: safer, same public API)
# """
# Shared helper functions (non-model logic) for
# parsing, cleaning, and calculations.

# This version preserves all original functions and their signatures
# but adds defensive fixes to avoid common runtime issues:
# - Playwright browser/context cleanup in all cases
# - Safe JSON parsing for LLM responses
# - Simple retry/backoff for network calls
# - Guards for TF-IDF and embedding reshapes
# - Thread-safety for module-level mutable state
# - Minor timeout/wait improvements for Playwright

# Core behavior and APIs are unchanged.
# """

# import re
# import logging
# import requests  # For SYNC
# import httpx     # For ASYNC
# import concurrent.futures
# from urllib.parse import urlparse, quote_plus
# from typing import List, Tuple, Optional
# import numpy as np
# from playwright.sync_api import sync_playwright  # <-- RE-ADDED
# import time # <-- RE-ADDED
# import threading
# import json as _json
# import math
# from playwright.async_api import async_playwright
# from bs4 import BeautifulSoup
# import hashlib
# import json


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
# _indexed_urls_lock = threading.Lock()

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
# # HELPER: simple retry decorator
# # -------------------------

# def _hash_url(url: str) -> str:
#     return hashlib.md5(url.encode("utf-8")).hexdigest() #added new

# def is_html_shell(html: str) -> bool:
#     """
#     Detects if the HTML page is a JS-heavy shell (e.g., React, Next.js, etc.).
#     """
#     if not html:
#         return True
#     html_lower = html.lower()
#     # Indicators of SPA frameworks or JS rendering
#     return any(
#         token in html_lower
#         for token in [
#             "<script src=", "id=\"root\"", "id=\"app\"", "next-data",
#             "window.__INITIAL_STATE__", "window.__NEXT_DATA__"
#         ]
#     )   #added


# def fetch_page_fast_sync(url: str) -> tuple[str, str]:
#     """Fast static fetch using httpx without JS rendering."""
#     try:
#         headers = {
#             "User-Agent": HEADERS["User-Agent"],
#             "Accept-Language": "en-US,en;q=0.9",
#         }
#         with httpx.Client(timeout=10, follow_redirects=True, headers=headers) as client:
#             resp = client.get(url)
#             if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
#                 return url, ""
#             html = resp.text
#             soup = BeautifulSoup(html, "html.parser")
#             text = soup.get_text(separator=" ", strip=True)
#             return url, text
#     except Exception as e:
#         logging.warning(f"Fast fetch failed for {url}: {e}")
#         return url, ""     #added


# def _retry(func=None, *, tries: int = 3, delay: float = 1.0, backoff: float = 2.0, allowed_exceptions=(Exception,)):
#     """Simple retry decorator with exponential backoff."""
#     def _decorator(f):
#         def _wrapped(*args, **kwargs):
#             _tries = tries
#             _delay = delay
#             last_exc = None
#             while _tries > 0:
#                 try:
#                     return f(*args, **kwargs)
#                 except allowed_exceptions as e:
#                     last_exc = e
#                     _tries -= 1
#                     if _tries <= 0:
#                         break
#                     time.sleep(_delay)
#                     _delay *= backoff
#             # re-raise the last exception for visibility
#             if last_exc:
#                 raise last_exc
#         return _wrapped
#     if func:
#         return _decorator(func)
#     return _decorator


# # -------------------------
# # SHARED WEB UTILITIES
# # -------------------------

# @_retry(tries=3, delay=1.0, backoff=2.0, allowed_exceptions=(requests.RequestException,))
# def google_search_sync(query: str, max_results: int = 10) -> List[dict]:
#     # (This function is correct and unchanged in signature)
#     if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
#         raise RuntimeError("Google API key / CX not configured")
#     url = (
#         f"https://www.googleapis.com/customsearch/v1"
#         f"?q={quote_plus(query)}"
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

# def fetch_page_robust_sync(url: str) -> Tuple[str, str]:
#     """
#     A robust but SLOW SYNC fetcher using Playwright.
#     Automatically retries once with a lighter wait strategy if the first attempt times out.
#     """
#     logging.info(f"Running SYNC Playwright to fetch: {url}")
#     try:
#         with sync_playwright() as p:
#             browser = p.chromium.launch(headless=True)
#             context = browser.new_context(
#                 user_agent=HEADERS['User-Agent'],
#                 java_script_enabled=True,
#                 viewport={"width": 1280, "height": 800}
#             )
#             page = context.new_page()

#             try:
#                 # First attempt — strict load wait
#                 page.goto(url, timeout=20000, wait_until="load")
#             except Exception as e:
#                 logging.warning(f"Initial Playwright load failed for {url}: {e}. Retrying fast mode...")
#                 try:
#                     # Retry with lighter load condition
#                     page.goto(url, timeout=10000, wait_until="domcontentloaded")
#                 except Exception as e2:
#                     logging.error(f"Playwright fast retry also failed for {url}: {e2}")
#                     browser.close()
#                     return url, ""

#             # Give JS time to populate main content
#             time.sleep(1.5)

#             # Get body text and HTML
#             body_text = page.evaluate("() => document.body.innerText")
#             if not body_text or len(body_text) < 100:
#                 logging.warning(f"Empty or too short content at {url}.")
#                 browser.close()
#                 return url, ""

#             html = page.content()
#             browser.close()

#             return url, clean_html(html)

#     except Exception as e:
#         logging.warning(f"Playwright sync fetch failed for {url}: {e}")
#         return url, ""


# async def google_search_async(query: str, max_results: int = 10) -> List[dict]:
#     # (This function is correct and unchanged in signature)
#     if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
#         raise RuntimeError("Google API key / CX not configured")
#     url = (
#         f"https://www.googleapis.com/customsearch/v1"
#         f"?q={quote_plus(query)}"
#         f"&cx={config.CUSTOM_GOOGLE_CX}&key={config.GOOGLE_API_KEY}"
#         f"&num={min(max_results, 10)}"
#     )
#     # Add a tiny retry loop for transient network issues (httpx)
#     attempts = 3
#     delay = 1.0
#     last_exc = None
#     while attempts > 0:
#         try:
#             async with httpx.AsyncClient() as client:
#                 r = await client.get(url, timeout=15, headers=HEADERS)
#                 r.raise_for_status()
#                 data = r.json()
#             results = []
#             for item in data.get("items", []):
#                 if item.get("link") and item.get("snippet"):
#                     results.append({
#                         "url": item.get("link"),
#                         "snippet": item.get("snippet")
#                     })
#             return results
#         except Exception as e:
#             last_exc = e
#             attempts -= 1
#             if attempts <= 0:
#                 logging.warning(f"google_search_async failed after retries: {e}")
#                 raise
#             await httpx.sleep(delay)
#             delay *= 2.0


# @_retry(tries=2, delay=0.5, backoff=2.0, allowed_exceptions=(requests.RequestException,))
# def fetch_page(url: str, verify: bool = True) -> Tuple[str, str]:
#     # (This function is correct and unchanged in signature)
#     try:
#         r = requests.get(url, timeout=12, verify=verify, headers=HEADERS)
#         r.raise_for_status()
#         return url, clean_html(r.text)
#     except Exception as e:
#         logging.warning(f"Failed to fetch {url}: {e}")
#         return url, ""


# async def fetch_page_fast_async(url: str) -> Tuple[str, str]:
#     # (This function is correct and unchanged in signature)
#     try:
#         async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True, verify=True) as client:
#             r = await client.get(url, timeout=10)
#             r.raise_for_status()
#             return url, r.text
#     except Exception as e:
#         logging.warning(f"Fast fetch failed for {url}: {e}")
#         return url, ""


# # --- *** RE-ADDED THIS FUNCTION *** ---
# async def fetch_page_robust_async(url: str) -> tuple[str, str]:
#     """Async version of robust fetch using Playwright — optimized for speed."""
#     try:
#         async with async_playwright() as p:
#             browser = await p.chromium.launch(
#                 headless=True,
#                 args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"]
#             )
#             context = await browser.new_context(
#                 user_agent=HEADERS["User-Agent"],
#                 java_script_enabled=True
#             )
#             page = await context.new_page()

#             # 🚀 BLOCK heavy resources (images, fonts, ads, etc.)
#             async def handle_route(route):
#                 if route.request.resource_type in ("image", "media", "font", "stylesheet", "manifest"):
#                     await route.abort()
#                 else:
#                     await route.continue_()
#             await page.route("**/*", handle_route)

#             # 🚀 Use lighter wait condition and shorter timeout
#             await page.goto(url, timeout=15000, wait_until="domcontentloaded")

#             # Wait for some readable content, but don’t block forever
#             try:
#                 await page.wait_for_selector("main, article, p", timeout=3000)
#             except Exception:
#                 pass

#             # Extract text (prefer main/article for cleaner results)
#             html = await page.content()
#             text = await page.evaluate(
#                 "() => document.querySelector('main, article, body')?.innerText || ''"
#             )

#             await context.close()
#             await browser.close()

#             if not text or len(text.strip()) < 100:
#                 return url, ""
#             return url, clean_html(text)
#     except Exception as e:
#         logging.warning(f"⚠️ Playwright async fetch failed for {url}: {e}")
#         return url, ""
# # --- *** END OF RE-ADDED FUNCTION *** ---


# # -------------------------
# # CORE HELPERS
# # -------------------------
# # (clean_html, embed_texts, embed_query_text, cosine_sim, _lexical_score
# #  are all kept but made defensive)


# def clean_html(html: str) -> str:
#     from bs4 import BeautifulSoup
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
#         # keep short but potentially important lines that look like 'Age: 63' or 'CEO, Company'
#         if len(text.split()) < 3 and re.search(r"\b\d{1,3}\b", text):
#             texts.append(text)
#             continue
#         if len(text.split()) < 5: continue
#         if any(bad in lower for bad in ["cookie", "subscribe", "terms", "privacy", "advertisement", "careers"]): continue
#         texts.append(text)
#     return "\n\n".join(texts)


# def embed_texts(texts: List[str]) -> np.ndarray:
#     if not texts:
#         return np.zeros((0, EMBEDDING_DIM))
#     emb = embeddings.embed_documents(texts)
#     arr = np.array(emb)
#     # ensure correct shape
#     if arr.ndim == 1:
#         arr = np.atleast_2d(arr)
#     return arr


# def embed_query_text(query: str) -> np.ndarray:
#     emb = embeddings.embed_query(query)
#     arr = np.array(emb)
#     if arr.ndim == 1:
#         arr = arr.reshape(1, -1)
#     else:
#         arr = np.atleast_2d(arr)
#     return arr


# def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
#     if a is None or b is None:
#         return np.zeros((0, 0))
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
#     try:
#         if not texts or not query:
#             return np.zeros((len(texts,),), dtype=float)
#         from sklearn.feature_extraction.text import TfidfVectorizer
#         vec = TfidfVectorizer(stop_words="english", max_features=4096)
#         docs = texts + [query]
#         X = vec.fit_transform(docs)
#         if X.shape[0] <= 1:
#             return np.zeros((len(texts,),), dtype=float)
#         q_vec = X[-1]
#         doc_vecs = X[:-1]
#         sims = (doc_vecs @ q_vec.T).toarray().reshape(-1)
#         doc_norms = np.sqrt(doc_vecs.multiply(doc_vecs).sum(axis=1)).A1 + 1e-9
#         q_norm = np.sqrt(q_vec.multiply(q_vec).sum()) + 1e-9
#         sims = sims / (doc_norms * q_norm)
#         sims = np.nan_to_num(sims)
#         return sims
#     except Exception as e:
#         logging.debug(f"TF-IDF lexical score fallback: {e}")
#         q_tokens = set([t for t in query.lower().split() if len(t) > 2])
#         scores = []
#         for t in texts:
#             toks = set([x for x in t.lower().split() if len(x) > 2])
#             if not toks: scores.append(0.0)
#             else:
#                 inter = q_tokens.intersection(toks)
#                 denom = max(1, len(q_tokens.union(toks)))
#                 scores.append(len(inter) / denom)
#         return np.array(scores, dtype=float)


# # -------------------------
# # INTENT PARSERS
# # -------------------------
# # (parse_query_with_spacy_safe, parse_query_with_llm, 
# #  detect_intent_dynamic are all preserved and defensive)


# def parse_query_with_spacy_safe(query: str):
#     nlp = get_spacy_model()
#     if not nlp:
#         return None, None, None, 0.0
#     try:
#         doc = nlp(query)
#         ents = [ent for ent in doc.ents if ent.label_ in ("PERSON", "ORG", "GPE", "PRODUCT", "NORP", "WORK_OF_ART")]
#         entity = ents[0].text if ents else None
#         attr = None
#         intent = None
#         if re.search(r"(how old|age of|what.*age|born|date of birth|dob|birthday|\bage\b\??$)", query.lower().strip()):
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


# def _safe_extract_json(text: str) -> dict:
#     """Try to safely extract a JSON object from arbitrary text.
#     Will return {} on failure.
#     """
#     if not text:
#         return {}
#     # find the first {...} block that looks like the JSON we expect
#     m = re.search(r"\{[\s\S]*\}", text)
#     json_text = m.group(0) if m else text
#     # attempt progressive trimming if there's trailing garbage
#     for _ in range(3):
#         try:
#             return _json.loads(json_text)
#         except Exception:
#             # try to trim text after the last closing brace
#             idx = json_text.rfind('}')
#             if idx == -1:
#                 break
#             json_text = json_text[:idx+1]
#     # last resort: return empty dict and log
#     logging.debug("LLM JSON extraction failed; returning empty dict.")
#     return {}


# def parse_query_with_llm(query: str, convo_history: Optional[List[str]] = None, max_tokens=128) -> Optional[dict]:
#     system_prompt = (
#         "You are a high-precision query parser. ... " # (prompt truncated for brevity)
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
#         parsed = _safe_extract_json(text)
#         if not parsed:
#             return None
#         if parsed.get("intent_type") != "attribute_lookup":
#             parsed["attribute"] = None
#         return {"entity": parsed.get("entity"), "attribute": parsed.get("attribute"), "intent_type": parsed.get("intent_type")}
#     except Exception as e:
#         logging.debug(f"LLM parser failed or returned non-JSON: {e}; output: {locals().get('text','')[:200]}")
#         return None


# # def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
# #     ent, attr, intent, conf = parse_query_with_spacy_safe(query)
# #     if conf >= 0.6 and intent == 'attribute_lookup':
# #         logging.debug(f"spaCy parsed intent (conf={conf:.2f}): entity={ent}, attribute={attr}, intent={intent}")
# #         return ent, attr, intent
# #     parsed = parse_query_with_llm(query, convo_history=convo_history)
# #     if parsed:
# #         logging.debug(f"LLM parsed intent: {parsed}")
# #         return parsed.get("entity"), parsed.get("attribute"), parsed.get("intent_type")
# #     logging.warning("spaCy and LLM parsers failed. Defaulting to 'open_question'.")
# #     return ent, None, "open_question" #dynamic working code

# def detect_intent_dynamic(query: str, convo_history=None):
#     """
#     UNIVERSAL INTENT DETECTOR (LLM-POWERED)
#     Understands ANY kind of question without manual rules.
#     Returns a consistent JSON structure.
#     """

#     prompt = f"""
# You are an advanced semantic intent extraction engine.

# Your job is to analyze the user's question and extract the INTENT, ENTITY, ATTRIBUTE,
# and required ACTION with **zero assumptions** and **no keyword hacks**.

# You MUST always output a JSON object in this format:

# {{
#   "entity": str | null,
#   "attribute": str | null,
#   "intent_type": one of [
#         "attribute_lookup",
#         "fact_lookup",
#         "definition",
#         "opinion",
#         "comparison",
#         "recommendation",
#         "action_request",
#         "open_question",
#         "financial_advice",
#         "stock_recommendation",
#         "news_query",
#         "forecast",
#         "calculation",
#         "unknown"
#   ],
#   "topic": str | null,
#   "requires_realtime": bool,
#   "requires_web_search": bool
# }}

# Guidelines:
# 1. Identify the MAIN entity the question refers to (person, company, stock, place, concept).
# 2. Identify EXACT attribute being asked (age, meaning, revenue, height, price, stock to buy, etc.)
# 3. Determine intent_type based on meaning — NOT keywords.
# 4. Identify if the query REQUIRES the web (news, stock price, updates).
# 5. Identify if the query needs REALTIME information.
# 6. If the question is ambiguous, infer the **most logical intended meaning**.

# User question:
# \"\"\"{query}\"\"\"

# Convo history (if any):
# \"\"\"{convo_history}\"\"\"

# Return ONLY JSON. Do not add any text outside JSON.
# """

#     try:
#         resp = llm_client.chat.completions.create(
#             model=LLM_MODEL_NAME,
#             messages=[{"role": "system", "content": prompt}],
#             temperature=0.0,
#             max_tokens=400,
#         )

#         text = resp.choices[0].message.content.strip()

#         match = re.search(r"\{.*\}", text, re.DOTALL)
#         if match:
#             data = json.loads(match.group(0))
#             return (
#                 data.get("entity"),
#                 data.get("attribute"),
#                 data.get("intent_type")
#             )

#     except Exception as e:
#         logging.warning(f"Universal intent detection failed: {e}")

#     return None, None, "open_question"


# # End of safe utils.py



# utils.py
"""
Shared helper functions (non-model logic) for
parsing, cleaning, and calculations.

FINAL VERSION with:
- Web utilities (Google search, fetch_page, etc.)
- Embedding helpers
- Lexical scoring
- UNIVERSAL INTENT ENGINE (LLM-based)
"""

import re
import logging
import requests
import httpx
from urllib.parse import quote_plus
from typing import List, Tuple, Optional
import numpy as np
import time
import threading
import json as _json
import asyncio
import time
from sklearn.feature_extraction.text import TfidfVectorizer
import httpx
import time

# Playwright only used where you already wired it (e.g. indexer)
from playwright.async_api import async_playwright

import config
from factory import (
    get_spacy_model, embeddings, EMBEDDING_DIM,
    reranker, llm_client, LLM_MODEL_NAME
)

# --- Conversation state (used by rag_core) ---
_LAST_QUERY_EMB: Optional[np.ndarray] = None
_LAST_QUERY_TEXT: Optional[str] = None
_indexed_urls = set()
_indexed_urls_lock = threading.Lock()

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
    'Accept-Encoding': 'gzip, deflate, br, zstd',
    'Accept-Language': 'en-US,en;q=0.9',
    'Upgrade-Insecure-Requests': '1'
}

# -------------------------
# SIMPLE RETRY DECORATOR
# -------------------------
def _retry(func=None, *, tries: int = 3, delay: float = 1.0, backoff: float = 2.0, allowed_exceptions=(Exception,)):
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
            if last_exc:
                raise last_exc
        return _wrapped
    if func:
        return _decorator(func)
    return _decorator


# -------------------------
# WEB UTILITIES
# -------------------------
# @_retry(tries=3, delay=1.0, backoff=2.0, allowed_exceptions=(requests.RequestException,))
# def google_search_sync(query: str, max_results: int = 10) -> List[dict]:
#     if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
#         raise RuntimeError("Google API key / CX not configured")
#     url = (
#         "https://www.googleapis.com/customsearch/v1"
#         f"?q={quote_plus(query)}"
#         f"&cx={config.CUSTOM_GOOGLE_CX}&key={config.GOOGLE_API_KEY}"
#         f"&num={min(max_results, 10)}"
#     )
#     r = requests.get(url, timeout=15, headers=HEADERS)
#     r.raise_for_status()
#     data = r.json()
#     results = []
#     for item in data.get("items", []):
#         if item.get("link") and item.get("snippet"):
#             results.append({"url": item.get("link"), "snippet": item.get("snippet")})
#     return results  # working code 



def google_search_sync(query: str, max_results: int = 10) -> list[dict]:
    if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
        raise RuntimeError("Google API key / CX not configured")

    url = "https://www.googleapis.com/customsearch/v1"

    params = {
        "q": quote_plus(query),
        "key": config.GOOGLE_API_KEY,
        "cx": config.CUSTOM_GOOGLE_CX,
        "num": min(max_results, 10)
    }

    # 🚀 persistent pooled client
    with httpx.Client(timeout=8.0, headers=HEADERS, follow_redirects=True, http2=True) as client:
        try:
            response = client.get(url, params=params)
            response.raise_for_status()
        except Exception as e:
            logging.error(f"google_search_sync failed: {e}")
            return []

    data = response.json()
    results = []

    for item in data.get("items", []):
        link = item.get("link")
        snippet = item.get("snippet")
        if link and snippet:
            results.append({"url": link, "snippet": snippet})

    return results  #newly added code with httpx which is fatest


async def google_search_async(query: str, max_results: int = 10) -> List[dict]:
    if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
        raise RuntimeError("Google API key / CX not configured")
    url = (
        "https://www.googleapis.com/customsearch/v1"
        f"?q={quote_plus(query)}"
        f"&cx={config.CUSTOM_GOOGLE_CX}&key={config.GOOGLE_API_KEY}"
        f"&num={min(max_results, 10)}"
    )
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
                    results.append({"url": item.get("link"), "snippet": item.get("snippet")})
            return results
        except Exception as e:
            last_exc = e
            attempts -= 1
            if attempts <= 0:
                logging.warning(f"google_search_async failed after retries: {e}")
                raise
            # httpx has no sleep, use asyncio in callers; keep simple for now
            time.sleep(delay)
            delay *= 2.0


@_retry(tries=2, delay=0.5, backoff=2.0, allowed_exceptions=(requests.RequestException,))
def fetch_page(url: str, verify: bool = True) -> Tuple[str, str]:
    try:
        r = requests.get(url, timeout=12, verify=verify, headers=HEADERS)
        r.raise_for_status()
        return url, clean_html(r.text)
    except Exception as e:
        logging.warning(f"Failed to fetch {url}: {e}")
        return url, ""


async def fetch_page_fast_async(url: str) -> Tuple[str, str]:
    try:
        async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True, verify=True) as client:
            r = await client.get(url, timeout=10)
            r.raise_for_status()
            return url, r.text
    except Exception as e:
        logging.warning(f"Fast fetch failed for {url}: {e}")
        return url, ""


async def fetch_page_robust_async(url: str) -> tuple[str, str]:
    """
    Ultra-fast Playwright fetch:
    - JavaScript disabled
    - Blocks heavy resources (images, scripts, fonts)
    - Extracts only HTML/text
    - Ideal for deep RAG search
    """
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=["--disable-gpu", "--no-sandbox"]
            )

            context = await browser.new_context(
                java_script_enabled=False,
                user_agent=HEADERS["User-Agent"]
            )

            page = await context.new_page()

            async def handle_route(route, request):
                if request.resource_type in (
                    "image", "stylesheet", "media",
                    "font", "script", "xhr", "fetch",
                    "websocket", "manifest"
                ):
                    await route.abort()
                else:
                    await route.continue_()

            await page.route("**/*", handle_route)

            await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=15000
            )

            html = await page.content()

            await browser.close()

            if not html:
                return url, ""

            cleaned = clean_html(html)
            return url, cleaned

    except Exception as e:
        logging.warning(f"FAST Playwright fetch failed for {url}: {e}")
        return url, ""

def fetch_page_robust_sync(url: str) -> tuple[str, str]:
    """
    Sync wrapper for async playwright so it can be used
    inside ProcessPoolExecutor safely.
    """
    try:
        return asyncio.run(fetch_page_robust_async(url))
    except RuntimeError:
        # Handles "event loop already running" issues
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(fetch_page_robust_async(url))


# -------------------------
# CORE HELPERS
# -------------------------
def clean_html(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    if main is None:
        return ""
    texts: List[str] = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "section", "article"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        lower = text.lower()
        # keep short numeric lines like "Age: 63"
        if len(text.split()) < 3 and config.NUMBER_REGEX.search(text):
            texts.append(text)
            continue
        if len(text.split()) < 5:
            continue
        if any(bad in lower for bad in ["cookie", "subscribe", "terms", "privacy", "advertisement", "careers"]):
            continue
        texts.append(text)
    return "\n\n".join(texts)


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
        if n == 0 and b.ndim > 1:
            n = b.shape[1]
        return np.zeros((m, n))
    a_norms = np.linalg.norm(a, axis=1, keepdims=True)
    b_norms = np.linalg.norm(b, axis=1, keepdims=True)
    a_norms[a_norms == 0] = 1.0
    b_norms[b_norms == 0] = 1.0
    a_unit = a / a_norms
    b_unit = b / b_norms
    return np.dot(a_unit, b_unit.T)

def hybrid_snippet_score(query: str, query_emb: np.ndarray, snippets: list[str]) -> list[tuple[int, float]]:
    """
    Returns a ranked list of (index, score) using hybrid scoring:
    - Semantic similarity
    - TF-IDF lexical overlap
    - Snippet quality scoring
    """

    if not snippets:
        return []

    # -------------------------
    # 1) Semantic similarity
    # -------------------------
    try:
        emb_snips = embed_texts(snippets)
        sem_sims = cosine_sim(query_emb, emb_snips).reshape(-1)
    except Exception:
        sem_sims = np.zeros(len(snippets))

    # -------------------------
    # 2) Lexical TF-IDF similarity
    # -------------------------
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform([query] + snippets)
        lex_sims = (tfidf[0] @ tfidf[1:].T).toarray().reshape(-1)
    except Exception:
        lex_sims = np.zeros(len(snippets))

    # -------------------------
    # 3) Snippet Quality Score
    # -------------------------
    quality_scores = []
    for snip in snippets:
        # Length score (short snippets = lower)
        length_score = min(len(snip) / 200, 1.0)

        # Penalty for garbage text (URLs, too many numbers, etc.)
        garbage_penalty = 1.0
        if len(re.findall(r"http|www|\.com", snip.lower())) > 0:
            garbage_penalty *= 0.5
        if len(re.findall(r"\d", snip)) > len(snip) * 0.3:
            garbage_penalty *= 0.7

        quality_scores.append(length_score * garbage_penalty)

    quality_scores = np.array(quality_scores)

    # -------------------------
    # 4) Normalize all components
    # -------------------------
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

    # -------------------------
    # 5) Hybrid weighted score
    # -------------------------
    final_scores = (
        (0.55 * sem_norm) +      # semantic relevance
        (0.30 * lex_norm) +      # lexical overlap
        (0.15 * qual_norm)       # snippet quality
    )

    # Return sorted ranking
    ranking = list(enumerate(final_scores))
    ranking.sort(key=lambda x: x[1], reverse=True)

    return ranking


def _lexical_score(query: str, texts: List[str]) -> np.ndarray:
    try:
        if not texts or not query:
            return np.zeros((len(texts),), dtype=float)
        from sklearn.feature_extraction.text import TfidfVectorizer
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
        logging.debug(f"TF-IDF lexical score fallback: {e}")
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


# -------------------------
# INTENT PARSERS
# -------------------------
def parse_query_with_spacy_safe(query: str):
    """Quick, lightweight entity + attribute from spaCy."""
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
            idx = json_text.rfind('}')
            if idx == -1:
                break
            json_text = json_text[:idx+1]
    logging.debug("LLM JSON extraction failed; returning empty dict.")
    return {}


def universal_intent_parse_llm(query: str, convo_history=None) -> Optional[dict]:
    """
    UNIVERSAL intent parser using LLM.
    It understands any domain and returns rich semantics.
    """
    if not llm_client:
        logging.warning("No LLM client available for universal intent parsing.")
        return None

    history_str = ""
    if convo_history:
        history_str = "\n".join(convo_history[-5:])

    system_prompt = """
You are an advanced semantic intent extraction engine.

Your job is to analyze the user's question and extract the INTENT, ENTITY, and ATTRIBUTE
without using rigid keyword rules. You rely on meaning and context.

You MUST output ONLY a JSON object with this exact shape:

{
  "entity": str | null,
  "attribute": str | null,
  "intent_type": one of [
    "attribute_lookup",
    "fact_lookup",
    "definition",
    "opinion",
    "comparison",
    "recommendation",
    "action_request",
    "open_question",
    "financial_advice",
    "stock_recommendation",
    "news_query",
    "forecast",
    "calculation",
    "unknown"
  ],
  "topic": str | null,
  "requires_realtime": bool,
  "requires_web_search": bool
}

Guidelines:
- "attribute_lookup": User asks for a specific property (age, born year, founded date, net worth, CEO, population, etc.).
- "fact_lookup": General factual question about something (e.g. "Who is PV Sindhu?", "What is Python?").
- "definition": Asking for meaning/explanation of a concept.
- "comparison": Asking to compare two or more things.
- "recommendation": Asking for suggestions (movies, books, tools, etc.).
- "stock_recommendation": Asking which stocks to buy/sell/hold.
- "financial_advice": Asking what to do with money/investments in general.
- "news_query": Asking for the latest/ recent events about something or someone.
- "forecast": Asking about future prediction (price, release date, weather prediction, etc.).
- "action_request": User wants you to perform a concrete action or transformation (summarize, translate, rewrite, code, etc.).
- "open_question": Anything else that is broad and exploratory (how/why questions).
- "unknown": If you really cannot decide.

"requires_realtime" should be True for news, prices, live status, future dates, and stock/market queries.
"requires_web_search" should be True when local static knowledge is clearly insufficient.

Never add explanations. Never wrap JSON in backticks. Only output JSON.
"""

    user_prompt = f"""
User question:
\"\"\"{query}\"\"\"

Recent conversation (if any):
\"\"\"{history_str}\"\"\"
"""

    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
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

def score_snippets(query_emb: np.ndarray, snippets: List[str]) -> List[tuple[int, float]]:
    """
    Returns list of (index, similarity score).
    """
    if not snippets:
        return []

    emb = embeddings.embed_documents(snippets)
    emb = np.array(emb)

    sims = cosine_sim(query_emb, emb).reshape(-1)
    return list(enumerate(sims))


def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Final intent detector used by rag_core:
    - Uses spaCy as a quick heuristic.
    - Uses universal LLM-based parser as main source.
    - Returns (entity, attribute, intent_type) for backward compatibility.
    """
    q_low = query.lower().strip()

    # 1) quick spaCy guess
    spa_ent, spa_attr, spa_intent, spa_conf = parse_query_with_spacy_safe(query)

    # 2) universal LLM intent
    parsed = universal_intent_parse_llm(query, convo_history=convo_history)
    if parsed:
        ent = parsed.get("entity") or spa_ent
        attr = parsed.get("attribute") or spa_attr
        intent_type = parsed.get("intent_type") or spa_intent or "open_question"
        logging.debug(f"Universal intent parsed: {parsed}")
        return ent, attr, intent_type

    # 3) fallback to spaCy-only
    if spa_conf >= 0.6 and spa_intent:
        logging.debug(f"spaCy-only intent (conf={spa_conf:.2f}): entity={spa_ent}, attr={spa_attr}, intent={spa_intent}")
        return spa_ent, spa_attr, spa_intent

    logging.warning("Both universal LLM and spaCy intent parsing failed. Defaulting to 'open_question'.")
    return spa_ent, spa_attr, "open_question"

