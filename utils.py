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
import datetime as _dt
import logging
import threading
import asyncio
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait

import numpy as np
import httpx
import requests
from bs4 import BeautifulSoup

# Playwright for robust dynamic fetches (async)
from playwright.async_api import async_playwright

# sklearn used for lexical scoring fallback
from sklearn.feature_extraction.text import TfidfVectorizer

# local imports (adjust paths/names to your project)
import config
# Pure, dependency-light scoring helpers. Re-exported below so existing callers
# can keep importing them from utils.
from scoring import (
    distance_to_similarity,
    normalize_scores,
    normalize_intent,
    clean_attribute,
    is_time_sensitive,
    detect_country,
    region_for,
    region_description,
    looks_like_task_request, looks_like_advice_request, has_advice_target,
    is_cross_vendor_superlative,
    safety_topic, is_multi_part, looks_like_computation, looks_like_smalltalk,
    needs_source_breadth,
    clarifying_question,
    fix_query_year,
    extract_urls,
    looks_like_code,
    strip_code,
    code_technologies,
    code_spans,
    asks_about_whole_site,
    subject_of_task,
    name_specificity,
    variant_names,
    INTENT_TYPES,
)
from factory import (
    get_spacy_model,
    embeddings,
    EMBEDDING_DIM,
    llm_client,
    LLM_MODEL_NAME,
)

# -------------------------
# module-level state & constants
# -------------------------
_indexed_urls = set()
_indexed_urls_lock = threading.Lock()

def _supported_encodings() -> str:
    """
    Advertise ONLY the content encodings this interpreter can actually decode.

    Never hardcode this. `Accept-Encoding: gzip, deflate, br` was hardcoded, the
    `brotli` package was not installed, and httpx therefore could not decode a
    Brotli response — it handed back the raw compressed bytes as `.text`.
    Measured live on three unrelated sites: HTTP 200, 41,637 bytes of binary,
    `clean_html` returned "" because BeautifulSoup finds no tags in binary, all
    three fetch tiers "failed", and the answer was written from nothing. The
    only visible symptom was a vague answer, on a query whose sources were
    perfect. Most CDNs prefer Brotli, so this silently blanked a large fraction
    of the web.

    Asking for less than the server can give costs a few KB. Asking for
    something we cannot decode costs the entire page.
    """
    encodings = ["gzip", "deflate"]
    for module, token in (("brotli", "br"), ("brotlicffi", "br"),
                          ("zstandard", "zstd")):
        if token in encodings:
            continue
        try:
            __import__(module)
            encodings.append(token)
        except ImportError:
            pass
    return ", ".join(encodings)


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": _supported_encodings(),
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
def google_search_sync(query: str, max_results: int = 10,
                       country: Optional[str] = None,
                       date_restrict: Optional[str] = None) -> List[dict]:
    """
    Google Custom Search.

    `country` sets `gl`, which biases results to that region — without it a
    question about Indian mutual funds returned Vanguard and Forbes, US pages
    that match the words but cannot answer it.

    `date_restrict` sets Google's freshness filter ("d7", "m3", "y1"). A question
    about a specific recent month is unanswerable from pages written years ago,
    and the generic ever-green articles Google prefers crowd those pages out.
    """
    if not getattr(config, "GOOGLE_API_KEY", None) or not getattr(config, "CUSTOM_GOOGLE_CX", None):
        raise RuntimeError("Google API key / CX not configured")

    base = "https://www.googleapis.com/customsearch/v1"
    params = {
        "q": query,
        "key": config.GOOGLE_API_KEY,
        "cx": config.CUSTOM_GOOGLE_CX,
        "num": min(max_results, 10),
    }
    if country:
        params["gl"] = country
    if date_restrict:
        params["dateRestrict"] = date_restrict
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


def duckduckgo_search_sync(query: str, max_results: int = 10,
                           country: Optional[str] = None,
                           date_restrict: Optional[str] = None) -> List[dict]:
    """
    Free web search with no API key and no daily quota.

    Google CSE allows 100 queries/day on the free tier, which is a second
    ceiling on this product alongside the 200,000 LLM tokens/day (invariant 32)
    — and it is reached sooner, because every web-routed question spends one.
    DuckDuckGo has neither limit.

    Measured against the same queries Google was given:
        "next.js 14 performance optimization"  -> nextjs.org OFFICIAL DOCS first, 1.2s
        "hiring slowdown 2026 job market"      -> BambooHR State of Hiring, 2.8s
    The first of those is notable: grounding a framework question in the
    vendor's own documentation is exactly what was missing when the assistant
    recommended a deprecated Next.js API from memory.

    Returns the SAME shape as `google_search_sync` so the two are
    interchangeable. Degrades to [] if `ddgs` is not installed — it is an
    optional dependency and must never be load-bearing (invariant 7).
    """
    try:
        from ddgs import DDGS
    except ImportError:
        logging.debug("[SEARCH] ddgs not installed; DuckDuckGo unavailable.")
        return []

    kwargs = {"max_results": min(max_results, 20)}
    if country:
        # DDG regions are "<country>-<language>"; en is the right default for
        # this product, which answers in English everywhere.
        kwargs["region"] = f"{country.lower()}-en"
    # Google's dateRestrict is d7/m3/y1; DDG accepts only d/w/m/y. Map to the
    # coarsest unit that does not narrow further than asked.
    if date_restrict:
        unit = date_restrict[0].lower()
        if unit in ("d", "w", "m", "y"):
            kwargs["timelimit"] = unit

    try:
        with DDGS() as ddgs:
            rows = list(ddgs.text(query, **kwargs))
    except Exception as e:
        logging.warning(f"[SEARCH] DuckDuckGo failed: {e}")
        return []

    out = []
    for r in rows:
        link = r.get("href") or r.get("url")
        title = r.get("title") or ""
        snippet = r.get("body") or r.get("snippet") or ""
        if link and (snippet or title):
            out.append({
                "url": link,
                "snippet": snippet,
                "title": title,
                "display_link": re.sub(r"^https?://(www\.)?", "", link).split("/")[0],
            })
    return out


def web_search(query: str, max_results: int = 10,
               country: Optional[str] = None,
               date_restrict: Optional[str] = None) -> List[dict]:
    """
    Search the web through whichever provider is configured and available.

    `SEARCH_PROVIDER`:
        "auto"        Google first, DuckDuckGo when Google returns nothing
                      (quota exhausted, key missing, or a bad day). Default.
        "google"      Google only — fail rather than silently change source.
        "duckduckgo"  DuckDuckGo only. No API key needed at all.

    The fallback matters because Google's failure mode is silent: past 100
    queries a day it simply stops returning results, and every downstream stage
    then reports "nothing relevant found" as though the web had no answer.

    Every returned result carries a `provider` key naming who found it, so the
    caller can record it and the UI can show it. Without that the fallback is
    invisible: two identical-looking answers can come from different search
    engines, and "why did this answer change?" becomes unanswerable.
    """
    provider = (getattr(config, "SEARCH_PROVIDER", "auto") or "auto").lower()

    def tag(results: list, name: str) -> list:
        for r in results:
            r["provider"] = name
        if results:
            logging.info(f"[SEARCH] {len(results)} result(s) from {name}.")
        return results

    if provider == "duckduckgo":
        return tag(duckduckgo_search_sync(query, max_results, country, date_restrict),
                   "duckduckgo")

    results = []
    if provider in ("auto", "google"):
        try:
            results = google_search_sync(query, max_results, country, date_restrict)
        except Exception as e:
            logging.warning(f"[SEARCH] Google unavailable: {e}")
            results = []

    if results:
        return tag(results, "google")
    if provider == "google":
        logging.info("[SEARCH] Google returned nothing and provider is pinned to google.")
        return []

    logging.info("[SEARCH] Google returned nothing; falling back to DuckDuckGo.")
    return tag(duckduckgo_search_sync(query, max_results, country, date_restrict),
               "duckduckgo")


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
async def fetch_page_fast_async(url: str, allow_scrapingbee: bool = True,
                                timeout: float = 10.0) -> Tuple[str, str]:
    """
    Fast async fetch using httpx, optionally falling back to ScrapingBee.

    Set allow_scrapingbee=False for a strictly-bounded pass. The ScrapingBee
    fallback runs in a thread executor, and a thread cannot be cancelled: an
    enclosing asyncio.wait_for() stops awaiting but the ThreadPoolExecutor
    context manager still blocks until the request finishes, so the call
    overruns its nominal timeout (measured: a 12s bound taking 21s).

    Returns (url, cleaned_text) or (url, "") on failure.
    """
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=HEADERS, follow_redirects=True) as client:
            r = await client.get(url)
            if r.status_code == 200:
                # A PDF is not HTML and must not be handed to clean_html, which
                # finds no tags and returns "". Detected by magic number rather
                # than by URL suffix or Content-Type: plenty of PDFs are served
                # from extension-less URLs or mislabelled as octet-stream.
                if looks_like_pdf(r.content):
                    text = extract_pdf_text(r.content)
                    if text and len(text) > 80:
                        logging.info(f"[PDF] {len(text)} chars from {url}")
                        return url, text
                    return url, ""
                html = r.text or ""
                if html and len(html) > 800:
                    cleaned = clean_html(html)
                    if cleaned and len(cleaned) > 80:
                        return url, cleaned
            # If blocked/403 or small content, fall through to scrapingbee fallback
    except Exception as e:
        logging.debug(f"fetch_page_fast_async primary httpx failed for {url}: {e}")

    if not allow_scrapingbee:
        return url, ""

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
            # Block heavy resources to speed up the fetch, but NOT "script":
            # Playwright is only used as the fallback for pages that httpx
            # already failed to extract, i.e. JavaScript-rendered pages. Aborting
            # script requests stops that JS from running, so the page returns the
            # same empty shell httpx got and the slow path buys nothing.
            async def route_cb(route, request):
                if request.resource_type in ("image", "stylesheet", "media", "font", "manifest"):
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
# id/class/role values that mark site chrome rather than article content.
_CHROME_RE = re.compile(
    r"(^|[-_ ])(nav|navbar|menu|topbar|header|footer|sidebar|side-bar|breadcrumb|"
    r"cookie|consent|banner|advert|\bads?\b|promo|subscribe|newsletter|social|share|"
    r"related|recommend|widget|toolbar|pagination|modal|popup|drawer|offcanvas|"
    r"login|signup|sign-up|skip-link)([-_ ]|$)",
    re.I,
)

# Structural elements are never site chrome. A class on <body> describes the
# PAGE; it does not make the page a navigation menu. Observed: `<body
# class="no-js no-ads no-panels articlepage">` was decomposed as an
# advertisement, taking 234,833 characters of article with it.
_NEVER_CHROME = frozenset({"html", "body", "main", "article"})

# "no-ads", "hide-banner", "without-sidebar" are the page saying it does NOT
# have that thing. Matching them removes exactly the content they promise.
_NEGATED_CHROME_RE = re.compile(
    r"(^|[-_ ])(no|not|non|hide|hidden|without|disable[d]?|skip)[-_]"
    r"(nav|navbar|menu|topbar|header|footer|sidebar|breadcrumb|cookie|consent|"
    r"banner|advert|ads?|promo|subscribe|newsletter|social|share|related|"
    r"recommend|widget|toolbar|pagination|modal|popup|drawer|offcanvas)",
    re.I,
)

# Heading level per tag, so `clean_html` can emit markdown rather than
# flattening every heading into anonymous prose.
_HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5}

_BOILERPLATE_PHRASES = (
    "cookie", "subscribe", "terms of", "privacy polic", "advertisement",
    "careers", "all rights reserved", "sign up", "log in", "login",
)


def _attr_text(el) -> str:
    parts = []
    for attr in ("id", "class", "role", "aria-label", "data-testid"):
        v = el.get(attr)
        if not v:
            continue
        parts.append(" ".join(v) if isinstance(v, list) else str(v))
    return " ".join(parts)


def _link_density(el) -> float:
    """Fraction of an element's text that sits inside links. Nav is ~1.0."""
    text = el.get_text(" ", strip=True)
    if not text:
        return 1.0
    linked = " ".join(a.get_text(" ", strip=True) for a in el.find_all("a"))
    return len(linked) / max(len(text), 1)


def _table_to_text(table) -> str:
    """Render a table as pipe-separated rows, preserving the data grid."""
    rows = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def looks_like_pdf(data) -> bool:
    """Does this payload start with the PDF magic number?"""
    if isinstance(data, str):
        data = data.encode("latin-1", errors="ignore")
    return bool(data) and data[:5].startswith(b"%PDF")


def extract_pdf_text(data: bytes, max_pages: int = None) -> str:
    """
    Readable text from a PDF, as markdown-ish blocks.

    The pipeline could only ever read HTML. Measured on a 764,470-byte WHO
    situation report: `clean_html` returned 0 characters, so the document was
    unindexable — and the documents a company most wants answered from are
    rarely web pages. Datasheets, regulatory filings, price lists, safety data
    sheets and SOPs are all PDFs.

    `pypdf` is pure Python and MIT, so it adds no system dependency and nothing
    to install on a client's Windows box — which matters when the product ships
    as one container per customer.

    Never raises: a corrupt or encrypted PDF yields "" and the caller treats it
    as an unreadable page, the same as any other fetch failure (invariant 7).
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        logging.debug("[PDF] pypdf not installed; PDFs cannot be read.")
        return ""

    import io as _io
    limit = max_pages or getattr(config, "PDF_MAX_PAGES", 60)
    try:
        reader = PdfReader(_io.BytesIO(data))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")          # many PDFs are "encrypted" with no password
            except Exception:
                logging.info("[PDF] Encrypted and no password; skipping.")
                return ""
        pages = reader.pages[:limit]
    except Exception as e:
        logging.warning(f"[PDF] Could not open: {e}")
        return ""

    blocks: List[str] = []
    for i, page in enumerate(pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception:
            continue
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) < 30:
            continue                        # a scanned page with no text layer
        # Page markers give a citable location and give the splitter a natural
        # boundary, the same job headings do for HTML.
        blocks.append(f"## Page {i}\n{text}")

    out = "\n\n".join(blocks)
    if not out:
        logging.info("[PDF] No text layer found — likely a scan; OCR would be needed.")
    return out


def looks_like_html(text: str) -> bool:
    """
    Is this actually markup, or bytes that merely arrived where markup was expected?

    Distinguishes a real page from an undecoded Brotli/zstd body, a PDF, or an
    image served with a 200. Two independent signals: markup must be present,
    and the text must be mostly printable — decompression failures produce
    high-entropy binary, which is what makes them recognisable without knowing
    the encoding that was used.
    """
    if not text:
        return False
    head = text[:4000]
    if "<" not in head or ">" not in head:
        return False
    printable = sum(1 for ch in head if ch.isprintable() or ch in "\r\n\t")
    return printable / len(head) > 0.9


def clean_html(html: str) -> str:
    """
    Extract readable content from a page.

    Three things the previous version got wrong, all observed live on a
    "best mutual funds" page:

    * Navigation survived. The page had no <nav> element, so stripping tag names
      missed it entirely and the menu came through as <li> text. The answer then
      "listed" nav links — "Invest in World's Best Brands", "Mutual Funds Better
      Than FD" — as if they were funds. Chrome is now removed by id/class/role
      pattern AND by link density, which catches menus regardless of markup.
    * Tables were dropped. `find_all` never looked at <table>, so every price
      table, fund list and comparison grid — exactly the data these questions
      need — was discarded. Tables are now rendered as pipe-separated rows.
    * Nested containers were extracted repeatedly: matching `section` and
      `article` as well as their inner `p`/`li` duplicated the same text several
      times, wasting the context budget. Output is now de-duplicated.
    """
    if not html:
        return ""
    if not looks_like_html(html):
        # Undecoded compressed bytes, a PDF, or a binary body served as 200.
        # Parsing it yields no tags and an empty string, which reads downstream
        # exactly like "this page had no content" — so the real cause (a
        # Content-Encoding we could not decode) stayed invisible through three
        # tiers of fetch escalation. Say so instead.
        logging.warning("[CLEAN] Response is not HTML (%d chars, no markup); "
                        "check Content-Encoding support.", len(html))
        return ""
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return ""

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form",
                     "noscript", "svg", "button", "select", "iframe", "template"]):
        try:
            tag.decompose()
        except Exception:
            pass

    # Remove containers whose id/class/role marks them as site chrome.
    #
    # Two guards, both from the same live failure. Smashing Magazine serves
    # `<body class="no-js no-ads no-panels articlepage">`: the pattern matched
    # "-ads" inside "no-ads" — a NEGATION, the page declaring it has no ads —
    # and decomposed the entire body. 234,833 characters of article became "".
    #
    #   1. Structural elements are never chrome. A class on <body> or <main>
    #      describes the page; it does not make the page a menu.
    #   2. A chrome word preceded by a negation is not a chrome marker.
    before_chars = len(soup.get_text(" ", strip=True))
    for el in soup.find_all(attrs={"class": True}) + soup.find_all(attrs={"id": True}):
        try:
            if el.name in _NEVER_CHROME:
                continue
            attrs = _attr_text(el)
            if _CHROME_RE.search(attrs) and not _NEGATED_CHROME_RE.search(attrs):
                el.decompose()
        except Exception:
            continue

    # Safety net: chrome removal is heuristic, and a heuristic that can delete
    # a whole page must be able to notice it did. Any pattern precise enough to
    # be useful will eventually match something structural on some site.
    after_chars = len(soup.get_text(" ", strip=True))
    if before_chars > 1000 and after_chars < before_chars * 0.15:
        logging.warning(
            "[CLEAN] Chrome removal deleted %d%% of the page; falling back to "
            "the unstripped document.",
            round(100 * (1 - after_chars / max(before_chars, 1))))
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                         "form", "noscript", "svg", "button", "select",
                         "iframe", "template"]):
            try:
                tag.decompose()
            except Exception:
                pass

    root = soup.find("main") or soup.find("article") or soup.body or soup
    if root is None:
        return ""

    blocks: List[str] = []

    # Tables first, then remove them so their cells are not re-extracted below.
    for table in root.find_all("table"):
        try:
            rendered = _table_to_text(table)
            if rendered and len(rendered) > 40:
                blocks.append(rendered)
            table.decompose()
        except Exception:
            continue

    # Leaf-ish text blocks only — no section/article, which just duplicate children.
    for el in root.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "dd", "blockquote"]):
        try:
            text = el.get_text(" ", strip=True)
            if not text:
                continue
            words = text.split()
            lower = text.lower()

            if any(p in lower for p in _BOILERPLATE_PHRASES):
                continue

            # HEADINGS are kept as markdown, and kept even when short.
            #
            # Two things were being thrown away. A heading is usually a few
            # words, so the "too short unless it carries a number" rule below
            # discarded most of them — and with them the only signal of what
            # section a chunk belongs to. And the level was flattened anyway,
            # so a splitter could not break on sections and a chunk could not
            # say where it came from. Emitting "## Dosage" costs three
            # characters and gives the reader, the model and the splitter the
            # document's structure back.
            if el.name in _HEADING_LEVELS:
                blocks.append(f"{'#' * _HEADING_LEVELS[el.name]} {text}")
                continue

            # Keep a short line only when it carries a number (a data point).
            if len(words) < 5:
                if len(words) >= 2 and getattr(config, "NUMBER_REGEX", None) \
                        and config.NUMBER_REGEX.search(text):
                    blocks.append(text)
                continue

            # Link-dense list items are menus. Keep them only if they also carry
            # figures, since a fund/stock row is often a link plus its numbers.
            if el.name == "li" and _link_density(el) > 0.6:
                has_number = bool(getattr(config, "NUMBER_REGEX", None)
                                  and config.NUMBER_REGEX.search(text))
                if not has_number:
                    continue

            blocks.append(text)
        except Exception:
            continue

    # The page TITLE, first, as an H1.
    #
    # It was discarded entirely, and it is the single best identifier a page
    # has: "NAT B: High Strength B Complex for Vitality & Wellness" names the
    # product, its category and its purpose in eight words. Without it,
    # `retrieval.chunk_header` had to GUESS the name from the URL slug, and the
    # lexical channel had no product name to match — which is why "gofen"
    # appeared in zero of 757 chunks while its product page was indexed
    # (invariant 44). Putting it in the TEXT, rather than only in metadata,
    # means BM25 can match it too.
    title = ""
    try:
        if soup.title:
            title = soup.title.get_text(" ", strip=True)
            # Strip the site suffix CMSes append: "Product | Brand" -> "Product".
            title = re.split(r"\s+[|–—-]\s+", title)[0].strip()
    except Exception:
        title = ""
    if title and not any(b.lstrip("# ").lower().startswith(title.lower()[:24])
                         for b in blocks[:3]):
        blocks.insert(0, f"# {title}")

    # De-duplicate while preserving order: repeated nav blocks are common.
    seen, out = set(), []
    for b in blocks:
        key = " ".join(b.lower().split())[:160]
        if key in seen:
            continue
        seen.add(key)
        out.append(b)

    return "\n\n".join(out)


def looks_like_boilerplate(text: str, min_prose_chars: int = 500) -> bool:
    """
    True when extracted text is mostly navigation/labels rather than content.

    A JS-rendered page often returns a large amount of *chrome* through a plain
    HTTP fetch — one measured page yielded 16,225 characters that were almost
    entirely menu items. Judging fetch success by length alone let that count as
    a win, so the fetcher never escalated to the renderer that would have
    returned the real data. Prose lines (12+ words) are the signal that a page
    actually said something.
    """
    if not text or not text.strip():
        return True
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return True
    prose_chars = sum(len(l) for l in lines if len(l.split()) >= 12)
    # A data table is legitimate content even without prose sentences.
    table_rows = sum(1 for l in lines if l.count("|") >= 2)
    if table_rows >= 3:
        return False
    return prose_chars < min_prose_chars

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

_SITEMAP_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.IGNORECASE)
_ROBOTS_SITEMAP_RE = re.compile(r"^\s*sitemap:\s*(\S+)", re.IGNORECASE | re.MULTILINE)


def _same_site(url: str, root_host: str) -> bool:
    try:
        host = httpx.URL(url).host.lower()
    except Exception:
        return False
    host = host[4:] if host.startswith("www.") else host
    return host == root_host or host.endswith("." + root_host)


def discover_site_urls(base_url: str, limit: int = 12, timeout: float = 12.0) -> List[str]:
    """
    Find the main pages of a site, best source first.

    A question about "our website" cannot be answered from the homepage alone —
    the products, the about page and the contact details all live elsewhere. The
    site's own sitemap is the cheapest reliable index of what exists, so try:

        robots.txt  ->  Sitemap: lines
        /sitemap.xml, /sitemap_index.xml, /sitemap-index.xml
        homepage    ->  same-site links (fallback when there is no sitemap)

    Returns absolute, same-site URLs with the homepage first. Never raises: a
    site with no sitemap simply yields fewer pages.
    """
    try:
        root = httpx.URL(base_url if "://" in base_url else f"https://{base_url}")
        origin = f"{root.scheme}://{root.host}"
        root_host = root.host.lower()
        root_host = root_host[4:] if root_host.startswith("www.") else root_host
    except Exception as e:
        logging.warning(f"[SITE] Bad base URL {base_url!r}: {e}")
        return []

    found: List[str] = [origin + "/"]
    sitemaps: List[str] = []

    with httpx.Client(timeout=timeout, headers=HEADERS, follow_redirects=True) as client:
        try:
            r = client.get(f"{origin}/robots.txt")
            if r.status_code == 200:
                sitemaps += _ROBOTS_SITEMAP_RE.findall(r.text or "")
        except Exception as e:
            logging.debug(f"[SITE] robots.txt unavailable: {e}")

        for path in ("/sitemap.xml", "/sitemap_index.xml", "/sitemap-index.xml"):
            if len(sitemaps) >= 3:
                break
            sitemaps.append(origin + path)

        seen_maps = set()
        # One level of sitemap-index nesting: an index lists child sitemaps,
        # and the page URLs live in those children.
        for depth in range(2):
            next_round: List[str] = []
            for sm in sitemaps:
                if sm in seen_maps or len(found) >= limit:
                    continue
                seen_maps.add(sm)
                try:
                    r = client.get(sm)
                    if r.status_code != 200 or "<loc" not in (r.text or "").lower():
                        continue
                    locs = _SITEMAP_LOC_RE.findall(r.text)
                    logging.info(f"[SITE] {sm} -> {len(locs)} entries")
                    for loc in locs:
                        if loc.lower().endswith(".xml"):
                            next_round.append(loc)
                        elif _same_site(loc, root_host) and loc not in found:
                            found.append(loc)
                            if len(found) >= limit:
                                break
                except Exception as e:
                    logging.debug(f"[SITE] sitemap {sm} failed: {e}")
            sitemaps = next_round
            if not sitemaps or len(found) >= limit:
                break

        # No sitemap: fall back to same-site links on the homepage.
        if len(found) <= 1:
            try:
                r = client.get(origin + "/")
                if r.status_code == 200:
                    soup = BeautifulSoup(r.text or "", "html.parser")
                    for a in soup.find_all("a", href=True):
                        href = a["href"].split("#")[0].strip()
                        if not href or href.startswith(("mailto:", "tel:", "javascript:")):
                            continue
                        absolute = str(httpx.URL(origin + "/").join(href))
                        if _same_site(absolute, root_host) and absolute not in found:
                            found.append(absolute)
                            if len(found) >= limit:
                                break
                    logging.info(f"[SITE] No sitemap; took {len(found) - 1} homepage links.")
            except Exception as e:
                logging.debug(f"[SITE] homepage link scan failed: {e}")

    return found[:limit]


def _quiet_connection_reset(loop, context):
    """
    Swallow the Windows proactor's post-close socket noise.

    On Windows, when a remote host drops a connection, asyncio's proactor tries
    to shut down an already-closed socket and reports it through the loop's
    exception handler:

        _ProactorBasePipeTransport._call_connection_lost
        ConnectionResetError: [WinError 10054] An existing connection was
        forcibly closed by the remote host

    Nothing is broken — the fetch already succeeded or already failed and was
    handled — but an unhandled traceback in the console looks like a crash. We
    cannot switch to the selector loop instead, because Playwright needs the
    proactor for subprocess support.
    """
    exc = context.get("exception")
    if isinstance(exc, (ConnectionResetError, ConnectionAbortedError)):
        logging.debug(f"Ignoring benign socket teardown: {exc}")
        return
    loop.default_exception_handler(context)


def _run_async(coro):
    """Run a coroutine from sync code, tolerating an already-running loop."""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        loop.set_exception_handler(_quiet_connection_reset)
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.close()
        except Exception:
            pass


async def _fetch_many_fast_async(urls: List[str], timeout: int) -> List[Tuple[str, str]]:
    """Strictly-bounded httpx pass for every URL, concurrently. No ScrapingBee."""
    async def one(u: str) -> Tuple[str, str]:
        try:
            return await asyncio.wait_for(
                fetch_page_fast_async(u, allow_scrapingbee=False, timeout=timeout),
                timeout=timeout + 1,
            )
        except Exception as e:
            logging.debug(f"fast fetch failed for {u}: {e}")
            return u, ""
    return list(await asyncio.gather(*[one(u) for u in urls]))


async def _fetch_many_playwright_async(urls: List[str], timeout: int) -> List[Tuple[str, str]]:
    """
    Playwright for every URL using ONE shared browser.

    The old path called fetch_page_robust_sync per URL, and each call launched
    and tore down its own Chromium instance — the dominant cost in a slow query
    (32s for five pages). One browser with a context per page is far cheaper.
    """
    results: List[Tuple[str, str]] = []
    try:
        async with async_playwright() as p:
            # --disable-http2: some sites (nseindia.com) fail every navigation
            # with net::ERR_HTTP2_PROTOCOL_ERROR against Chromium's HTTP/2 stack
            # while serving HTTP/1.1 fine.
            # --disable-blink-features=AutomationControlled hides the most
            # obvious automation flag at negligible cost.
            browser = await p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-http2",
                      "--disable-blink-features=AutomationControlled"],
            )
            try:
                async def one(u: str) -> Tuple[str, str]:
                    ctx = page = None
                    try:
                        ctx = await browser.new_context(
                            user_agent=HEADERS["User-Agent"],
                            viewport={"width": 1440, "height": 900},
                            locale="en-US",
                            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
                        )
                        page = await ctx.new_page()

                        async def route_cb(route, request):
                            # Block heavy assets but NOT scripts: these pages are
                            # here precisely because they need JS to render.
                            if request.resource_type in ("image", "stylesheet", "media", "font", "manifest"):
                                await route.abort()
                            else:
                                await route.continue_()

                        await page.route("**/*", route_cb)
                        await page.goto(u, wait_until="domcontentloaded", timeout=timeout * 1000)
                        # Wait for a content element, then a brief settle for
                        # client-rendered tables. Deliberately NOT "networkidle":
                        # measured a 30s timeout and a 101s hang on sites that
                        # keep connections open, for no extra content.
                        try:
                            await page.wait_for_selector("table, main, article, p, h1, h2",
                                                         timeout=6000)
                        except Exception:
                            pass
                        await page.wait_for_timeout(1200)
                        html = await page.content()
                        return u, (clean_html(html) if html else "")
                    except Exception as e:
                        logging.debug(f"playwright fetch failed for {u}: {e}")
                        return u, ""
                    finally:
                        for closer in (page, ctx):
                            try:
                                if closer:
                                    await closer.close()
                            except Exception:
                                pass

                results = list(await asyncio.gather(*[one(u) for u in urls]))
            finally:
                try:
                    await browser.close()
                except Exception:
                    pass
    except Exception as e:
        logging.warning(f"Playwright batch failed: {e}")
    return results


def _fetch_many_scrapingbee(urls: List[str], timeout: int) -> List[Tuple[str, str]]:
    """
    ScrapingBee for several URLs, with a hard wall-clock bound.

    ScrapingBee is a blocking `requests` call, so it runs in threads. Threads
    cannot be cancelled, and a normal `with ThreadPoolExecutor(...)` block waits
    for every worker on exit — which is how a nominal 12s bound previously took
    21s. `wait(timeout=...)` collects whatever finished and
    `shutdown(wait=False, cancel_futures=True)` abandons the stragglers instead
    of blocking on them.
    """
    key = getattr(config, "SCRAPINGBEE_API_KEY", None) or os.getenv("SCRAPINGBEE_API_KEY")
    if not key or not urls:
        return []

    def _one(u: str) -> Tuple[str, str]:
        try:
            html = fetch_via_scrapingbee_sync(u, api_key=key, render_js=True, timeout=timeout)
            return u, (clean_html(html) if html else "")
        except Exception as e:
            logging.debug(f"scrapingbee failed for {u}: {e}")
            return u, ""

    out: List[Tuple[str, str]] = []
    ex = ThreadPoolExecutor(max_workers=min(5, len(urls)))
    try:
        futures = [ex.submit(_one, u) for u in urls]
        done, not_done = futures_wait(futures, timeout=timeout)
        for f in done:
            try:
                u, t = f.result()
                if t and t.strip():
                    out.append((u, t))
            except Exception:
                pass
        for f in not_done:
            f.cancel()
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return out


def fetch_pages_parallel(urls: List[str], max_workers: int = 5, timeout: int = 25,
                         min_pages: int = 2,
                         report: Optional[dict] = None) -> List[Tuple[str, str]]:
    """
    Fetch URLs concurrently, cheapest method first, stopping as soon as we have
    enough usable pages.

      1. httpx for everything at once — a few seconds, handles static sites.
      2. ScrapingBee for the failures — renders JS and gets past bot protection,
         which plain httpx cannot (most finance/market pages need this).
      3. Playwright for whatever still failed — one shared browser.

    Tiers 2 and 3 run only while we are still short of `min_pages`. Launching a
    browser to rescue an empty result set is worth it; doing so to add a fifth
    source when four already answered the question is not. This ordering is the
    single biggest latency lever in the live web path.
    """
    if not urls:
        return []

    t0 = time.time()
    ok: List[Tuple[str, str]] = []
    # url -> "ok" | "failed" | "skipped". "skipped" means we stopped escalating
    # because we already had enough pages, NOT that the domain is unreachable —
    # callers learning source quality must not treat the two the same.
    outcome = {u: "failed" for u in urls}

    def _usable(text: str) -> bool:
        """
        A fetch counts as successful only if it returned real content.

        A JS-rendered page frequently returns a large block of navigation text
        over plain HTTP. Treating that as a win (it is long!) stopped the
        escalation to ScrapingBee/Playwright that would have rendered the actual
        data, and the nav items then surfaced in answers as if they were facts.
        """
        return bool(text and text.strip()) and not looks_like_boilerplate(text)

    fast = _run_async(_fetch_many_fast_async(urls, timeout=min(timeout, 8)))
    ok += [(u, t) for u, t in fast if _usable(t)]
    failed = [u for u, t in fast if not _usable(t)]
    rejected = sum(1 for u, t in fast if t and t.strip() and not _usable(t))
    logging.info(f"[FETCH] httpx: {len(ok)}/{len(urls)} usable in {time.time() - t0:.1f}s"
                 + (f" ({rejected} rejected as boilerplate)" if rejected else ""))

    if failed and len(ok) < min_pages:
        t1 = time.time()
        sb = [(u, t) for u, t in _fetch_many_scrapingbee(failed, timeout=min(timeout, 15))
              if _usable(t)]
        got = {u for u, _ in sb}
        ok += sb
        failed = [u for u in failed if u not in got]
        if sb or failed:
            logging.info(f"[FETCH] scrapingbee: +{len(sb)} in {time.time() - t1:.1f}s "
                         f"({len(ok)} usable, {len(failed)} still failing)")

    if failed and len(ok) < min_pages:
        t2 = time.time()
        slow = _run_async(_fetch_many_playwright_async(failed, timeout=min(timeout, 20)))
        got = [(u, t) for u, t in slow if _usable(t)]
        ok += got
        logging.info(f"[FETCH] playwright: +{len(got)} in {time.time() - t2:.1f}s")
    elif failed:
        # Not retried, so nothing was learned about these domains.
        logging.info(f"[FETCH] {len(ok)} pages already usable; not escalating {len(failed)} failure(s)")
        for u in failed:
            outcome[u] = "skipped"

    for u, _ in ok:
        outcome[u] = "ok"
    if report is not None:
        report.update(outcome)

    logging.info(f"[FETCH] {len(ok)} page(s) in {time.time() - t0:.1f}s total")
    return ok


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

    # The enum below used to be a literal "[...]" placeholder, which meant the
    # model was never told which labels were valid and invented its own on every
    # call. Because rag_core routes on exact string matches, that made routing
    # effectively random. Keep this list in sync with INTENT_TYPES.
    system_prompt = (
        "You are a precise query-understanding engine for a retrieval system.\n"
        "Return ONLY a JSON object, no prose, with exactly these keys:\n"
        "{\n"
        '  "entity": string | null,          // the single main subject, resolved against the conversation\n'
        '  "attribute": string | null,       // the specific property asked for, else null\n'
        '  "intent_type": string,            // MUST be exactly one of the values listed below\n'
        '  "topic": string | null,           // short search-friendly topic phrase\n'
        '  "requires_realtime": boolean,     // true if the answer changes day to day\n'
        '  "search_query": string            // the best Google query to answer this\n'
        "}\n\n"
        "intent_type MUST be exactly one of:\n"
        '  "attribute_lookup"  - one specific fact about one named entity (age, CEO, spouse, price, founded)\n'
        '  "fact_lookup"       - a short standalone fact not tied to one named entity\n'
        '  "definition"        - "what is X" / "explain X"\n'
        '  "comparison"        - "X vs Y" / "which is better"\n'
        '  "recommendation"    - "best X" / "which should I choose"\n'
        '  "news_query"        - recent events, "latest", "today", "this year"\n'
        '  "how_to"            - procedural instructions the USER will follow\n'
        '  "task_request"      - the user wants something PRODUCED for them: write, draft,\n'
        '                        create, plan or design an email, campaign, strategy, post\n'
        '  "advice_request"    - the user wants RECOMMENDATIONS about something that already\n'
        '                        exists: what to add, improve, change or fix on a page,\n'
        '                        product or process. "how can we increase engagement",\n'
        '                        "what features should we add", "suggest ways to ...".\n'
        '                        The retrieved pages are the SITUATION, not the answer.\n'
        '  "open_question"     - anything else\n\n'
        "Rules:\n"
        "- Resolve pronouns (he/she/it/they) using the recent conversation.\n"
        "- attribute is non-null ONLY for attribute_lookup.\n"
        "- search_query must be a standalone query that works with no conversation context.\n"
        "\n"
        "search_query is the hardest field. Get it right:\n"
        "- It is the text a DOCUMENT that answers this would contain — not the "
        "user's question reworded. A search engine matches documents, not questions.\n"
        "- Use the CONVENTIONAL term for the concept, not the user's wording. People "
        "describe things loosely; the pages that answer them use the standard term. "
        "If the user's phrasing is ambiguous or informal, translate it.\n"
        "- Drop question framing entirely: no 'why', 'how come', 'is there', 'can you'.\n"
        "- A question about something being ABSENT, MISSING, DELAYED or NOT WORKING "
        "must search for the POSITIVE topic plus an analysis word. Nothing is written "
        "about an absence; the analysis lives under the topic itself.\n"
        f"- TODAY IS {_dt.date.today().isoformat()}. Never invent a year. Use a year "
        f"ONLY if the user gave one, or if the question means 'now' — and then it is "
        f"{_dt.date.today().year}, not a year from your training data. A stale year in "
        f"the query returns stale pages, which is worse than no year at all.\n"
        "\n"
        "Examples of the transformation:\n"
        '  "why there are no job calls in year 2026?"\n'
        '      BAD  "why are there no job calls in 2026"  (returns job boards)\n'
        '      GOOD "hiring slowdown 2026 job market trends"\n'
        '  "why is my internet so slow lately"\n'
        '      GOOD "common causes of slow home internet speed"\n'
        '  "how come nobody talks about X anymore"\n'
        '      GOOD "X decline in popularity analysis"\n'
    )

    user_prompt = (
        f'User question:\n"""{query}"""\n\n'
        f'Recent conversation:\n"""{history_str}"""'
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        # Goes through the shared pool: JSON-mode fallback, per-model quota
        # cooldowns and failover all live in llm.py. This call used to retry on
        # ANY exception, so a 429 here fired a second request immediately and
        # never tried the other models.
        from llm import chat as _llm_chat
        completion = _llm_chat(messages, temperature=0.0, max_tokens=300, json_mode=True)

        text = (completion.choices[0].message.content or "").strip()
        parsed = _safe_extract_json(text)
        if not parsed:
            return None

        parsed["intent_type"] = normalize_intent(parsed.get("intent_type"))
        # attribute is only meaningful for attribute_lookup
        if parsed["intent_type"] != "attribute_lookup":
            parsed["attribute"] = None
        return parsed
    except Exception as e:
        logging.warning(f"Universal intent LLM parse failed: {e}")
        return None

_SUPERLATIVE_RE = re.compile(
    r"(best|top|highest|greatest|worst|lowest|cheapest|fastest|most|leading|"
    r"recommend|which .{0,30}(should|is better|are better))", re.IGNORECASE)


def _looks_superlative(query: str) -> bool:
    """'best X', 'top X', 'which should I' — an open ranking, not a single fact."""
    return bool(_SUPERLATIVE_RE.search(query or ""))


def detect_intent_full(query: str, convo_history: Optional[List[str]] = None) -> dict:
    """
    Full intent record. Always returns a dict with a valid canonical intent_type
    and a usable search_query, even when spaCy and the LLM are both unavailable.
    """
    spa_ent, spa_attr, spa_intent, spa_conf = parse_query_with_spacy_safe(query)
    parsed = universal_intent_parse_llm(query, convo_history=convo_history)

    if parsed:
        intent_type = normalize_intent(parsed.get("intent_type"))
        entity = parsed.get("entity") or spa_ent
        attribute = clean_attribute(parsed.get("attribute"))
        if intent_type == "attribute_lookup" and not attribute:
            attribute = clean_attribute(spa_attr)

        # A request to PRODUCE something is never a lookup. Seen live: "help me
        # create an online digital campaign for NAT B" was classified
        # attribute_lookup, whose shape caps the answer at two sentences — so a
        # campaign brief came back as two lines of generic marketing advice.
        # `how_to` and `recommendation` are in this list because a production
        # request phrased as a procedure is still a production request.
        # Observed: "we have to plan online digital campaign for NAT B ... how
        # we can proceed it?" classified as how_to, so the deterministic
        # research-the-SUBJECT path (invariant 38) never ran — it searched
        # "how to plan an online digital campaign" and returned HBS, Adobe and
        # GoDaddy marketing blogs, then wrote a plan describing the product
        # with a competitor's positioning. `looks_like_task_request` requires a
        # production verb AND a deliverable noun, so "how do I install Python"
        # is unaffected.
        if looks_like_task_request(query) and intent_type in (
                "attribute_lookup", "fact_lookup", "open_question", "definition",
                "how_to", "recommendation"):
            logging.debug(f"{intent_type} overridden to task_request")
            intent_type, attribute = "task_request", None

        # A request for RECOMMENDATIONS is never a lookup either, and the
        # consequence is worse: a lookup shape carries "use only the context and
        # stop if it does not answer", so "what features can we add to this page
        # to collect first-party data" was answered with "the provided sources do
        # not contain information on UI/UX principles". The page is the thing
        # being advised on; it was never going to discuss its own design.
        elif looks_like_advice_request(query) and intent_type in (
                "attribute_lookup", "fact_lookup", "open_question", "definition",
                "how_to"):
            logging.debug(f"{intent_type} overridden to advice_request")
            intent_type, attribute = "advice_request", None

        # DEMOTION, not just promotion. The override above only ever promotes,
        # so a wrong `advice_request` from the model stood unchallenged — and
        # that intent switches the grounding contract, lowers the relevance bar
        # and selects a shape that opens by describing "what the page does
        # today". Asked "what should I do to control diabetes", the model
        # labelled it advice_request, an ibuprofen product page cleared the
        # lowered bar, and the answer was a plan for adding a
        # "Diabetes-Friendly Lifestyle" section to that page.
        #
        # Advice needs something to be about: a URL, pasted code, a named
        # product, or a possessive pointing at one. Personal and general
        # guidance has none of those and is a how_to.
        if intent_type == "advice_request" and not has_advice_target(query):
            logging.info("advice_request without a target -> how_to "
                         "(nothing concrete to advise about)")
            intent_type = "how_to"

        # An "attribute lookup" with no real attribute is not one. Seen live:
        # "which is best mutual funds ... in July 2026" came back as
        # attribute_lookup with attribute="which", which capped the answer at two
        # sentences and skipped the web entirely.
        if intent_type == "attribute_lookup" and not attribute:
            intent_type = "recommendation" if _looks_superlative(query) else "open_question"
            logging.debug(f"attribute_lookup without a real attribute -> {intent_type}")

        # The model's own realtime flag is unreliable; a deterministic check on
        # the query text overrides it upward (never downward).
        realtime = bool(parsed.get("requires_realtime")) or is_time_sensitive(query)

        search_query = parsed.get("search_query") or parsed.get("topic") or query
        # Models date-stamp queries from their training data; a stale year
        # sends the search into the past and the results are then discarded
        # by the relevance gate — the same dead end as no search, reached
        # more expensively. A year the USER gave is always kept.
        if isinstance(search_query, str):
            search_query = fix_query_year(search_query, query) or query
        result = {
            "entity": entity,
            "attribute": attribute,
            "intent_type": intent_type,
            "topic": parsed.get("topic"),
            "requires_realtime": realtime,
            "search_query": search_query if isinstance(search_query, str) and search_query.strip() else query,
        }
        logging.debug(f"Intent (LLM): {result}")
        return result

    # LLM unavailable or unparseable -> fall back to spaCy, then to a safe default.
    intent_type = normalize_intent(spa_intent) if (spa_conf >= 0.6 and spa_intent) else "open_question"
    if looks_like_task_request(query):
        intent_type = "task_request"
    elif looks_like_advice_request(query):
        intent_type = "advice_request"
    attribute = clean_attribute(spa_attr) if intent_type == "attribute_lookup" else None
    if intent_type == "attribute_lookup" and not attribute:
        intent_type = "recommendation" if _looks_superlative(query) else "open_question"
    result = {
        "entity": spa_ent,
        "attribute": attribute,
        "intent_type": intent_type,
        "topic": None,
        "requires_realtime": is_time_sensitive(query),
        "search_query": query,
    }
    logging.debug(f"Intent (fallback, spacy_conf={spa_conf:.2f}): {result}")
    return result


def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Backwards-compatible 3-tuple wrapper around detect_intent_full."""
    r = detect_intent_full(query, convo_history=convo_history)
    return r["entity"], r["attribute"], r["intent_type"]

# -------------------------
# convenience exports
# -------------------------
__all__ = [
    "google_search_sync", "google_search_async",
    "fetch_via_scrapingbee_sync",
    "fetch_page_fast_async", "fetch_page_robust_async", "fetch_page_robust_sync",
    "fetch_page_sync", "fetch_page", "fetch_pages_parallel",
    "clean_html", "looks_like_boilerplate", "embed_texts", "embed_query_text", "cosine_sim",
    "distance_to_similarity", "normalize_scores",
    "_lexical_score",
    "parse_query_with_spacy_safe", "universal_intent_parse_llm",
    "detect_intent_dynamic", "detect_intent_full", "normalize_intent",
    "clean_attribute", "is_time_sensitive", "detect_country",
    "looks_like_task_request", "looks_like_advice_request", "has_advice_target", "is_cross_vendor_superlative",
    "safety_topic", "is_multi_part", "looks_like_computation", "looks_like_smalltalk",
    "needs_source_breadth",
    "clarifying_question", "fix_query_year",
    "region_for", "region_description",
    "looks_like_code", "strip_code", "code_technologies", "code_spans",
    "extract_urls", "asks_about_whole_site",
    "subject_of_task", "name_specificity", "variant_names",
    "discover_site_urls", "INTENT_TYPES",
    "duckduckgo_search_sync", "web_search",
    "HEADERS", "_indexed_urls",
]
