# indexer.py
"""
Offline indexing worker.

Populates the Chroma vector store and the knowledge graph from Google results,
using a hybrid fetch strategy: a fast httpx pass first, then Playwright only
for pages whose static HTML looks like an empty JavaScript shell
(see is_html_shell).

Run modes: --query, --file, --watch. See __main__ at the bottom.
"""
import os
import sys
import uuid
import hashlib
import pathlib
import logging
import time
import argparse
import asyncio
from urllib.parse import urlparse
from datetime import datetime, timezone, timedelta
from typing import List, Tuple, Optional

import numpy as np
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright, Browser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

try:
    from tqdm import tqdm
except ImportError:  # progress bars are cosmetic; never fail indexing over them
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

# Import shared services from factory
from factory import chroma, get_text_splitter, reranker
# Import shared helpers from utils
from utils import (
    clean_html, embed_texts, embed_query_text, cosine_sim,
    _indexed_urls, google_search_async, HEADERS,
    fetch_page_fast_async, distance_to_similarity, discover_site_urls,
    fetch_pages_parallel, extract_pdf_text,
)
# Import settings from config
import config
from retrieval import contextualize

from knowledge_graph import add_document_to_graph, persist_graph

# -----------------------------------------------
# ASYNC GOOGLE SEARCH + PLAYWRIGHT FETCH
# -----------------------------------------------

async def dynamic_google_search_async(query: str, max_results: int = 10) -> List[str]:
    if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
        logging.info("Google API not configured; skipping web fetch")
        return []
    try:
        results = await google_search_async(query, max_results=max_results)
        urls = [res["url"] for res in results]
        new_urls = [u for u in urls if u not in _indexed_urls]
        return new_urls
    except Exception as e:
        logging.warning(f"Google search failed: {e}")
        return []

async def fetch_page_robust_async(browser: Browser, url: str) -> Tuple[str, str]:
    page = None
    context = None
    try:
        context = await browser.new_context(
            user_agent=HEADERS['User-Agent'],
            java_script_enabled=True
        )
        page = await context.new_page()
        await page.goto(url, timeout=45000, wait_until='domcontentloaded')
        await page.wait_for_selector("p, main, article", timeout=15000)
        html = await page.content()
        if not html:
            return url, ""
        return url, clean_html(html)
    except Exception as e:
        logging.warning(f"Failed to fetch {url} with Playwright: {e}")
        return url, ""
    finally:
        try:
            if page: await page.close()
            if context: await context.close()
        except Exception:
            pass

def is_html_shell(html: str) -> bool:
    """
    Uses heuristics to detect if HTML is just an empty
    JavaScript app shell.
    """
    if not html:
        return True
        
    # Heuristic 1: Content is too small to be real
    if len(html) < 2000:
        logging.debug("HTML shell detected: content length < 2000 bytes")
        return True
    
    # Heuristic 2: Check for common SPA root elements and lack of text
    if 'id="root"' in html or 'id="__next"' in html or 'id="app"' in html:
        try:
            soup = BeautifulSoup(html, "html.parser")
            body_text = soup.body.get_text(" ", strip=True)
            
            # Heuristic 3: Body text is tiny
            if len(body_text) < 100:
                logging.debug("HTML shell detected: common SPA root with < 100 chars of text")
                return True
        except Exception:
            return True # Failed to parse, probably bad HTML
            
    return False

async def hybrid_fetch_page_async(browser: Browser, url: str) -> Tuple[str, str]:
    """
    Static-first, dynamic-only-if-needed.

    IMPORTANT: fetch_page_fast_async already returns CLEANED TEXT, not raw HTML.
    Two bugs followed from treating its output as HTML:

      * clean_html() was applied a second time. BeautifulSoup over tagless text
        finds no <p>/<h1>/<li> elements, so find_all() returns nothing and the
        function yields "". Every successfully scraped page became empty, which
        is why runs logged "[Fast Pass] Scraped static content from: ..." for
        several URLs and then "No pages fetched to index. Indexed 0".
      * is_html_shell() was fed that text. It judges raw markup and treats
        anything under 2000 bytes as an empty shell, so good pages were
        misclassified and escalated to Playwright, making indexing far slower.

    Cleaned text is judged on its own terms here: enough characters means we
    keep it, otherwise escalate to Playwright (which does return raw HTML and
    therefore still needs clean_html, applied inside fetch_page_robust_async).
    """
    url, fast_text = await fetch_page_fast_async(url)

    if fast_text and len(fast_text.strip()) >= config.WEB_MIN_PAGE_CHARS:
        logging.info(f"[Fast Pass] {len(fast_text)} chars of static content from: {url}")
        return url, fast_text

    if fast_text:
        logging.info(
            f"[Slow Pass] Only {len(fast_text.strip())} chars from {url} "
            f"(need {config.WEB_MIN_PAGE_CHARS}); trying Playwright."
        )
    else:
        logging.info(f"[Slow Pass] Fast fetch empty for {url}; trying Playwright.")

    return await fetch_page_robust_async(browser, url)


# -----------------------------------------------
# OPTIMIZED BATCH-BASED PIPELINE
# -----------------------------------------------

def _relevance_mask(topic: Optional[str], texts: List[str]) -> List[bool]:
    """
    Which of these chunks are actually about `topic`?

    Judged by the CROSS-ENCODER, never by embedding cosine — see invariant 25,
    which measured cosine unable to separate relevant from irrelevant on this
    very corpus. Falls back to admitting everything whenever there is no topic
    or no reranker, because indexing nothing is a worse failure than indexing
    loosely, and the reranker is optional by design (invariant 7).
    """
    if not topic or not texts:
        return [True] * len(texts)
    if reranker is None:
        return [True] * len(texts)
    try:
        scores = reranker.predict([(topic, t) for t in texts], show_progress_bar=False)
    except Exception as e:
        logging.debug(f"[INDEX] Relevance scoring failed, admitting all: {e}")
        return [True] * len(texts)
    mask = [float(s) >= config.CE_INDEX_RELEVANCE_MIN for s in scores]
    dropped = len(mask) - sum(mask)
    if dropped:
        logging.info(f"[INDEX] Dropped {dropped}/{len(mask)} off-topic chunk(s) "
                     f"for topic {topic!r}.")
    return mask


def is_relevant_by_vector(
    q_emb: np.ndarray, 
    chunk_emb: np.ndarray, 
    threshold: float = config.RELEVANCE_THRESHOLD
) -> bool:
    if q_emb.size == 0 or chunk_emb.size == 0:
        return True 
    sim = cosine_sim(q_emb, chunk_emb.reshape(1, -1))[0, 0]
    return sim >= threshold

def deduplicate_by_vector(
    candidate_emb: np.ndarray,
    distance_threshold: float = config.DEDUPLICATION_THRESHOLD
) -> bool:
    """
    True if the chunk is novel enough to store.

    Chroma returns a squared-L2 DISTANCE, not a similarity. The previous version
    compared that raw distance against `1 - threshold` as though it were a
    cosine similarity, which inverted the test: genuinely novel chunks (large
    distance) were discarded as duplicates, and near-identical chunks (small
    distance) were kept. That is why the corpus filled with repeats while new
    material was dropped.
    """
    similarity_threshold = 1.0 - distance_threshold  # e.g. 0.05 -> 0.95
    try:
        neighbors = chroma.similarity_search_by_vector_with_relevance_scores(
            embedding=list(candidate_emb),
            k=1
        )
        if not neighbors:
            return True
        _doc, raw_score = neighbors[0]
        similarity = distance_to_similarity(raw_score)
        if similarity >= similarity_threshold:
            logging.debug(f"Dropping near-duplicate chunk (sim={similarity:.3f})")
            return False
        return True
    except Exception as e:
        logging.warning(f"Deduplication check-by-vector failed: {e}")
        return True

DOC_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".csv"}


def read_local_document(path: str) -> str:
    """
    Readable text from a file on disk.

    The whole pipeline assumed the web. But the documents a company most wants
    answered from often never go online: datasheets, regulatory filings, price
    lists, safety data sheets, internal SOPs. "Put your PDFs in this folder" is
    a far shorter path to a useful knowledge base than "wait for us to crawl
    your site", and it is the only route for anything unpublished.
    """
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pdf":
            with open(path, "rb") as f:
                return extract_pdf_text(f.read())
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        logging.warning(f"Could not read {path}: {e}")
        return ""


def index_documents(folder: str, topic: Optional[str] = None) -> int:
    """
    Index every supported document in a folder, recursively.

    Chunks are stored with a `file://` source so provenance still works and
    `--refresh` can tell them apart from crawled pages — a local file is not
    re-fetchable over HTTP and must never be counted as an unreachable URL.
    """
    if not os.path.isdir(folder):
        logging.error(f"Not a directory: {folder}")
        return 0

    paths = []
    for root, _dirs, files in os.walk(folder):
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in DOC_EXTENSIONS:
                paths.append(os.path.join(root, name))

    if not paths:
        logging.warning(f"No supported documents in {folder}. "
                        f"Supported: {', '.join(sorted(DOC_EXTENSIONS))}")
        return 0

    logging.info(f"Found {len(paths)} document(s) in {folder}.")
    splitter = get_text_splitter()
    docs, embeddings_out = [], []

    for path in tqdm(paths, desc="Reading"):
        text = read_local_document(path)
        if not text or len(text.strip()) < 80:
            logging.info(f"  no readable text: {path}")
            continue

        source = pathlib.Path(path).resolve().as_uri()   # file:///C:/docs/x.pdf
        title = os.path.splitext(os.path.basename(path))[0]
        page_hash = content_hash(text)

        chunks = splitter.split_documents([Document(page_content=text, metadata={})])
        for c in chunks:
            # Same contextual header as web pages (invariant 44): a chunk from
            # page 7 of a datasheet is an orphan without the document's name.
            c.page_content = contextualize(c.page_content, url=source, title=title,
                                           topic=topic)
        try:
            vectors = embed_texts([c.page_content for c in chunks])
        except Exception as e:
            logging.error(f"Embedding failed for {path}: {e}")
            continue

        for c, vec in zip(chunks, vectors):
            if not deduplicate_by_vector(vec):
                continue
            c.metadata = {k: v for k, v in {
                "source": source,
                "domain": "local",
                "title": title,
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "topic": topic,
                "content_hash": page_hash,
            }.items() if v is not None and v != ""}
            docs.append(c)
            embeddings_out.append(list(vec))

    if not docs:
        logging.warning("Nothing new to index.")
        return 0

    logging.info(f"Adding {len(docs)} chunk(s) to the vector store...")
    try:
        # UPSERT with stable ids, so re-running an import is idempotent
        # rather than a source of duplicates.
        chroma._collection.upsert(
            ids=[chunk_id(d.metadata.get("source", ""), i)
                 for i, d in enumerate(docs)],
            documents=[d.page_content for d in docs],
            metadatas=[d.metadata for d in docs],
            embeddings=embeddings_out,
        )
    except Exception as e:
        logging.warning(f"Direct add failed ({e}); falling back to add_documents().")
        try:
            chroma.add_documents(docs)
        except Exception as e2:
            logging.error(f"Indexing failed: {e2}")
            return 0

    logging.info(f"Indexed {len(docs)} chunk(s) from {len(paths)} document(s).")
    return len(docs)


def chunk_id(source: str, index: int) -> str:
    """
    A STABLE id for "chunk N of this document".

    Ids were `uuid.uuid4()`, so the same page indexed twice produced two
    complete sets of rows and the only thing standing between the corpus and
    unbounded duplication was `deduplicate_by_vector` — a similarity query per
    chunk, which is both slow and approximate. Re-running `--site` or `--docs`
    was therefore something to be careful about rather than something safe.

    Deriving the id from (source, position) makes re-indexing an UPSERT: chunk
    3 of a page overwrites chunk 3 of that page. Running an import twice is now
    a no-op instead of a mess.

    Keyed on position rather than content deliberately — a content-keyed id
    would mint a NEW row every time a page was edited and orphan the old one,
    which is the duplication problem wearing a different hat.
    """
    return hashlib.sha256(f"{source}#{index}".encode("utf-8")).hexdigest()[:32]


def content_hash(text: str) -> str:
    """
    Fingerprint of a page's readable text, whitespace-insensitive.

    Whitespace is normalised because re-rendering the same page produces
    different indentation constantly, and treating that as a change would make
    every refresh a full re-embed — the exact cost refreshing exists to avoid.
    """
    normalised = " ".join((text or "").split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:32]


def indexed_pages() -> dict:
    """
    {url: {"indexed_at": iso, "content_hash": str, "chunks": n}} for the corpus.

    Read straight from Chroma rather than a side file: a side file drifts from
    the store the first time anything writes without updating it, and then the
    refresh is deciding what to re-fetch from a stale map.
    """
    out: dict = {}
    try:
        got = chroma._collection.get(include=["metadatas"])
    except Exception as e:
        logging.warning(f"Could not read index metadata: {e}")
        return out

    for meta in (got.get("metadatas") or []):
        meta = meta or {}
        url = meta.get("source")
        if not url or not str(url).startswith("http"):
            continue
        row = out.setdefault(url, {"indexed_at": meta.get("indexed_at"),
                                   "content_hash": meta.get("content_hash"),
                                   "chunks": 0})
        row["chunks"] += 1
        # Keep the OLDEST timestamp: a page is as stale as its stalest chunk.
        ts = meta.get("indexed_at")
        if ts and (not row["indexed_at"] or ts < row["indexed_at"]):
            row["indexed_at"] = ts
    return out


def stale_pages(max_age_days: int) -> List[str]:
    """URLs whose oldest chunk is older than `max_age_days`."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    stale = []
    for url, row in indexed_pages().items():
        ts = row.get("indexed_at")
        if not ts:
            stale.append(url)          # unknown age: treat as stale
            continue
        try:
            when = datetime.fromisoformat(ts)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
        except Exception:
            stale.append(url)
            continue
        if when < cutoff:
            stale.append(url)
    return stale


def _delete_page(url: str) -> int:
    """Remove every chunk belonging to one page. Returns how many went."""
    try:
        got = chroma._collection.get(where={"source": url}, include=[])
        ids = got.get("ids") or []
        if ids:
            chroma._collection.delete(ids=ids)
        return len(ids)
    except Exception as e:
        logging.warning(f"Could not delete chunks for {url}: {e}")
        return 0


def _touch_page(url: str) -> None:
    """Mark a page as freshly checked without re-embedding it."""
    try:
        got = chroma._collection.get(where={"source": url},
                                     include=["metadatas"])
        ids = got.get("ids") or []
        metas = got.get("metadatas") or []
        if not ids:
            return
        now = datetime.now(timezone.utc).isoformat()
        for m in metas:
            if m is not None:
                m["indexed_at"] = now
        chroma._collection.update(ids=ids, metadatas=metas)
    except Exception as e:
        logging.debug(f"Could not touch {url}: {e}")


def refresh_index(max_age_days: int = None, limit: int = 100,
                  dry_run: bool = False) -> dict:
    """
    Re-check pages that have gone stale, re-embedding ONLY what changed.

    A knowledge base is a cache of someone else's website, and nothing here
    ever noticed when the original changed. A product page whose dosage,
    pack size or claims were updated kept answering from the old text
    indefinitely, with no signal that it was out of date — the worst kind of
    wrong answer, because it is confidently sourced.

    Cheap by construction: an unchanged page costs one fetch and a metadata
    touch. Only a changed page pays for re-chunking and re-embedding, which is
    what makes running this on a schedule affordable.
    """
    max_age = max_age_days if max_age_days is not None else config.INDEX_MAX_AGE_DAYS
    known = indexed_pages()
    targets = stale_pages(max_age)[:limit]
    report = {"checked": 0, "unchanged": 0, "updated": 0,
              "unreachable": 0, "stale_total": len(stale_pages(max_age))}

    if not targets:
        logging.info(f"Nothing older than {max_age} day(s). Index is fresh.")
        return report

    logging.info(f"{report['stale_total']} page(s) older than {max_age} day(s); "
                 f"checking {len(targets)}.")
    if dry_run:
        for url in targets[:15]:
            logging.info(f"  would re-check {url}")
        return report

    fetched = fetch_pages_parallel(targets, min_pages=len(targets))
    got = {u: t for u, t in fetched}

    changed: List[str] = []
    for url in targets:
        report["checked"] += 1
        text = got.get(url)
        if not text or len(text.strip()) < config.WEB_MIN_PAGE_CHARS:
            report["unreachable"] += 1
            logging.info(f"  unreachable, keeping existing chunks: {url}")
            continue
        if content_hash(text) == (known.get(url) or {}).get("content_hash"):
            report["unchanged"] += 1
            _touch_page(url)
            continue
        changed.append(url)

    if changed:
        logging.info(f"{len(changed)} page(s) changed; re-indexing them.")
        for url in changed:
            _delete_page(url)
            _indexed_urls.discard(url)
        report["updated"] = index_urls(changed, topic=None)

    logging.info(
        f"Refresh: checked={report['checked']} unchanged={report['unchanged']} "
        f"updated={report['updated']} unreachable={report['unreachable']}")
    return report


async def _index_urls_core_async(urls: List[str], topic: Optional[str] = None) -> int:
    """
    Manages the full async scraping and BATCH embedding/filtering pipeline.
    """
    logging.info(f"Indexing {len(urls)} pages with HYBRID (Fast/Slow) strategy...")

    # --- 1. ASYNC FETCHING ---
    fetched: List[Tuple[str, str]] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)

        tasks = [hybrid_fetch_page_async(browser, url) for url in urls]

        results = []
        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Scraping"):
            results.append(await f)
        await browser.close()
        fetched = [res for res in results if res[1]]

    if not fetched:
        logging.warning("No pages fetched to index.")
        return 0

    # --- 2. BATCH PROCESSING & EMBEDDING ---
    logging.info(f"Splitting, embedding, and filtering {len(fetched)} documents...")
    final_docs_to_add: List[Document] = []
    final_embeddings_to_add: List[List[float]] = []
    # Token-aware, not character-aware: at chunk_size=2000 characters, 278 of
    # 1810 stored chunks (15%) exceeded bge-base's 512-token limit and were
    # silently truncated at embedding time — the longest at 998 tokens, so
    # half its text never reached the vector and could not be retrieved by
    # anything in it. Nothing reported that; the chunk looked complete.
    splitter = get_text_splitter()
    q_emb = embed_query_text(topic) if topic else np.array([])

    for url, text in tqdm(fetched, desc="Processing"):
        parsed = urlparse(url)
        domain = parsed.netloc or ""

        # ✅ Update Knowledge Graph from full page text.
        # One LLM call per page, so this dominates indexing cost and is the
        # first thing to turn off for a bulk run: 200 pages is 200 calls
        # against a 200,000 token DAILY cap, which would leave nothing to
        # answer questions with. Vector retrieval works fine without the graph
        # (invariant 7); the graph is a precision layer, not a prerequisite.
        if config.INDEX_BUILD_KG:
            try:
                add_document_to_graph(source_url=url, text=text, topic=topic)
            except Exception as e:
                logging.warning(f"[KG] Failed to update graph for {url}: {e}")

        # Existing RAG chunking pipeline
        page_hash = content_hash(text)
        doc = Document(page_content=text, metadata={})
        chunks = splitter.split_documents([doc])
        if not chunks:
            continue

        # Contextual chunk headers (invariant 44). A chunk loses its document
        # identity the moment it is split: "Take one capsule three times daily"
        # is an orphan that matches every product page in the catalogue equally
        # well. Prepending "NOVA C — vitalishealth.com" before EMBEDDING restores
        # it, and is what lets the vector store tell two sibling products apart.
        # Must happen here, at index time — doing it at query time would leave
        # every vector already in Chroma context-free.
        # `topic` is the SEARCH QUERY that found this page, not a property of
        # the page, and it is deliberately NOT passed here. A header is
        # embedded and lexically searchable, so writing the query into it makes
        # every page fetched for a question match that question forever after —
        # measured, 421 chunks of unrelated material carrying one old campaign
        # request. The document's own identity comes from its URL slug.
        for c in chunks:
            c.page_content = contextualize(c.page_content, url=url)

        chunk_texts = [c.page_content for c in chunks]
        try:
            chunk_embeddings = embed_texts(chunk_texts)
        except Exception as e:
            logging.error(f"Failed to batch embed chunks for {url}: {e}")
            continue

        # What gets INDEXED is what will be retrieved forever after, so the
        # gate here matters more than any query-time threshold — a page
        # admitted now is a page that can be cited for years. It was
        # `is_relevant_by_vector` at cosine 0.40, and invariant 25 measured
        # that cosine CANNOT separate the classes: relevant passages scored a
        # minimum of 0.548 while irrelevant ones reached 0.614, so an
        # irrelevant chunk outscored a relevant one and no threshold works.
        # That is the gate that admitted a bereavement blog and a set of
        # Facebook posts for "psychology why women like momos" — pages which
        # then had that question written into their headers and surfaced on
        # unrelated questions for weeks (invariant 91).
        keep = _relevance_mask(topic, chunk_texts)

        for i, chunk_doc in enumerate(chunks):
            chunk_emb = chunk_embeddings[i]
            if not keep[i]:
                continue
            if not deduplicate_by_vector(chunk_emb):
                continue

            # Chroma rejects a None metadata value outright and fails the whole
            # batch: "Expected metadata value to be a str, int, float or bool,
            # got None". Every indexing path that has no topic — `--site`, and
            # `--query`, which never passed one — therefore wrote NOTHING while
            # logging a successful scrape and chunk count. Omit empty keys
            # rather than passing None.
            chunk_doc.metadata = {
                k: v for k, v in {
                    "source": url,
                    "domain": domain,
                    "indexed_at": datetime.now(timezone.utc).isoformat(),
                    "topic": topic,
                    # A hash of the PAGE this chunk came from. Without it a
                    # refresh cannot tell a changed page from an unchanged one,
                    # so it must re-embed everything — which is the whole cost
                    # of refreshing. With it, an unchanged page costs one fetch
                    # and a metadata touch.
                    "content_hash": page_hash,
                }.items() if v is not None and v != ""
            }
            final_docs_to_add.append(chunk_doc)
            final_embeddings_to_add.append(list(chunk_emb))

    # --- 3. WRITE TO VECTOR DB (IF ANY) ---
    if not final_docs_to_add:
        logging.info("No documents passed the relevance/dedup filters for vector store.")

        # ✅ STILL persist KG even if vector store has nothing new
        try:
            persist_graph()
        except Exception as e:
            logging.warning(f"[KG] Persist failed: {e}")

        return 0

    logging.info(f"Adding {len(final_docs_to_add)} new chunks to vector store...")
    # We already embedded every chunk above. LangChain's Chroma.add_documents()
    # accepts an `embeddings=` kwarg but silently swallows it via **kwargs and
    # re-embeds everything, doubling the cost of a full index run. Write through
    # the underlying collection so the vectors we computed are actually used,
    # and fall back to the public API if the private attribute is unavailable.
    added_directly = False
    try:
        collection = getattr(chroma, "_collection", None)
        if collection is not None:
            # UPSERT, not add: ids are derived from (source, position), so
            # indexing the same page twice overwrites its rows instead of
            # minting a second complete copy.
            collection.upsert(
                ids=[chunk_id(d.metadata.get("source", ""), i)
                     for i, d in enumerate(final_docs_to_add)],
                embeddings=[list(map(float, e)) for e in final_embeddings_to_add],
                documents=[d.page_content for d in final_docs_to_add],
                metadatas=[d.metadata for d in final_docs_to_add],
            )
            added_directly = True
    except Exception as e:
        logging.warning(f"Direct collection add failed ({e}); falling back to add_documents().")

    if not added_directly:
        try:
            chroma.add_documents(documents=final_docs_to_add)
        except Exception as e2:
            logging.error(f"Chroma add_documents also failed: {e2}")
            return 0

    # Chroma >= 0.4 persists automatically; persist() was removed and raises.
    # Kept guarded purely for older chromadb installs.
    persist = getattr(chroma, "persist", None)
    if callable(persist):
        try:
            persist()
        except Exception:
            logging.debug("chroma.persist() unavailable (expected on chromadb >= 0.4).")

    # ✅ ALWAYS persist the KG graph to disk at the end of a batch
    try:
        persist_graph()
    except Exception as e:
        logging.warning(f"[KG] Persist failed: {e}")

    logging.info(f"Indexed {len(final_docs_to_add)} new chunks.")
    return len(final_docs_to_add)

# -----------------------------------------------
# SYNC ENTRYPOINTS & WATCH MODE
# (These are UNCHANGED)
# -----------------------------------------------

def index_urls(urls: List[str], topic: Optional[str] = None) -> int:
    n_indexed = 0
    if not urls: return n_indexed
    urls_to_index = [u for u in urls if u not in _indexed_urls]
    if not urls_to_index:
        logging.info("No new allowed URLs to index (all were already indexed).")
        return n_indexed
    n_indexed = asyncio.run(_index_urls_core_async(urls_to_index, topic=topic))
    _indexed_urls.update(urls_to_index)
    return n_indexed

def web_search_and_index(query: str, max_results: int = 8, topic: Optional[str] = None) -> List[str]:
    q = query.strip()
    logging.info(f"Async Web search (target): '{q}'")
    try:
        new_urls = asyncio.run(dynamic_google_search_async(q, max_results=max_results))
    except Exception as e:
        logging.error(f"Async Google Search failed: {e}")
        new_urls = []
    if not new_urls:
        logging.info("No new URLs discovered by web search.")
        return []
    unique_urls = list(set(new_urls))
    try:
        indexed_count = index_urls(unique_urls, topic=topic)
        logging.info(f"Indexed {indexed_count} URLs from web search.")
        return unique_urls
    except Exception as e:
        logging.warning(f"Indexing during web_search failed: {e}")
        return []

def process_indexing_queue():
    queue_file = config.INDEXING_QUEUE_FILE
    if not os.path.exists(queue_file):
        return False
    try:
        with open(queue_file, "r+") as f:
            lines = f.readlines()
            if not lines:
                return False
            query = lines[0].strip()
            if not query:
                f.seek(0); f.writelines(lines[1:]); f.truncate()
                return process_indexing_queue()
            logging.info(f"[Queue] Processing query: {query}")
            web_search_and_index(query, max_results=10, topic=query)
            f.seek(0); f.writelines(lines[1:]); f.truncate()
            logging.info(f"[Queue] Finished query: {query}")
            return True
    except Exception as e:
        logging.error(f"Error processing queue file: {e}")
        time.sleep(10)
        return False

def start_watch_mode(poll_interval: int = 10):
    logging.info(f"Indexer running in WATCH mode. Checking '{config.INDEXING_QUEUE_FILE}' every {poll_interval}s...")
    while True:
        try:
            processed = process_indexing_queue()
            if not processed:
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            logging.info("Watch mode interrupted. Exiting.")
            break
        except Exception as e:
            logging.error(f"Watch mode failed: {e}. Restarting loop in 60s.")
            time.sleep(60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline Indexing Worker")
    parser.add_argument("--file", type=str, help="Path to a text file with one topic per line for batch indexing.")
    parser.add_argument("--query", type=str, help="A single query to search and index.")
    parser.add_argument("--watch", action="store_true", help=f"Run in watch mode, monitoring {config.INDEXING_QUEUE_FILE}.")
    parser.add_argument("--site", type=str, metavar="URL",
                        help="Crawl a site's sitemap and index every page. Use this to "
                             "load your own product catalogue into the knowledge base.")
    parser.add_argument("--limit", type=int, default=200,
                        help="Maximum pages to index from --site (default 200).")
    parser.add_argument("--refresh", action="store_true",
                        help="re-check pages older than --max-age and re-embed only "
                             "those whose content actually changed")
    parser.add_argument("--stale", action="store_true",
                        help="report how much of the index is out of date, change nothing")
    parser.add_argument("--max-age", type=int, default=None, metavar="DAYS",
                        help="how old a page may be before --refresh re-checks it")
    parser.add_argument("--docs", type=str, metavar="FOLDER",
                        help="index every PDF/TXT/MD/CSV in a folder, recursively. "
                             "The fastest way to a useful knowledge base: datasheets, "
                             "price lists and SOPs are rarely web pages.")
    parser.add_argument("--no-kg", action="store_true",
                        help="Skip knowledge-graph extraction. One LLM call per page is "
                             "saved, which matters on a bulk load: 200 pages against a "
                             "200,000 token daily cap leaves nothing for answering.")
    args = parser.parse_args()

    if args.no_kg:
        config.INDEX_BUILD_KG = False
        logging.info("Knowledge-graph extraction disabled for this run.")

    if args.docs:
        added = index_documents(args.docs, topic=None)
        logging.info(f"Document indexing complete: {added} chunk(s).")
        sys.exit(0 if added else 1)

    if args.stale or args.refresh:
        max_age = args.max_age if args.max_age is not None else config.INDEX_MAX_AGE_DAYS
        if args.stale:
            pages = indexed_pages()
            old_pages = stale_pages(max_age)
            print(f"indexed pages : {len(pages)}")
            print(f"stale (>{max_age}d) : {len(old_pages)}")
            for u in old_pages[:15]:
                print(f"   {u}")
            if len(old_pages) > 15:
                print(f"   ... and {len(old_pages) - 15} more")
            if old_pages:
                print(f"\nRefresh them:  python indexer.py --refresh --max-age {max_age}")
        else:
            refresh_index(max_age_days=max_age, limit=args.limit)
        sys.exit(0)

    # --site needs no search API: the sitemap says what exists, so this branch
    # is checked before the Google key requirement below. Indexing your own
    # catalogue is exactly the case where you already know every URL.
    if args.site:
        logging.info(f"Discovering pages on {args.site} ...")
        urls = discover_site_urls(args.site, limit=args.limit)
        if not urls:
            logging.error(
                f"No pages discovered on {args.site}. The site may have no sitemap, "
                f"or may block automated access. Try --file with explicit URLs.")
            sys.exit(1)

        logging.info(f"Found {len(urls)} page(s). Indexing...")
        for u in urls[:10]:
            logging.info(f"   {u}")
        if len(urls) > 10:
            logging.info(f"   ... and {len(urls) - 10} more")

        added = index_urls(urls, topic=None)
        logging.info(f"Site indexing complete: {added} chunk(s) added from {len(urls)} page(s).")
        if not added:
            logging.warning(
                "Nothing was added. Either every chunk was already indexed, or the "
                "pages are client-rendered and returned no readable text.")
        sys.exit(0)

    if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
        logging.error("GOOGLE_API_KEY or CUSTOM_GOOGLE_CX not set. Indexer cannot run.")
    elif args.watch:
        start_watch_mode()
    elif args.file:
        logging.info(f"Starting BATCH indexing from file: {args.file}")
        try:
            with open(args.file, "r") as f:
                topics = [line.strip() for line in f if line.strip()]
            for topic in topics:
                print(f"\n--- Indexing topic: {topic} ---")
                web_search_and_index(topic, max_results=15, topic=topic)
            logging.info("Batch indexing complete.")
        except FileNotFoundError:
            logging.error(f"File not found: {args.file}")
    elif args.query:
        logging.info(f"Starting SINGLE query indexing for: {args.query}")
        web_search_and_index(args.query, max_results=1)
        logging.info("Single query indexing complete.")
    else:
        print("No mode selected. Use --file, --query, or --watch.")