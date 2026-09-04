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
import logging
import time
import argparse
import asyncio
from urllib.parse import urlparse
from datetime import datetime, timezone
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
from factory import chroma
# Import shared helpers from utils
from utils import (
    clean_html, embed_texts, embed_query_text, cosine_sim,
    _indexed_urls, google_search_async, HEADERS,
    fetch_page_fast_async, distance_to_similarity, discover_site_urls,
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
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)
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
        for c in chunks:
            c.page_content = contextualize(c.page_content, url=url, topic=topic)

        chunk_texts = [c.page_content for c in chunks]
        try:
            chunk_embeddings = embed_texts(chunk_texts)
        except Exception as e:
            logging.error(f"Failed to batch embed chunks for {url}: {e}")
            continue

        for i, chunk_doc in enumerate(chunks):
            chunk_emb = chunk_embeddings[i]
            if q_emb.size > 0 and not is_relevant_by_vector(q_emb, chunk_emb):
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
            collection.add(
                ids=[str(uuid.uuid4()) for _ in final_docs_to_add],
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
    parser.add_argument("--no-kg", action="store_true",
                        help="Skip knowledge-graph extraction. One LLM call per page is "
                             "saved, which matters on a bulk load: 200 pages against a "
                             "200,000 token daily cap leaves nothing for answering.")
    args = parser.parse_args()

    if args.no_kg:
        config.INDEX_BUILD_KG = False
        logging.info("Knowledge-graph extraction disabled for this run.")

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