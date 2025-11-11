# # indexer.py
# """
# Offline Indexing Worker (Asyncio + Playwright Edition)

# This script populates the vector database using a high-speed,
# robust, and parallel asynchronous scraping engine.

# This version is OPTIMIZED for speed by using BATCH EMBEDDING
# during the processing phase.
# """
# import os
# import logging
# import concurrent.futures
# import time
# import argparse
# import asyncio
# from urllib.parse import urlparse
# from datetime import datetime, timezone
# from tqdm import tqdm
# from typing import List, Tuple, Optional

# import numpy as np
# from playwright.async_api import async_playwright, Browser
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.documents import Document

# # Import shared services from factory
# from factory import chroma, embeddings
# # Import shared helpers from utils
# from utils import (
#     clean_html, embed_texts, embed_query_text, cosine_sim,
#     _indexed_urls, google_search_async, HEADERS
# )
# # Import settings from config
# import config

# # -----------------------------------------------
# # ASYNC GOOGLE SEARCH + PLAYWRIGHT FETCH
# # -----------------------------------------------

# async def dynamic_google_search_async(query: str, max_results: int = 10) -> List[str]:
#     """
#     Asynchronously searches Google and returns URLs.
#     """
#     if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
#         logging.info("Google API not configured; skipping web fetch")
#         return []
#     try:
#         results = await google_search_async(query, max_results=max_results)
#         urls = [res["url"] for res in results]
#         new_urls = [u for u in urls if u not in _indexed_urls]
#         return new_urls
#     except Exception as e:
#         logging.warning(f"Google search failed: {e}")
#         return []

# async def fetch_page_robust_async(browser: Browser, url: str) -> Tuple[str, str]:
#     """
#     A robust, async fetcher using a shared Playwright browser instance.
#     UPDATED with a corrected CSS selector.
#     """
#     page = None
#     try:
#         context = await browser.new_context(
#             user_agent=HEADERS['User-Agent'],
#             java_script_enabled=True
#         )
#         page = await context.new_page()
        
#         await page.goto(
#             url, 
#             timeout=45000,                  # Keep the long timeout
#             wait_until='domcontentloaded'   # Keep the fast wait strategy
#         )
        
#         # --- THIS IS THE FIX ---
#         # We wait for the first <p> OR <main> OR <article> tag.
#         # This is a robust signal that the JavaScript has rendered.
#         await page.wait_for_selector("p, div, h1, h2, h3, h4, h5, li main, section, article", timeout=15000)
#         # --- END OF FIX ---
        
#         html = await page.content()
        
#         if not html:
#             logging.warning(f"Failed to get HTML from {url} (Playwright)")
#             return url, ""
            
#         return url, clean_html(html)
        
#     except Exception as e:
#         # This will now log if the 'wait_for_selector' timed out
#         logging.warning(f"Failed to fetch {url} with Playwright: {e}")
#         return url, ""
#     finally:
#         if page:
#             await page.close()
#         if 'context' in locals():
#             await context.close()

# # -----------------------------------------------
# # OPTIMIZED BATCH-BASED PIPELINE
# # -----------------------------------------------

# def is_relevant_by_vector(
#     q_emb: np.ndarray, 
#     chunk_emb: np.ndarray, 
#     threshold: float = config.RELEVANCE_THRESHOLD
# ) -> bool:
#     """Performs a fast, in-memory relevance check."""
#     if q_emb.size == 0 or chunk_emb.size == 0:
#         return True # Fail open
#     sim = cosine_sim(q_emb, chunk_emb.reshape(1, -1))[0, 0]
#     return sim >= threshold

# def deduplicate_by_vector(
#     candidate_emb: np.ndarray, 
#     distance_threshold: float = config.DEDUPLICATION_THRESHOLD
# ) -> bool:
#     """
#     Checks for duplicates using the pre-computed vector.
#     This avoids re-embedding.
#     """
#     # Convert L2 distance threshold to Cosine similarity threshold
#     cosine_threshold = 1.0 - distance_threshold 

#     try:
#         # 1. Call the function *without* the failing 'score_threshold' argument
#         neighbors = chroma.similarity_search_by_vector_with_relevance_scores(
#             embedding=list(candidate_emb), 
#             k=1
#         )

#         # 2. Check if any neighbors were returned at all
#         if not neighbors:
#             return True # No neighbors, so not a duplicate
            
#         # 3. Manually check the score of the closest neighbor
#         doc, score = neighbors[0]
        
#         # 4. 'score' is cosine similarity (higher is more similar).
#         if score > cosine_threshold:
#             # logging.debug(f"Duplicate found (score {score:.4f} > {cosine_threshold:.4f})")
#             return False # It's a duplicate
#         else:
#             return True # Closest neighbor isn't similar enough
            
#     except Exception as e:
#         logging.warning(f"Deduplication check-by-vector failed: {e}")
#         return True # Fail open

# async def _index_urls_core_async(urls: List[str], topic: Optional[str] = None) -> int:
#     """
#     Manages the full async scraping and BATCH embedding/filtering pipeline.
#     """
#     logging.info(f"Indexing {len(urls)} pages with Playwright/Asyncio...")
    
#     # --- 1. ASYNC FETCHING ---
#     fetched: List[Tuple[str, str]] = []
#     async with async_playwright() as p:
#         browser = await p.chromium.launch(headless=True)
#         tasks = [fetch_page_robust_async(browser, url) for url in urls]
#         results = []
#         for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Scraping"):
#             results.append(await f)
#         await browser.close()
#         fetched = [res for res in results if res[1]]

#     if not fetched:
#         logging.warning("No pages fetched to index.")
#         return 0

#     # --- 2. BATCH PROCESSING & EMBEDDING ---
#     logging.info(f"Splitting, embedding, and filtering {len(fetched)} documents...")
    
#     final_docs_to_add: List[Document] = []
#     final_embeddings_to_add: List[List[float]] = []
    
#     splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
#     # Get the topic embedding ONCE
#     q_emb = embed_query_text(topic) if topic else np.array([])
    
#     for url, text in tqdm(fetched, desc="Processing"):
#         parsed = urlparse(url)
#         domain = parsed.netloc or ""
#         doc = Document(page_content=text, metadata={}) # Metadata added later
        
#         chunks = splitter.split_documents([doc])
#         if not chunks:
#             continue
            
#         chunk_texts = [c.page_content for c in chunks]
        
#         # --- THE CORE SPEEDUP ---
#         try:
#             chunk_embeddings = embed_texts(chunk_texts)
#         except Exception as e:
#             logging.error(f"Failed to batch embed chunks for {url}: {e}")
#             continue
#         # --- END OF SPEEDUP ---

#         for i, chunk_doc in enumerate(chunks):
#             chunk_emb = chunk_embeddings[i]
            
#             if q_emb.size > 0:
#                 if not is_relevant_by_vector(q_emb, chunk_emb):
#                     continue
            
#             if not deduplicate_by_vector(chunk_emb):
#                 continue
                
#             chunk_doc.metadata = {
#                 "source": url,
#                 "domain": domain,
#                 "indexed_at": datetime.now(timezone.utc).isoformat(),
#                 "topic": topic
#             }
#             final_docs_to_add.append(chunk_doc)
#             final_embeddings_to_add.append(list(chunk_emb))

#     if not final_docs_to_add:
#         logging.info("No documents passed the relevance/dedup filters.")
#         return 0
        
#     # --- 3. BATCH DATABASE WRITE ---
#     logging.info(f"Adding {len(final_docs_to_add)} new chunks to vector store...")
    
#     try:
#         chroma.add_documents(
#             documents=final_docs_to_add,
#             embeddings=final_embeddings_to_add
#         )
#     except Exception as e:
#          logging.error(f"Failed to add documents with pre-computed embeddings: {e}")
#          try:
#              logging.info("Falling back to standard add_documents()...")
#              chroma.add_documents(documents=final_docs_to_add)
#          except Exception as e2:
#              logging.error(f"Chroma fallback add also failed: {e2}")

#     try:
#         chroma.persist()
#     except Exception as e:
#         logging.warning(f"Chroma persist failed: {e}")
        
#     logging.info(f"Indexed {len(final_docs_to_add)} new chunks.")
#     return len(final_docs_to_add)

# # -----------------------------------------------
# # SYNC ENTRYPOINTS & WATCH MODE
# # -----------------------------------------------

# def index_urls(urls: List[str], topic: Optional[str] = None) -> int:
#     # (Same as before)
#     n_indexed = 0
#     if not urls: return n_indexed
#     urls_to_index = [u for u in urls if u not in _indexed_urls]
#     if not urls_to_index:
#         logging.info("No new allowed URLs to index (all were already indexed).")
#         return n_indexed
#     n_indexed = asyncio.run(_index_urls_core_async(urls_to_index, topic=topic))
#     _indexed_urls.update(urls_to_index)
#     return n_indexed

# def web_search_and_index(query: str, max_results: int = 8, topic: Optional[str] = None) -> List[str]:
#     # (Same as before)
#     q = query.strip()
#     logging.info(f"Async Web search (target): '{q}'")
#     try:
#         new_urls = asyncio.run(dynamic_google_search_async(q, max_results=max_results))
#     except Exception as e:
#         logging.error(f"Async Google Search failed: {e}")
#         new_urls = []
#     if not new_urls:
#         logging.info("No new URLs discovered by web search.")
#         return []
#     unique_urls = list(set(new_urls))
#     try:
#         indexed_count = index_urls(unique_urls, topic=topic)
#         logging.info(f"Indexed {indexed_count} URLs from web search.")
#         return unique_urls
#     except Exception as e:
#         logging.warning(f"Indexing during web_search failed: {e}")
#         return []

# def process_indexing_queue():
#     # (Same as before)
#     queue_file = config.INDEXING_QUEUE_FILE
#     if not os.path.exists(queue_file):
#         return False
#     try:
#         with open(queue_file, "r+") as f:
#             lines = f.readlines()
#             if not lines:
#                 return False
#             query = lines[0].strip()
#             if not query:
#                 f.seek(0); f.writelines(lines[1:]); f.truncate()
#                 return process_indexing_queue()
#             logging.info(f"[Queue] Processing query: {query}")
#             web_search_and_index(query, max_results=10, topic=query)
#             f.seek(0); f.writelines(lines[1:]); f.truncate()
#             logging.info(f"[Queue] Finished query: {query}")
#             return True
#     except Exception as e:
#         logging.error(f"Error processing queue file: {e}")
#         time.sleep(10)
#         return False

# def start_watch_mode(poll_interval: int = 10):
#     # (Same as before)
#     logging.info(f"Indexer running in WATCH mode. Checking '{config.INDEXING_QUEUE_FILE}' every {poll_interval}s...")
#     while True:
#         try:
#             processed = process_indexing_queue()
#             if not processed:
#                 time.sleep(poll_interval)
#         except KeyboardInterrupt:
#             logging.info("Watch mode interrupted. Exiting.")
#             break
#         except Exception as e:
#             logging.error(f"Watch mode failed: {e}. Restarting loop in 60s.")
#             time.sleep(60)

# if __name__ == "__main__":
#     # (Same as before)
#     parser = argparse.ArgumentParser(description="Offline Indexing Worker")
#     parser.add_argument("--file", type=str, help="Path to a text file with one topic per line for batch indexing.")
#     parser.add_argument("--query", type=str, help="A single query to search and index.")
#     parser.add_argument("--watch", action="store_true", help=f"Run in watch mode, monitoring {config.INDEXING_QUEUE_FILE}.")
#     args = parser.parse_args()

#     if not config.GOOGLE_API_KEY or not config.CUSTOM_GOOGLE_CX:
#         logging.error("GOOGLE_API_KEY or CUSTOM_GOOGLE_CX not set. Indexer cannot run.")
#     elif args.watch:
#         start_watch_mode()
#     elif args.file:
#         logging.info(f"Starting BATCH indexing from file: {args.file}")
#         try:
#             with open(args.file, "r") as f:
#                 topics = [line.strip() for line in f if line.strip()]
#             for topic in topics:
#                 print(f"\n--- Indexing topic: {topic} ---")
#                 web_search_and_index(topic, max_results=15, topic=topic)
#             logging.info("Batch indexing complete.")
#         except FileNotFoundError:
#             logging.error(f"File not found: {args.file}")
#     elif args.query:
#         logging.info(f"Starting SINGLE query indexing for: {args.query}")
#         web_search_and_index(args.query, max_results=15, topic=args.query)
#         logging.info("Single query indexing complete.")
#     else:
#         print("No mode selected. Use --file, --query, or --watch.")


# indexer.py
"""
Offline Indexing Worker (Asyncio + Playwright Edition)

This script populates the vector database using a high-speed,
robust, and parallel asynchronous scraping engine.

UPDATED: Now uses a "Hybrid Fetching" strategy.
1. Tries a fast 'httpx' scrape first.
2. Analyzes HTML for "empty shell" markers.
3. Only uses slow, robust 'Playwright' as a fallback.
"""
import os
import logging
import concurrent.futures
import time
import argparse
import asyncio
from urllib.parse import urlparse
from datetime import datetime, timezone
from tqdm import tqdm
from typing import List, Tuple, Optional

import numpy as np
from bs4 import BeautifulSoup # <-- NEW IMPORT
from playwright.async_api import async_playwright, Browser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Import shared services from factory
from factory import chroma, embeddings
# Import shared helpers from utils
from utils import (
    clean_html, embed_texts, embed_query_text, cosine_sim,
    _indexed_urls, google_search_async, HEADERS,
    fetch_page_fast_async  # <-- NEW: Import the "fast pass" fetcher
)
# Import settings from config
import config

# -----------------------------------------------
# ASYNC GOOGLE SEARCH + PLAYWRIGHT FETCH
# -----------------------------------------------

async def dynamic_google_search_async(query: str, max_results: int = 10) -> List[str]:
    # (This function is correct and unchanged)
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

# --- *** NEW: HYBRID FETCH LOGIC *** ---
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
    Implements the "static-first, dynamic-only-if-needed" strategy.
    """
    # 1. Fast Pass: Try with httpx first
    url, fast_html = await fetch_page_fast_async(url)
    
    if fast_html:
        # 2. Analyze the HTML
        if not is_html_shell(fast_html):
            # "Good enough!" - it's a static site.
            logging.info(f"[Fast Pass] Scraped static content from: {url}")
            return url, clean_html(fast_html) # Clean and return
        else:
            # "Empty shell" - it's a JS-heavy site.
            logging.warning(f"[Slow Pass] Static HTML for {url} is an empty shell. Using Playwright...")
    else:
        # Fast pass failed (e.g., 403), must use slow pass
        logging.warning(f"[Slow Pass] Fast fetch failed for {url}. Using Playwright...")

    # 3. Slow Pass: Use robust Playwright
    # Note: fetch_page_robust_async *already* returns cleaned HTML
    return await fetch_page_robust_async(browser, url)
# --- *** END OF HYBRID LOGIC *** ---


# -----------------------------------------------
# OPTIMIZED BATCH-BASED PIPELINE
# -----------------------------------------------

# ... (is_relevant_by_vector and deduplicate_by_vector are unchanged) ...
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
    cosine_threshold = 1.0 - distance_threshold 
    try:
        neighbors = chroma.similarity_search_by_vector_with_relevance_scores(
            embedding=list(candidate_emb), 
            k=1
        )
        if not neighbors:
            return True 
        doc, score = neighbors[0]
        if score > cosine_threshold:
            return False 
        else:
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
        
        # --- *** THIS IS THE CHANGE *** ---
        # Call the new hybrid function instead of the old robust one
        tasks = [hybrid_fetch_page_async(browser, url) for url in urls]
        # --- *** END OF CHANGE *** ---
        
        results = []
        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Scraping"):
            results.append(await f)
        await browser.close()
        fetched = [res for res in results if res[1]]

    if not fetched:
        logging.warning("No pages fetched to index.")
        return 0

    # --- 2. BATCH PROCESSING & EMBEDDING ---
    # (This section is unchanged - it's already optimized for batching)
    logging.info(f"Splitting, embedding, and filtering {len(fetched)} documents...")
    final_docs_to_add: List[Document] = []
    final_embeddings_to_add: List[List[float]] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    q_emb = embed_query_text(topic) if topic else np.array([])
    
    for url, text in tqdm(fetched, desc="Processing"):
        parsed = urlparse(url)
        domain = parsed.netloc or ""
        doc = Document(page_content=text, metadata={}) 
        chunks = splitter.split_documents([doc])
        if not chunks:
            continue
        chunk_texts = [c.page_content for c in chunks]
        try:
            chunk_embeddings = embed_texts(chunk_texts)
        except Exception as e:
            logging.error(f"Failed to batch embed chunks for {url}: {e}")
            continue

        for i, chunk_doc in enumerate(chunks):
            chunk_emb = chunk_embeddings[i]
            if q_emb.size > 0:
                if not is_relevant_by_vector(q_emb, chunk_emb):
                    continue
            if not deduplicate_by_vector(chunk_emb):
                continue
            chunk_doc.metadata = {
                "source": url,
                "domain": domain,
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "topic": topic
            }
            final_docs_to_add.append(chunk_doc)
            final_embeddings_to_add.append(list(chunk_emb))

    if not final_docs_to_add:
        logging.info("No documents passed the relevance/dedup filters.")
        return 0
        
    # --- 3. BATCH DATABASE WRITE ---
    # (This section is unchanged)
    logging.info(f"Adding {len(final_docs_to_add)} new chunks to vector store...")
    try:
        chroma.add_documents(
            documents=final_docs_to_add,
            embeddings=final_embeddings_to_add
        )
    except Exception as e:
         logging.error(f"Failed to add documents with pre-computed embeddings: {e}")
         try:
             logging.info("Falling back to standard add_documents()...")
             chroma.add_documents(documents=final_docs_to_add)
         except Exception as e2:
             logging.error(f"Chroma fallback add also failed: {e2}")
    try:
        chroma.persist()
    except Exception as e:
        logging.warning(f"Chroma persist failed: {e}")
    logging.info(f"Indexed {len(final_docs_to_add)} new chunks.")
    return len(final_docs_to_add)

# -----------------------------------------------
# SYNC ENTRYPOINTS & WATCH MODE
# (These are UNCHANGED)
# -----------------------------------------------

def index_urls(urls: List[str], topic: Optional[str] = None) -> int:
    # (Same as before)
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
    # (Same as before)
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
    # (Same as before)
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
    # (Same as before)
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
    # (Same as before)
    parser = argparse.ArgumentParser(description="Offline Indexing Worker")
    parser.add_argument("--file", type=str, help="Path to a text file with one topic per line for batch indexing.")
    parser.add_argument("--query", type=str, help="A single query to search and index.")
    parser.add_argument("--watch", action="store_true", help=f"Run in watch mode, monitoring {config.INDEXING_QUEUE_FILE}.")
    args = parser.parse_args()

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