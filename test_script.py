# # import requests

# # API_KEY = "AIzaSyBQp7Gz91tXVH4n1k3TWjjXjRIk8_Mxe6w"
# # CX = "e7ba58d9423dc4149"
# # query = "Mega We Care CEO"

# # url = f"https://www.googleapis.com/customsearch/v1?q={query}&cx={CX}&key={API_KEY}"
# # resp = requests.get(url)
# # print(resp.status_code)
# # print(resp.json().get("items", []))


# import os
# import requests
# import json
# from dotenv import load_dotenv

# load_dotenv()

# k = os.getenv("GOOGLE_API_KEY")
# cx = os.getenv("CUSTOM_GOOGLE_CX")

# q = "which stocks to buy in December 2025 to gain more profit in indian stock market?"

# base = "https://www.googleapis.com/customsearch/v1"
# params = {
#     "q": q,
#     "cx": cx,
#     "key": k,
#     "num": 10
# }

# r = requests.get(base, params=params, timeout=15)

# # Strict error handling
# try:
#     r.raise_for_status()
# except requests.HTTPError as exc:
#     print("HTTP error:", exc)
#     print("Response content:", repr(r.text))
#     raise

# # Print to console if you want to see it right away
# print("STATUS:", r.status_code)
# print("REPR(TEXT) (first 500 chars):", repr(r.text[:500]))

# # Parse JSON safely
# try:
#     data = r.json()
# except ValueError as e:
#     print("Failed to parse JSON:", e)
#     print("Raw response:", repr(r.text[:2000]))
#     raise

# # Extract links
# links = [item.get("link") for item in data.get("items", [])]

# # Save a nice JSON file
# out = {
#     "request_url": r.url,
#     "status_code": r.status_code,
#     "links": links,
#     "raw_json_preview": data  # careful: might be large; you can trim if needed
# }

# file_path = "google_search_output.json"
# with open(file_path, "w", encoding="utf-8") as f:
#     json.dump(out, f, indent=2, ensure_ascii=False)

# print(f"Saved output to: {file_path}")


# app.py
# Streamlit app: Google Custom Search + Embeddings + Q&A
# Patched with:
# - paging (fetch >10 results) via google_custom_search_paged
# - robust search with query variants and lexical coverage (robust_search_and_items)
# - trafilatura extraction + disk cache for page bodies
# - hybrid scoring (semantic + lexical + rank boost)
# - debug panel that shows top candidate scores and sources

# import os
# import json
# import time
# import traceback
# import hashlib
# from typing import Any, Dict, List, Optional
# from urllib.parse import urlparse

# import requests
# import pandas as pd
# import streamlit as st
# from dotenv import load_dotenv
# from sentence_transformers import SentenceTransformer, util
# import trafilatura
# from bs4 import BeautifulSoup

# load_dotenv()

# st.set_page_config(page_title="Google Custom Search + Embeddings + Q&A", layout="wide")
# st.title("Google Custom Search → JSON viewer, embeddings & Q&A")

# # ---------------------------
# # Config / cache
# # ---------------------------
# CACHE_DIR = os.path.join(".", "page_cache")
# os.makedirs(CACHE_DIR, exist_ok=True)

# if "data" not in st.session_state:
#     st.session_state["data"] = None
# if "items" not in st.session_state:
#     st.session_state["items"] = []
# if "raw_response_text" not in st.session_state:
#     st.session_state["raw_response_text"] = ""
# if "last_error" not in st.session_state:
#     st.session_state["last_error"] = None

# # ---------------------------
# # Helpers: cache path
# # ---------------------------

# def _url_to_cache_path(url: str) -> str:
#     h = hashlib.sha1(url.encode("utf-8")).hexdigest()
#     return os.path.join(CACHE_DIR, f"{h}.json")


# def load_cached_page_text(url: str) -> Optional[Dict[str, Any]]:
#     path = _url_to_cache_path(url)
#     if os.path.exists(path):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 return json.load(f)
#         except Exception:
#             return None
#     return None


# def save_cached_page_text_meta(url: str, meta: Dict[str, Any]) -> None:
#     path = _url_to_cache_path(url)
#     try:
#         with open(path, "w", encoding="utf-8") as f:
#             json.dump(meta, f, ensure_ascii=False, indent=2)
#     except Exception:
#         pass

# # ---------------------------
# # Utilities
# # ---------------------------

# def safe_get_secret(key: str) -> Optional[str]:
#     try:
#         if hasattr(st, "secrets") and key in st.secrets:
#             return st.secrets[key]
#     except Exception:
#         pass
#     return os.getenv(key)

# @st.cache_resource
# def load_st_model(name: str) -> SentenceTransformer:
#     return SentenceTransformer(name)

# # ---------------------------
# # Google CSE: single and paged
# # ---------------------------

# def google_custom_search(query: str, cx: str, key: str, num: int = 10, start: int = 1, timeout: int = 15) -> Dict[str, Any]:
#     base = "https://www.googleapis.com/customsearch/v1"
#     params = {"q": query, "cx": cx, "key": key, "num": num, "start": start}
#     r = requests.get(base, params=params, timeout=timeout)
#     r.raise_for_status()
#     return r.json()


# def google_custom_search_paged(query: str, cx: str, key: str, num_total: int = 30, timeout: int = 15) -> Dict[str, Any]:
#     base = "https://www.googleapis.com/customsearch/v1"
#     results = []
#     seen = set()
#     per = 10
#     # start is 1-based
#     for start in range(1, num_total + 1, per):
#         params = {"q": query, "cx": cx, "key": key, "num": min(per, num_total - len(results)), "start": start}
#         r = requests.get(base, params=params, timeout=timeout)
#         r.raise_for_status()
#         data = r.json()
#         items = data.get("items", []) or []
#         for it in items:
#             link = it.get("link")
#             if link and link not in seen:
#                 seen.add(link)
#                 results.append(it)
#         if len(results) >= num_total:
#             break
#         if len(items) < params["num"]:
#             break
#     return {"items": results}

# # ---------------------------
# # Robust search helpers
# # ---------------------------

# def generate_query_variants(query: str, important_phrase: Optional[str] = None) -> List[str]:
#     variants = [query]
#     if important_phrase:
#         variants.append(f'"{important_phrase}" {query}')
#         variants.append(f'{query} "{important_phrase}"')
#     variants.append(f'"{query}"')
#     tokens = [t for t in query.split() if len(t) > 2]
#     if tokens:
#         variants.append(" ".join(tokens))
#         if len(tokens) > 1:
#             variants.append(" ".join([f'"{t}"' for t in tokens[:2]]))
#     # dedupe preserving order
#     seen = set()
#     out = []
#     for v in variants:
#         if v not in seen:
#             seen.add(v)
#             out.append(v)
#     return out


# def lexical_coverage(raw_items: List[Dict[str, Any]], query: str) -> float:
#     q_terms = [w.strip(".,").lower() for w in query.split() if w.strip()]
#     if not q_terms:
#         return 0.0
#     hits = 0
#     total = 0
#     for it in raw_items:
#         text = " ".join(filter(None, [it.get("title", ""), it.get("snippet", "")])).lower()
#         total += 1
#         if any(q in text for q in q_terms):
#             hits += 1
#     return hits / max(1, total)


# def robust_search_and_items(query: str, cx: str, key: str, desired_results: int = 30, lexical_threshold: float = 0.25) -> List[Dict[str, Any]]:
#     # 1) try paged results for the original query
#     data = google_custom_search_paged(query, cx, key, num_total=desired_results)
#     raw_items = data.get("items", [])
#     cov = lexical_coverage(raw_items, query)
#     if cov >= lexical_threshold:
#         return extract_items(data)
#     # 2) try variants
#     for variant in generate_query_variants(query):
#         data_v = google_custom_search_paged(variant, cx, key, num_total=desired_results)
#         if lexical_coverage(data_v.get("items", []), query) >= lexical_threshold:
#             return extract_items(data_v)
#     # fallback to initial extraction
#     return extract_items(data)

# # ---------------------------
# # Extract items + save json
# # ---------------------------

# def extract_items(google_json: Dict[str, Any]) -> List[Dict[str, Any]]:
#     if not isinstance(google_json, dict):
#         return []
#     items = google_json.get("items", []) or []
#     rows: List[Dict[str, Any]] = []
#     for it in items:
#         if not isinstance(it, dict):
#             continue
#         title = it.get("title")
#         link = it.get("link")
#         snippet = it.get("snippet") or it.get("htmlSnippet") or ""
#         combined = " - ".join([seg for seg in (title, snippet, link) if seg])
#         rows.append({"title": title, "link": link, "snippet": snippet, "combined": combined, "raw": it})
#     return rows


# def save_json(path: str, payload: Any) -> None:
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(payload, f, indent=2, ensure_ascii=False)

# # ---------------------------
# # Fetch + extract page text (robust) and cache metadata
# # ---------------------------

# def fetch_and_cache_page_text(url: str, timeout: int = 10, force_refresh: bool = False) -> str:
#     if not (url and (url.startswith("http://") or url.startswith("https://"))):
#         return ""
#     cache_path = _url_to_cache_path(url)
#     if not force_refresh and os.path.exists(cache_path):
#         try:
#             cached = load_cached_page_text(url)
#             if cached and "page_text" in cached:
#                 return cached.get("page_text", "") or ""
#         except Exception:
#             pass
#     headers = {
#         "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
#     }
#     result = {"url": url, "page_text": "", "status": None, "html_len": 0, "extracted_by": None, "fetched_at": int(time.time()), "error": None}
#     try:
#         resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
#         result["status"] = resp.status_code
#         html = resp.text or ""
#         result["html_len"] = len(html)
#         if resp.status_code != 200 or len(html.strip()) == 0:
#             save_cached_page_text_meta(url, result)
#             return ""
#         # try trafilatura
#         try:
#             extracted = trafilatura.extract(html, include_comments=False, include_tables=False)
#         except Exception:
#             extracted = None
#         if extracted and len(extracted.strip()) > 50:
#             txt = " ".join(extracted.split())[:200000]
#             result["page_text"] = txt
#             result["extracted_by"] = "trafilatura"
#             save_cached_page_text_meta(url, result)
#             return txt
#         # fallback to BS4 visible-text
#         try:
#             soup = BeautifulSoup(html, "html.parser")
#             for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form", "input"]):
#                 tag.extract()
#             visible_text = soup.get_text(separator=" ")
#             visible_text = " ".join(visible_text.split())
#             if len(visible_text) > 200:
#                 txt = visible_text[:200000]
#                 result["page_text"] = txt
#                 result["extracted_by"] = "bs4"
#                 save_cached_page_text_meta(url, result)
#                 return txt
#         except Exception:
#             pass
#         # couldn't extract
#         save_cached_page_text_meta(url, result)
#         return ""
#     except Exception as exc:
#         result["error"] = repr(exc)[:1000]
#         save_cached_page_text_meta(url, result)
#         return ""

# # ---------------------------
# # Safe session helpers
# # ---------------------------

# def get_items() -> List[Dict[str, Any]]:
#     val = st.session_state.get("items", [])
#     if callable(val):
#         st.warning("session_state['items'] contained a callable — resetting to [].")
#         st.session_state["items"] = []
#         return []
#     if val is None:
#         return []
#     if isinstance(val, list):
#         return val
#     if isinstance(val, dict):
#         if "items" in val and isinstance(val["items"], list):
#             try:
#                 coerced = extract_items(val)
#                 st.session_state["items"] = coerced
#                 return coerced
#             except Exception:
#                 st.session_state["items"] = []
#                 return []
#         try:
#             coerced = extract_items(val)
#             st.session_state["items"] = coerced
#             return coerced
#         except Exception:
#             st.session_state["items"] = []
#             return []
#     try:
#         maybe = list(val)
#         if all(isinstance(x, dict) for x in maybe):
#             st.session_state["items"] = maybe
#             return maybe
#     except Exception:
#         pass
#     st.session_state["items"] = []
#     return []


# def set_items(value: Any) -> None:
#     if callable(value):
#         st.warning("Attempt to set session_state['items'] to a callable — ignoring and setting to [].")
#         st.session_state["items"] = []
#         return
#     if isinstance(value, list):
#         st.session_state["items"] = value
#         return
#     if isinstance(value, tuple):
#         st.session_state["items"] = list(value)
#         return
#     if isinstance(value, dict) and "items" in value and isinstance(value["items"], list):
#         st.session_state["items"] = extract_items(value)
#         return
#     try:
#         coerced = extract_items(value) if isinstance(value, dict) else list(value)
#         st.session_state["items"] = coerced
#     except Exception:
#         st.session_state["items"] = []

# # ---------------------------
# # Q/A helpers
# # ---------------------------

# def split_to_sentences(text: str) -> List[str]:
#     if not text:
#         return []
#     text = text.replace("", " ").replace("", " ")
#     parts: List[str] = []
#     for seg in text.split("."):
#         s = seg.strip()
#         if s:
#             parts.append(s + ".")
#     return parts


# def build_candidates_from_items(items: List[Dict[str, Any]], fetch_pages: bool = False, pages_to_fetch: int = 3) -> List[tuple]:
#     candidates: List[tuple] = []
#     for it in items:
#         title = (it.get("title") or "").strip()
#         snippet = (it.get("snippet") or "").strip()
#         link = it.get("link") or ""
#         provenance = (title + " — " + snippet) if (title or snippet) else link
#         # prefer page_text later; add title/snippet first
#         if title:
#             candidates.append((title, link, provenance))
#         for sent in split_to_sentences(snippet):
#             if len(sent) > 30:
#                 candidates.append((sent, link, provenance))
#         if not title and not snippet and link:
#             candidates.append((link, link, provenance))
#     if fetch_pages:
#         seen = set()
#         to_fetch_idx = []
#         for idx, it in enumerate(items):
#             link = it.get("link") or ""
#             if link and link not in seen:
#                 seen.add(link)
#                 to_fetch_idx.append(idx)
#             if len(to_fetch_idx) >= pages_to_fetch:
#                 break
#         for idx in to_fetch_idx:
#             it = items[idx]
#             link = it.get("link") or ""
#             if not link:
#                 continue
#             page_text = it.get("page_text")
#             if not page_text:
#                 page_text = fetch_and_cache_page_text(link)
#                 if page_text:
#                     it["page_text"] = page_text
#             if page_text:
#                 for sent in split_to_sentences(page_text):
#                     if len(sent) > 60:
#                         candidates.append((sent, link, f"page:{link}"))
#                 excerpt = " ".join(page_text.split()[:50])
#                 combined = " - ".join([seg for seg in ((it.get("title") or ""), (it.get("snippet") or ""), excerpt) if seg])
#                 it["combined"] = combined
#     return candidates


# def top_k_extractive_answer(query: str, items: List[Dict[str, Any]], model_name: str = "all-MiniLM-L6-v2", top_k_sentences: int = 3, max_candidates: int = 500, fetch_pages: bool = False, pages_to_fetch: int = 3, alpha: float = 0.6, beta: float = 0.3, gamma: float = 0.1) -> Dict[str, Any]:
#     # Build candidates (includes page_text candidates when requested)
#     candidates = build_candidates_from_items(items, fetch_pages=fetch_pages, pages_to_fetch=pages_to_fetch)
#     if not candidates:
#         return {"answer_text": "", "selected": [], "all_candidates_count": 0}

#     # Optional lexical pre-filter: reduce candidates to those containing any query token
#     q_terms = [w.strip(".,").lower() for w in query.split() if w.strip()]
#     if q_terms:
#         filtered = [c for c in candidates if any(q in c[0].lower() for q in q_terms)]
#         if filtered:
#             candidates = filtered

#     if len(candidates) > max_candidates:
#         candidates = candidates[:max_candidates]

#     model = load_st_model(model_name)

#     texts = [c[0] for c in candidates]
#     links = [c[1] for c in candidates]
#     provs = [c[2] for c in candidates]

#     query_emb = model.encode(query, convert_to_tensor=True)
#     sent_embs = model.encode(texts, convert_to_tensor=True)
#     sim_scores = util.cos_sim(query_emb, sent_embs)[0].cpu().numpy()

#     # Build link->rank map from original items order (0-best)
#     link_rank = {}
#     for r_idx, it in enumerate(items):
#         l = it.get("link") or ""
#         if l and l not in link_rank:
#             link_rank[l] = r_idx

#     def lexical_score_fn(q_terms_local, text_local):
#         if not q_terms_local:
#             return 0.0
#         words = set(w.strip(".,").lower() for w in text_local.split())
#         return sum(1 for q in q_terms_local if q in words) / len(q_terms_local)

#     scored = []
#     for i, sem in enumerate(sim_scores):
#         text = texts[i]
#         link = links[i]
#         lex = lexical_score_fn(q_terms, text)
#         rk = link_rank.get(link, len(link_rank))
#         rank_boost = 1.0 / (1 + rk)
#         combined = alpha * float(sem) + beta * lex + gamma * rank_boost
#         scored.append({
#             "index": i,
#             "score": combined,
#             "semantic_score": float(sem),
#             "lexical_score": lex,
#             "rank_boost": rank_boost,
#             "sentence": text,
#             "link": link,
#             "provenance": provs[i],
#         })

#     scored.sort(key=lambda x: x["score"], reverse=True)

#     # Selection with dedup blocking
#     selected = []
#     selected_texts: List[str] = []
#     for entry in scored:
#         s = entry["sentence"]
#         skip = False
#         for prev in selected_texts:
#             if s in prev or prev in s:
#                 skip = True
#                 break
#             sset = set(w.strip(".,").lower() for w in s.split())
#             pset = set(w.strip(".,").lower() for w in prev.split())
#             if len(sset & pset) / max(1, min(len(sset), len(pset))) > 0.9:
#                 skip = True
#                 break
#         if skip:
#             continue
#         selected.append(entry)
#         selected_texts.append(s)
#         if len(selected) >= top_k_sentences:
#             break

#     answer_text = " ".join([e["sentence"].strip() for e in selected])
#     return {"answer_text": answer_text, "selected": selected, "all_candidates_count": len(texts), "debug_scored": scored}

# # ---------------------------
# # Sidebar / UI
# # ---------------------------
# st.sidebar.header("Configuration")
# api_key = st.sidebar.text_input("GOOGLE_API_KEY (or put in .env / Streamlit secrets)", value=safe_get_secret("GOOGLE_API_KEY") or "")
# cx = st.sidebar.text_input("CUSTOM_GOOGLE_CX (or put in .env / Streamlit secrets)", value=safe_get_secret("CUSTOM_GOOGLE_CX") or "")
# num = st.sidebar.slider("Number of results (single page)", 1, 10, 10)
# model_choice = st.sidebar.selectbox("SentenceTransformer model (for embeddings)", options=["paraphrase-MiniLM-L6-v2", "all-MiniLM-L6-v2", "paraphrase-mpnet-base-v2", "BAAI/bge-large-en-v1.5"], index=0)
# save_folder = st.sidebar.text_input("Save folder (local)", value=".")
# os.makedirs(save_folder, exist_ok=True)
# st.sidebar.markdown("---")
# st.sidebar.caption("Tip: you can also add GOOGLE_API_KEY and CUSTOM_GOOGLE_CX to a .env file or Streamlit secrets.")

# # ---------------------------
# # Main: search UI
# # ---------------------------
# st.subheader("Run Google Custom Search")
# query = st.text_input("Query", value="who is wife of dr shrikant shinde?")
# run_search = st.button("Run search (robust)")

# if run_search:
#     if not api_key or not cx:
#         st.error("Please provide GOOGLE_API_KEY and CUSTOM_GOOGLE_CX in the sidebar (or .env / streamlit secrets).")
#     else:
#         with st.spinner("Calling Google Custom Search (paged + variants)..."):
#             try:
#                 items = robust_search_and_items(query, cx, api_key, desired_results=30, lexical_threshold=0.25)
#                 set_items(items)
#                 st.success(f"Found {len(items)} items (after robust search)")
#             except Exception as e:
#                 st.session_state["last_error"] = str(e)
#                 st.exception(f"Search failed: {e}")

# # ---------------------------
# # Show extracted items and preview
# # ---------------------------
# st.session_state["items"] = get_items()

# if st.session_state["data"] is not None and st.session_state["items"]:
#     items = st.session_state["items"]
# else:
#     items = st.session_state["items"]

# if items:
#     try:
#         df = pd.DataFrame([{"title": it.get("title"), "link": it.get("link"), "snippet": it.get("snippet"), "page_preview": (it.get("page_text") or "")[:200]} for it in items])
#     except Exception as e:
#         st.exception(f"Failed to build DataFrame from items: {e}")
#         df = pd.DataFrame([], columns=["title", "link", "snippet", "page_preview"])
#     st.markdown("#### Extracted items (title / link / snippet / page_preview)")
#     st.dataframe(df, use_container_width=True)

#     # Embeddings UI
#     st.markdown("#### Embeddings")
#     if st.button("Generate embeddings for extracted items"):
#         try:
#             with st.spinner(f"Loading model '{model_choice}'..."):
#                 model = load_st_model(model_choice)
#             texts = [it.get("combined", "") for it in items]
#             with st.spinner("Computing embeddings..."):
#                 embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
#             st.success(f"Computed {len(embeddings)} embeddings — each vector length {embeddings.shape[1]}")
#             df_display = df.copy()
#             df_display["embedding_len"] = [len(vec) for vec in embeddings]
#             st.dataframe(df_display, use_container_width=True)
#             if len(embeddings) > 0:
#                 idx = st.number_input("Inspect embedding index (0-based)", min_value=0, max_value=len(embeddings) - 1, value=0)
#                 st.code(json.dumps({"index": int(idx), "embedding_sample": embeddings[int(idx)].tolist()[:20]}, indent=2))
#             if st.button("Save embeddings to disk (JSON)"):
#                 emb_path = os.path.join(save_folder, f"google_search_embeddings_{model_choice.replace('/', '_')}.json")
#                 out = {"model": model_choice, "n_items": len(items), "items": []}
#                 for it, emb in zip(items, embeddings):
#                     out["items"].append({"title": it.get("title"), "link": it.get("link"), "snippet": it.get("snippet"), "embedding": emb.tolist()})
#                 save_json(emb_path, out)
#                 st.success(f"Saved embeddings JSON to {emb_path}")
#         except Exception as e:
#             st.exception(f"Failed to generate embeddings: {e}")

# # ---------------------------
# # Upload existing JSON
# # ---------------------------
# st.markdown("---")
# st.subheader("Or: Upload a saved JSON response to inspect / edit")
# upload = st.file_uploader("Upload google_search_output.json or raw Google JSON", type=["json"])
# if upload is not None:
#     try:
#         uploaded_data = json.load(upload)
#         st.write("Uploaded JSON preview:")
#         st.json(uploaded_data)
#         if isinstance(uploaded_data, dict) and "raw_json_preview" in uploaded_data:
#             st.session_state["data"] = uploaded_data["raw_json_preview"]
#         else:
#             st.session_state["data"] = uploaded_data
#         edited = st.text_area("Edit uploaded JSON (optional)", value=json.dumps(st.session_state["data"], indent=2, ensure_ascii=False), height=300)
#         if st.button("Save uploaded edited JSON"):
#             try:
#                 parsed = json.loads(edited)
#                 st.session_state["data"] = parsed
#                 outpath = os.path.join(save_folder, "uploaded_edited_google_search.json")
#                 save_json(outpath, parsed)
#                 st.success(f"Saved edited uploaded JSON to {outpath}")
#             except Exception as e:
#                 st.exception(f"Failed to parse edited JSON: {e}")
#         set_items(extract_items(st.session_state["data"]))
#     except Exception as e:
#         st.exception(f"Failed reading uploaded JSON: {e}")

# # ---------------------------
# # Q/A from JSON results
# # ---------------------------
# st.markdown("---")
# st.markdown("## Generate concise answer from JSON results")
# with st.expander("Answer generation options"):
#     ans_model = st.selectbox("SentenceTransformer model for ranking (Q&A)", options=["all-MiniLM-L6-v2", "paraphrase-MiniLM-L6-v2", "paraphrase-mpnet-base-v2", "BAAI/bge-large-en-v1.5"], index=0)
#     top_k = st.slider("Number of sentences in final answer", 1, 5, 2)
#     max_cand = st.number_input("Max candidate sentences to consider", min_value=50, max_value=2000, value=500, step=50)
#     use_fallback_without_model = st.checkbox("If model fails, fallback to top snippet", value=True)
#     fetch_pages = st.checkbox("Fetch page content for top results (slower)", value=False)
#     pages_to_fetch = st.number_input("Pages to fetch (if enabled)", min_value=1, max_value=10, value=3)
#     show_debug = st.checkbox("Show debug panel for top candidates", value=True)

# st.session_state["items"] = get_items()
# if st.session_state["items"]:
#     query_for_answer = st.text_input("Question to answer (used for ranking)", value=query)
#     if st.button("Generate concise answer from current JSON"):
#         with st.spinner("Generating answer..."):
#             try:
#                 out = top_k_extractive_answer(
#                     query_for_answer,
#                     st.session_state["items"],
#                     model_name=ans_model,
#                     top_k_sentences=top_k,
#                     max_candidates=max_cand,
#                     fetch_pages=fetch_pages,
#                     pages_to_fetch=pages_to_fetch,
#                 )
#                 if out["answer_text"]:
#                     st.markdown("### Concise answer")
#                     st.write(out["answer_text"])
#                     st.markdown("#### Sources & selected sentences (traceability)")
#                     for idx, sel in enumerate(out["selected"]):
#                         display_link = sel["link"] if sel["link"] else sel["provenance"]
#                         st.markdown(f"{idx+1}. **{sel['sentence'].strip()}** — _source:_ {display_link} (score: {sel['score']:.3f})")
#                 else:
#                     if use_fallback_without_model and st.session_state["items"]:
#                         top_item = st.session_state["items"][0] if st.session_state["items"] else {}
#                         fallback_text = (top_item.get("title") or "") + " — " + (top_item.get("snippet") or "")
#                         st.warning("Model returned no extractive sentences. Falling back to top snippet.")
#                         st.write(fallback_text)
#                     else:
#                         st.info("No answer could be generated from the provided JSON.")

#                 # Debug panel
#                 if show_debug and out.get("debug_scored"):
#                     st.markdown("---")
#                     st.markdown("#### Debug: top candidate scores & sources")
#                     for s in out["debug_scored"][:20]:
#                         st.write(f"combined_score={s['score']:.4f} sem={s.get('semantic_score',0):.4f} lex={s.get('lexical_score',0):.2f} rank_boost={s.get('rank_boost',0):.3f}")
#                         st.write(f"source={s['link']}")
#                         st.write(s['sentence'][:600])
#                         st.write("---")

#             except Exception as e:
#                 st.exception(f"Answer generation failed: {e}")
#                 if use_fallback_without_model and st.session_state["items"]:
#                     top_item = st.session_state["items"][0] if st.session_state["items"] else {}
#                     fallback_text = (top_item.get("title") or "") + " — " + (top_item.get("snippet") or "")
#                     st.warning("Falling back to top snippet due to model error.")
#                     st.write(fallback_text)
# else:
#     st.info("No search items available yet. Run search or upload JSON and apply/edit first.")

# st.markdown("---")
# st.caption("This app inspects/edits Google Custom Search JSON, computes sentence-transformer embeddings, and generates concise extractive answers with traceable sources.") #correctly working code


# app.py
# Streamlit app: Google Custom Search + Embeddings + Q&A
# Patched with:
# - paging (fetch >10 results) via google_custom_search_paged
# - robust_search_and_items (query variants + lexical coverage)
# - trafilatura extraction + BeautifulSoup fallback + disk cache for page bodies
# - hybrid reranker (semantic + lexical + rank boost)
# - Groq (openai/gpt-oss-120b) generation step for natural answers
# - debug panel showing scores and provenance

# app.py
"""
Streamlit app: Google Custom Search + ScrapingBee rendering + embeddings + Q&A
- Robust requests + ScrapingBee fallback to avoid 403s
- Page caching (page_cache/<sha1>.json)
- Chunk -> embeddings -> retrieval pipeline for long conversational answers
- Extractive hybrid ranker + optional GROQ generation (concise or long chatty)
"""

import os
import json
import time
import hashlib
from typing import Any, Dict, List, Optional
import requests
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
import trafilatura
from bs4 import BeautifulSoup
import re
import numpy as np
import random

load_dotenv()

# ---------------------------
# Config / UI
# ---------------------------
st.set_page_config(page_title="Search → ScrapingBee → Embeddings → Q&A", layout="wide")
st.title("Google Custom Search → ScrapingBee → Embeddings → Long-chat Q&A")

CACHE_DIR = os.path.join(".", "page_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# Session defaults
st.session_state.setdefault("items", [])
st.session_state.setdefault("chunk_index", None)
st.session_state.setdefault("last_error", None)

# ---------------------------
# Utilities: secrets, cache
# ---------------------------
def safe_get_secret(key: str) -> Optional[str]:
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key)

def _url_to_cache_path(url: str) -> str:
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{h}.json")

def load_cached_page_text(url: str) -> Optional[Dict[str, Any]]:
    path = _url_to_cache_path(url)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

def save_cached_page_text_meta(url: str, meta: Dict[str, Any]) -> None:
    path = _url_to_cache_path(url)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

# Load sentence-transformer model resource
@st.cache_resource
def load_st_model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)

# ---------------------------
# Google Custom Search (paged)
# ---------------------------
def google_custom_search_paged(query: str, cx: str, key: str, num_total: int = 30, timeout: int = 15) -> List[Dict[str, Any]]:
    base = "https://www.googleapis.com/customsearch/v1"
    results = []
    seen = set()
    per = 10
    for start in range(1, num_total + 1, per):
        num = min(per, num_total - len(results))
        params = {"q": query, "cx": cx, "key": key, "num": num, "start": start}
        r = requests.get(base, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        items = data.get("items", []) or []
        for it in items:
            link = it.get("link")
            if link and link not in seen:
                seen.add(link)
                results.append(it)
        if len(results) >= num_total:
            break
        if len(items) < num:
            break
    return results

def extract_items(raw_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for it in raw_items:
        title = it.get("title")
        link = it.get("link")
        snippet = it.get("snippet") or it.get("htmlSnippet") or ""
        combined = " - ".join([seg for seg in (title, snippet, link) if seg])
        row = {"title": title, "link": link, "snippet": snippet, "combined": combined, "raw": it}
        # populate cached page_text if present
        try:
            if link:
                cached = load_cached_page_text(link)
                if cached and cached.get("page_text"):
                    row["page_text"] = cached.get("page_text")
        except Exception:
            pass
        rows.append(row)
    return rows

# ---------------------------
# ScrapingBee wrapper (robust)
# ---------------------------
def fetch_via_scrapingbee(url: str, api_key: Optional[str] = None, render_js: bool = True, timeout: int = 30, extra_params: Optional[dict] = None) -> str:
    """
    Robust ScrapingBee call:
      - Accepts render_js True/False
      - Avoids sending empty extract_rules which causes 400 on some plans
      - If render_js True yields 400, caller can retry with render_js=False
    """
    key = api_key or safe_get_secret("SCRAPINGBEE_API_KEY")
    if not key:
        raise ValueError("SCRAPINGBEE_API_KEY not provided")
    base = "https://app.scrapingbee.com/api/v1/"
    params = {"api_key": key, "url": url, "render_js": "true" if render_js else "false"}
    if extra_params:
        for k, v in extra_params.items():
            if v is None:
                continue
            if k == "extract_rules" and (v == "" or v is None):
                continue
            params[k] = v
    r = requests.get(base, params=params, timeout=timeout)
    r.raise_for_status()
    return r.text

# ---------------------------
# Fetch & extract (requests -> ScrapingBee -> optional Playwright)
# ---------------------------
def extract_text_from_html(html: str) -> Optional[str]:
    """Try trafilatura then bs4 visible text fallback. Returns cleaned text or None."""
    try:
        extracted = trafilatura.extract(html, include_comments=False, include_tables=False)
    except Exception:
        extracted = None
    if extracted and len(extracted.strip()) > 50:
        return " ".join(extracted.split())
    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form", "input"]):
            tag.extract()
        visible_text = " ".join(soup.get_text(separator=" ").split())
        if visible_text and len(visible_text) > 200:
            return visible_text
    except Exception:
        pass
    return None

def fetch_and_cache_page_text(url: str, timeout: int = 12, force_refresh: bool = False, use_playwright: bool = False) -> str:
    """
    Fetch page text with caching and robust fallbacks:
      1. Return cached page_text unless force_refresh.
      2. Try simple requests (multiple UAs).
      3. If blocked / not enough content => try ScrapingBee (JS render first, then non-JS).
      4. Optionally try Playwright (disabled by default).
      5. Save meta to cache and return extracted text or empty string.
    """
    if not (url and (url.startswith("http://") or url.startswith("https://"))):
        return ""

    cache_path = _url_to_cache_path(url)
    if not force_refresh and os.path.exists(cache_path):
        cached = load_cached_page_text(url)
        if cached and cached.get("page_text"):
            return cached.get("page_text", "")

    meta = {"url": url, "page_text": "", "status": None, "html_len": 0, "extracted_by": None,
            "fetched_at": int(time.time()), "error": None, "strategy_used": None, "extraction_attempt": []}

    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.1 Safari/605.1.15",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    ]

    session = requests.Session()
    try:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        retry_strategy = Retry(total=2, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
        session.mount("https://", HTTPAdapter(max_retries=retry_strategy))
        session.mount("http://", HTTPAdapter(max_retries=retry_strategy))
    except Exception:
        pass

    last_exc = None
    # 1) Try a few UAs with requests
    for ua in user_agents:
        headers = {
            "User-Agent": ua,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.google.com/",
        }
        try:
            resp = session.get(url, headers=headers, timeout=timeout, allow_redirects=True)
            meta["status"] = resp.status_code
            html = resp.text or ""
            meta["html_len"] = len(html)
            meta["extraction_attempt"].append({"method": "requests", "ua": ua, "status": resp.status_code, "html_len": len(html)})
            if resp.status_code == 200 and html.strip():
                txt = extract_text_from_html(html)
                if txt:
                    meta.update({"page_text": txt[:200000], "extracted_by": "trafilatura/bs4_requests", "strategy_used": "requests_trafilatura_bs4", "status": 200})
                    save_cached_page_text_meta(url, meta)
                    return meta["page_text"]
                # otherwise continue to try other UAs or fallbacks
            else:
                last_exc = f"requests status {resp.status_code}"
        except Exception as exc:
            last_exc = repr(exc)
            meta["extraction_attempt"].append({"requests_exception": repr(exc)[:1000]})
            continue

    # 2) If requests unsuccessful or limited content, try ScrapingBee (if key available)
    scrapingbee_key = safe_get_secret("SCRAPINGBEE_API_KEY")
    if scrapingbee_key:
        # try JS-rendered first; if fails with 400/blocked, retry with render_js=False
        for render_js in (True, False):
            try:
                sb_html = fetch_via_scrapingbee(url, api_key=scrapingbee_key, render_js=render_js, timeout=timeout)
                meta["extraction_attempt"].append({"method": "scrapingbee", "render_js": render_js, "html_len": len(sb_html)})
                txt = extract_text_from_html(sb_html)
                if txt:
                    meta.update({
                        "page_text": txt[:200000],
                        "extracted_by": "trafilatura/bs4_scrapingbee",
                        "strategy_used": f"scrapingbee_render_js={render_js}",
                        "status": 200
                    })
                    save_cached_page_text_meta(url, meta)
                    return meta["page_text"]
            except requests.HTTPError as he:
                # if 400 with render_js True, try non-JS; otherwise record and continue
                meta["extraction_attempt"].append({"scrapingbee_http_error": repr(he)[:1000]})
                last_exc = repr(he)
                # continue to next render_js option
            except Exception as exc:
                meta["extraction_attempt"].append({"scrapingbee_exception": repr(exc)[:1000]})
                last_exc = repr(exc)

    # 3) Optional Playwright fallback (disabled by default)
    if use_playwright:
        try:
            from playwright.sync_api import sync_playwright
            meta["extraction_attempt"].append({"method": "playwright_start"})
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
                page = browser.new_page()
                page.set_default_navigation_timeout(timeout * 1000)
                page.goto(url, wait_until="networkidle")
                html = page.content()
                meta["extraction_attempt"].append({"method": "playwright", "html_len": len(html)})
                txt = extract_text_from_html(html)
                if txt:
                    meta.update({"page_text": txt[:200000], "extracted_by": "trafilatura_playwright", "strategy_used": "playwright_trafilatura", "status": 200})
                    save_cached_page_text_meta(url, meta)
                    try:
                        browser.close()
                    except Exception:
                        pass
                    return meta["page_text"]
                try:
                    browser.close()
                except Exception:
                    pass
        except Exception as exc:
            meta["extraction_attempt"].append({"playwright_error": repr(exc)[:1000]})
            last_exc = repr(exc)

    # final: store meta and return empty
    meta["error"] = last_exc[:1000] if last_exc else None
    save_cached_page_text_meta(url, meta)
    return ""

# ---------------------------
# Helpers: sentence splitting, chunking
# ---------------------------
def split_to_sentences(text: str) -> List[str]:
    if not text:
        return []
    t = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r'(?<=[\.\!\?])\s+', t)
    out = []
    for p in parts:
        s = p.strip()
        if not s:
            continue
        words = s.split()
        if len(words) > 250:
            for i in range(0, len(words), 200):
                chunk = " ".join(words[i: i + 200]).strip()
                if chunk:
                    out.append(chunk if chunk.endswith((".", "!", "?")) else chunk + ".")
        else:
            out.append(s if s.endswith((".", "!", "?")) else s + ".")
    return out

def chunk_text(text: str, chunk_size_words: int = 350, overlap_words: int = 75) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        chunk = " ".join(words[i: min(n, i + chunk_size_words)])
        chunks.append(chunk)
        i += chunk_size_words - overlap_words
    return chunks

# ---------------------------
# Build items -> chunk index -> embeddings
# ---------------------------
def build_chunk_index(items: List[Dict[str, Any]], model_name: str = "all-MiniLM-L6-v2") -> dict:
    model = load_st_model(model_name)
    chunks = []
    for it in items:
        link = it.get("link") or ""
        page_text = it.get("page_text") or ""
        if not page_text:
            continue
        for chunk in chunk_text(page_text, chunk_size_words=350, overlap_words=75):
            chunks.append({"text": chunk, "link": link})
    if not chunks:
        return {"chunks": [], "model_name": model_name, "model": model}
    texts = [c["text"] for c in chunks]
    embs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    for c, e in zip(chunks, embs):
        c["embedding"] = e.tolist() if isinstance(e, np.ndarray) else e
    return {"chunks": chunks, "model_name": model_name, "model": model}

def retrieve_top_chunks(index: dict, query: str, top_k: int = 6) -> List[dict]:
    if not index or not index.get("chunks"):
        return []
    model = index["model"]
    q_emb = model.encode(query, convert_to_numpy=True)
    sims = []
    for c in index["chunks"]:
        e = np.array(c.get("embedding"), dtype=float)
        if e is None or e.size == 0:
            sims.append(-1.0)
            continue
        try:
            # use dot/cosine
            score = float(util.cos_sim(q_emb, e).item())
        except Exception:
            score = float(np.dot(q_emb, e) / (np.linalg.norm(q_emb) * np.linalg.norm(e) + 1e-10))
        sims.append(score)
    ranked_idx = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
    return [{"text": index["chunks"][i]["text"], "link": index["chunks"][i]["link"], "score": sims[i], "idx": i} for i in ranked_idx]

# ---------------------------
# Extractive hybrid ranker
# ---------------------------
def build_candidates_from_items(items: List[Dict[str, Any]], fetch_pages: bool = False, pages_to_fetch: int = 3) -> List[tuple]:
    candidates = []
    for it in items:
        title = (it.get("title") or "").strip()
        snippet = (it.get("snippet") or "").strip()
        link = it.get("link") or ""
        provenance = (title + " — " + snippet) if (title or snippet) else link
        if title:
            candidates.append((title, link, provenance))
        if snippet:
            for s in split_to_sentences(snippet):
                if len(s) > 30:
                    candidates.append((s, link, provenance))
        page_text_cached = it.get("page_text") or ""
        if page_text_cached:
            for s in split_to_sentences(page_text_cached):
                if len(s) > 60:
                    candidates.append((s, link, f"page_cached:{link}"))
        if not title and not snippet and not page_text_cached and link:
            candidates.append((link, link, provenance))

    if fetch_pages:
        seen = set()
        to_fetch = []
        for idx, it in enumerate(items):
            l = it.get("link") or ""
            if l and l not in seen:
                seen.add(l)
                to_fetch.append(idx)
            if len(to_fetch) >= pages_to_fetch:
                break
        for idx in to_fetch:
            it = items[idx]
            link = it.get("link") or ""
            if not link:
                continue
            page_text = it.get("page_text")
            if not page_text:
                page_text = fetch_and_cache_page_text(link)
                if page_text:
                    it["page_text"] = page_text
            if page_text:
                for s in split_to_sentences(page_text):
                    if len(s) > 60:
                        candidates.append((s, link, f"page:{link}"))
                excerpt = " ".join(page_text.split()[:50])
                it["combined"] = " - ".join([seg for seg in ((it.get("title") or ""), (it.get("snippet") or ""), excerpt) if seg])
    return candidates

def top_k_extractive_answer(query: str, items: List[Dict[str, Any]], model_name: str = "all-MiniLM-L6-v2",
                            top_k_sentences: int = 3, max_candidates: int = 500, fetch_pages: bool = False,
                            pages_to_fetch: int = 3, alpha: float = 0.6, beta: float = 0.3, gamma: float = 0.1) -> Dict[str, Any]:
    debug = {"initial_items": len(items) if items else 0}
    candidates = build_candidates_from_items(items, fetch_pages=fetch_pages, pages_to_fetch=pages_to_fetch)

    if not candidates:
        # try fetching top pages defensively
        try:
            n_fetch = max(1, min(5, len(items)))
            fetched = False
            top_links = []
            for it in items:
                if it.get("page_text"):
                    top_links.append((it.get("link"), it))
            for it in items:
                l = it.get("link")
                if l and (l, it) not in top_links:
                    top_links.append((l, it))
            top_links = top_links[:n_fetch]
            for l, it in top_links:
                if not l:
                    continue
                page_text = it.get("page_text")
                if not page_text:
                    page_text = fetch_and_cache_page_text(l)
                    if page_text:
                        it["page_text"] = page_text
                        fetched = True
            candidates = build_candidates_from_items(items, fetch_pages=True, pages_to_fetch=n_fetch)
            debug["fallback_fetched"] = fetched
            debug["candidates_after_fetch"] = len(candidates)
        except Exception as e:
            debug["fetch_error"] = repr(e)

    if not candidates:
        return {"answer_text": "", "selected": [], "all_candidates_count": 0, "debug_scored": [], "debug": debug}

    q_terms = [w.strip(".,").lower() for w in query.split() if w.strip()]
    if q_terms:
        filtered = [c for c in candidates if any(q in c[0].lower() for q in q_terms)]
        if filtered and len(filtered) >= max(1, int(0.15 * max(1, len(candidates)))):
            candidates = filtered
            debug["filtered_by_qterms"] = len(candidates)

    if len(candidates) > max_candidates:
        candidates = candidates[:max_candidates]

    model = load_st_model(model_name)
    texts = [c[0] for c in candidates]
    links = [c[1] for c in candidates]
    provs = [c[2] for c in candidates]

    query_emb = model.encode(query, convert_to_tensor=True)
    sent_embs = model.encode(texts, convert_to_tensor=True)
    sim_scores = util.cos_sim(query_emb, sent_embs)[0].cpu().numpy()

    link_rank = {}
    for idx, it in enumerate(items):
        l = it.get("link") or ""
        if l and l not in link_rank:
            link_rank[l] = idx

    def lexical_score_fn(q_terms_local, text_local):
        if not q_terms_local:
            return 0.0
        words = set(w.strip(".,").lower() for w in text_local.split())
        return sum(1 for q in q_terms_local if q in words) / len(q_terms_local)

    scored = []
    for i, sem in enumerate(sim_scores):
        text = texts[i]
        link = links[i]
        lex = lexical_score_fn(q_terms, text)
        rk = link_rank.get(link, len(link_rank))
        rank_boost = 1.0 / (1 + rk)
        combined = alpha * float(sem) + beta * lex + gamma * rank_boost
        scored.append({"index": i, "score": combined, "semantic_score": float(sem), "lexical_score": lex,
                       "rank_boost": rank_boost, "sentence": text, "link": link, "provenance": provs[i]})
    scored.sort(key=lambda x: x["score"], reverse=True)

    selected = []
    selected_texts = []
    for entry in scored:
        s = entry["sentence"]
        skip = False
        for prev in selected_texts:
            if s in prev or prev in s:
                skip = True
                break
            sset = set(w.strip(".,").lower() for w in s.split())
            pset = set(w.strip(".,").lower() for w in prev.split())
            if len(sset & pset) / max(1, min(len(sset), len(pset))) > 0.9:
                skip = True
                break
        if skip:
            continue
        selected.append(entry)
        selected_texts.append(s)
        if len(selected) >= top_k_sentences:
            break

    answer_text = " ".join(e["sentence"].strip() for e in selected)
    return {"answer_text": answer_text, "selected": selected, "all_candidates_count": len(texts), "debug_scored": scored, "debug": debug}

# ---------------------------
# GROQ abstractive generators (concise + long)
# ---------------------------
def format_sources_for_prompt(selected_entries: List[dict], max_entries: int = 6, max_chars: int = 300) -> str:
    lines = []
    for i, s in enumerate(selected_entries[:max_entries], 1):
        link = s.get("link") or s.get("provenance") or ""
        text = s.get("sentence", "").strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[: max_chars - 1].rsplit(" ", 1)[0] + "…"
        lines.append(f"{i}. {text}  (source: {link})")
    return "\n".join(lines)

def generate_abstractive_answer_groq(groq_api_key: str, question: str, selected_entries: List[dict], style: str = "concise",
                                    model: str = "openai/gpt-oss-120b", max_tokens: int = 220, temperature: float = 0.15,
                                    groq_api_base: Optional[str] = None, timeout: int = 60) -> Dict[str, Any]:
    if not groq_api_key:
        raise ValueError("GROQ API key required")
    sources_block = format_sources_for_prompt(selected_entries, max_entries=6, max_chars=300)
    system_msg = "You are a concise, factual assistant. Use ONLY the facts in the excerpts."
    style_instr = "Write a concise one-paragraph answer." if style == "concise" else "Write a clear answer with 2-3 bullets."
    user_prompt = f"""Question: {question}

Sources (excerpts):
{sources_block}

Task:
- Using ONLY the excerpts above, provide a concise, factual answer.
- If insufficient evidence, say 'I don't know the exact answer from these sources.'
Output:
- Answer text.
- One line: Sources: <numbers>
"""
    messages = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_prompt}]
    GROQ_API_BASE = groq_api_base or os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")
    url = f"{GROQ_API_BASE}/chat/completions"
    headers = {"Authorization": f"Bearer {groq_api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": float(temperature), "max_tokens": int(max_tokens)}
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    j = resp.json()
    generated = ""
    try:
        choices = j.get("choices", [])
        if choices:
            first = choices[0]
            msg = first.get("message") or first.get("delta") or {}
            if isinstance(msg, dict) and "content" in msg:
                generated = (msg.get("content") or "").strip()
            else:
                generated = (first.get("text") or "") or ""
                generated = (generated or "").strip()
        if not generated:
            generated = (j.get("text") or j.get("response") or "") or ""
            generated = (generated or "").strip()
    except Exception:
        generated = ""
    # ensure Sources line present
    if not re.search(r"(?i)^\s*Sources\s*[:\-]", generated, flags=re.MULTILINE):
        if selected_entries:
            generated = generated.rstrip() + "\n\nSources: " + ", ".join(str(i+1) for i in range(min(len(selected_entries), 6)))
    return {"answer": generated, "raw_response": j}

def generate_long_chatty_answer_groq(groq_api_key: str, question: str, retrieved_chunks: List[dict],
                                    model: str = "openai/gpt-oss-120b", max_tokens: int = 600, temperature: float = 0.18,
                                    groq_api_base: Optional[str] = None, timeout: int = 120) -> Dict[str, Any]:
    if not groq_api_key:
        raise ValueError("GROQ API key required")
    context_lines = []
    for i, c in enumerate(retrieved_chunks, 1):
        t = c["text"].strip().replace("\n", " ")
        if len(t) > 800:
            t = t[:800].rsplit(" ", 1)[0] + "…"
        context_lines.append(f"{i}. {t} (source: {c.get('link')})")
    sources_block = "\n".join(context_lines) if context_lines else "No excerpts."
    system_msg = "You are a friendly assistant who answers in a conversational, helpful tone. Use ONLY the excerpts."
    user_prompt = f"""
Question: {question}

Context (top excerpts):
{sources_block}

Task:
- Using ONLY the provided excerpts, write a helpful conversational answer:
  1) Short summary (2-3 sentences),
  2) Explanation in 2-4 short paragraphs (use numbers/examples if present),
  3) 'What to do next' (1-2 sentences),
  4) 'Sources: 1, 3' line listing excerpts used.
If excerpts don't contain the answer, say you don't know and reference the best excerpts.
"""
    messages = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_prompt}]
    GROQ_API_BASE = groq_api_base or os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")
    url = f"{GROQ_API_BASE}/chat/completions"
    headers = {"Authorization": f"Bearer {groq_api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": float(temperature), "max_tokens": int(max_tokens)}
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    j = resp.json()
    generated = ""
    try:
        choices = j.get("choices", [])
        if choices:
            first = choices[0]
            msg = first.get("message") or first.get("delta") or {}
            if isinstance(msg, dict) and "content" in msg:
                generated = (msg.get("content") or "").strip()
            else:
                generated = (first.get("text") or "") or ""
                generated = (generated or "").strip()
        if not generated:
            generated = (j.get("text") or j.get("response") or "") or ""
            generated = (generated or "").strip()
    except Exception:
        generated = ""
    if not re.search(r"(?i)^\s*Sources\s*[:\-]", generated, flags=re.MULTILINE):
        if retrieved_chunks:
            used = ", ".join(str(i+1) for i in range(min(len(retrieved_chunks), 6)))
            generated = generated.rstrip() + "\n\nSources: " + used
    return {"answer": generated, "raw_response": j}

# ---------------------------
# Streamlit UI: configuration
# ---------------------------
st.sidebar.header("Configuration")
GOOGLE_API_KEY = st.sidebar.text_input("GOOGLE_API_KEY", value=safe_get_secret("GOOGLE_API_KEY") or "")
CUSTOM_GOOGLE_CX = st.sidebar.text_input("CUSTOM_GOOGLE_CX", value=safe_get_secret("CUSTOM_GOOGLE_CX") or "")
SCRAPINGBEE_API_KEY = st.sidebar.text_input("SCRAPINGBEE_API_KEY (optional)", value=safe_get_secret("SCRAPINGBEE_API_KEY") or "")
GROQ_API_KEY = st.sidebar.text_input("GROQ_API_KEY (optional)", value=safe_get_secret("GROQ_API_KEY") or "")
model_choice = st.sidebar.selectbox("SentenceTransformer model", options=["all-MiniLM-L6-v2", "paraphrase-MiniLM-L6-v2", "paraphrase-mpnet-base-v2"], index=0)
st.sidebar.markdown("---")
st.sidebar.caption("Put keys in env or Streamlit secrets. ScrapingBee helps with blocked sites / 403s.")

# ---------------------------
# Main: Search
# ---------------------------
st.subheader("Run Google Custom Search")
query = st.text_input("Query", value="best mutual funds in India")
run_search = st.button("Run search (paged)")

if run_search:
    if not GOOGLE_API_KEY or not CUSTOM_GOOGLE_CX:
        st.error("Set GOOGLE_API_KEY and CUSTOM_GOOGLE_CX in sidebar or environment.")
    else:
        with st.spinner("Calling Google Custom Search (paged)..."):
            try:
                raw_items = google_custom_search_paged(query, CUSTOM_GOOGLE_CX, GOOGLE_API_KEY, num_total=30)
                items = extract_items(raw_items)
                st.session_state["items"] = items
                st.success(f"Found {len(items)} items.")
            except Exception as e:
                st.exception(f"Search failed: {e}")

# ---------------------------
# Show items & prefetch
# ---------------------------
items = st.session_state.get("items", [])
if items:
    st.markdown("#### Search results (title / link / snippet / page_preview)")
    try:
        import pandas as pd
        df = pd.DataFrame([{"title": it.get("title"), "link": it.get("link"), "snippet": it.get("snippet"), "page_preview": (it.get("page_text") or "")[:400]} for it in items])
        st.dataframe(df, use_container_width=True)
    except Exception:
        st.write(items)

    col1, col2 = st.columns(2)
    with col1:
        n_prefetch = st.number_input("Pages to prefetch (top results)", 1, 10, 3)
        if st.button("Prefetch top pages (extract text)"):
            for i, it in enumerate(items[:n_prefetch]):
                link = it.get("link")
                if not link:
                    continue
                st.write(f"Fetching: {link}")
                txt = fetch_and_cache_page_text(link, timeout=20, force_refresh=False, use_playwright=False)
                if not txt and SCRAPINGBEE_API_KEY:
                    # Try explicit ScrapingBee attempt as last resort
                    try:
                        sb_html = fetch_via_scrapingbee(link, api_key=SCRAPINGBEE_API_KEY, render_js=True, timeout=25)
                        txt = extract_text_from_html(sb_html) or ""
                    except Exception as e:
                        st.warning(f"ScrapingBee attempt failed for {link}: {e}")
                if txt:
                    st.session_state["items"][i]["page_text"] = txt
                    st.success(f"Extracted {len(txt)} chars.")
                else:
                    st.warning(f"No text extracted from {link}. Inspect cache file.")

    with col2:
        if st.button("Build chunk index from available page_texts"):
            try:
                with st.spinner("Building chunk index and computing embeddings..."):
                    index = build_chunk_index(st.session_state["items"], model_name=model_choice)
                    st.session_state["chunk_index"] = index
                    st.success(f"Built chunk index with {len(index.get('chunks', []))} chunks.")
            except Exception as e:
                st.exception(f"Failed to build index: {e}")

    if st.button("Generate embeddings for result combined text"):
        try:
            model = load_st_model(model_choice)
            texts = [it.get("combined", "") for it in items]
            embs = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
            st.success(f"Computed {len(embs)} embeddings.")
        except Exception as e:
            st.exception(f"Embeddings failed: {e}")

# ---------------------------
# Q/A UI
# ---------------------------
st.markdown("---")
st.markdown("## Q&A from results")

with st.expander("Generation options"):
    ans_model = st.selectbox("Ranking model (SentenceTransformer)", options=["all-MiniLM-L6-v2", "paraphrase-MiniLM-L6-v2", "paraphrase-mpnet-base-v2"], index=0)
    top_k = st.slider("Extractive: number of sentences", 1, 5, 2)
    max_candidates = st.number_input("Max candidate sentences", 50, 2000, 500, step=50)
    fetch_pages_flag = st.checkbox("If no candidates: fetch page content for top links", value=False)
    pages_to_fetch = st.number_input("Pages to fetch for fallback", 1, 5, 3)
    show_debug = st.checkbox("Show debug for extractive", value=False)
    groq_model = st.selectbox("Groq model", options=["openai/gpt-oss-20b", "openai/gpt-oss-120b"], index=1)
    groq_temp = st.slider("Groq temperature", 0.0, 1.0, 0.15, 0.05)
    long_tokens = st.number_input("Max tokens (long conversational answer)", 128, 2000, 600, step=50)

st.session_state["items"] = get_items = lambda: st.session_state.get("items", [])  # convenience

if st.session_state.get("items"):
    q_for_answer = st.text_input("Question to answer (for ranking/generation)", value=query)
    if st.button("Generate concise extractive answer"):
        try:
            out = top_k_extractive_answer(q_for_answer, st.session_state["items"], model_name=ans_model, top_k_sentences=top_k, max_candidates=max_candidates, fetch_pages=fetch_pages_flag, pages_to_fetch=pages_to_fetch)
            if out["answer_text"]:
                st.markdown("### Extractive answer")
                st.write(out["answer_text"])
                st.markdown("#### Sources (selected sentences)")
                for i, s in enumerate(out["selected"], 1):
                    st.markdown(f"{i}. {s['sentence'].strip()} — _source:_ {s['link'] or s['provenance']} (score: {s['score']:.3f})")
            else:
                st.info("No extractive answer produced. Try fetching page content or increasing candidates.")
            if show_debug and out.get("debug_scored"):
                st.markdown("----\nExtractive debug")
                for s in out["debug_scored"][:20]:
                    st.write(f"combined={s['score']:.4f} sem={s['semantic_score']:.4f} lex={s['lexical_score']:.3f} rank_boost={s['rank_boost']:.3f}")
                    st.write(s['sentence'][:600])
                    st.write("---")
        except Exception as e:
            st.exception(f"Extractive generation failed: {e}")

    # GROQ concise (from selected)
    if GROQ_API_KEY and st.button("Generate concise natural answer (Groq)"):
        try:
            out = top_k_extractive_answer(q_for_answer, st.session_state["items"], model_name=ans_model, top_k_sentences=top_k, max_candidates=max_candidates, fetch_pages=fetch_pages_flag, pages_to_fetch=pages_to_fetch)
            sel = out["selected"][:6]
            if not sel:
                st.warning("No excerpts available for generation; prefetch pages / build index.")
            else:
                gen = generate_abstractive_answer_groq(GROQ_API_KEY, q_for_answer, sel, style="concise", model=groq_model, max_tokens=220, temperature=groq_temp)
                st.markdown("### Groq: concise natural answer")
                st.write(gen["answer"])
                st.markdown("#### Excerpts used")
                for i, s in enumerate(sel, 1):
                    st.markdown(f"{i}. {s['sentence'][:400]} — _source:_ {s.get('link') or s.get('provenance')}")
        except Exception as e:
            st.exception(f"Groq concise generation failed: {e}")
    elif not GROQ_API_KEY:
        st.info("Set GROQ_API_KEY to enable Groq generation.")

    # Long conversational (chunk -> retrieve -> generate)
    st.markdown("---")
    st.markdown("### Long conversational answers (auto retrieval + generation)")
    if st.session_state.get("chunk_index") and st.session_state["chunk_index"].get("chunks"):
        idx = st.session_state["chunk_index"]
        q_long = st.text_input("Question for long answer", value=q_for_answer or query)
        top_chunks = st.number_input("Top chunks to retrieve", 1, 12, 6)
        if st.button("Generate long conversational answer (Groq)"):
            if not GROQ_API_KEY:
                st.error("Set GROQ_API_KEY to enable Groq generation.")
            else:
                try:
                    retrieved = retrieve_top_chunks(idx, q_long, top_k=int(top_chunks))
                    if not retrieved:
                        st.warning("No chunks retrieved. Build chunk index or prefetch pages.")
                    else:
                        gen = generate_long_chatty_answer_groq(GROQ_API_KEY, q_long, retrieved, model=groq_model, max_tokens=int(long_tokens), temperature=float(groq_temp))
                        st.markdown("### Long conversational answer")
                        st.write(gen["answer"])
                        st.markdown("#### Retrieved excerpts")
                        for i, r in enumerate(retrieved, 1):
                            st.markdown(f"{i}. (score: {r['score']:.3f}) — _source:_ {r['link']}")
                except Exception as e:
                    st.exception(f"Long generation failed: {e}")
    else:
        st.info("No chunk index found. Use 'Build chunk index' after prefetching page_texts.")

else:
    st.info("No search items yet. Run search above or upload JSON externally and set st.session_state['items'].")

st.markdown("---")
st.caption("This app: Google Custom Search → ScrapingBee (avoid 403s) → extract text → chunk → embeddings → retrieval → Groq generation (concise or long conversational).")
