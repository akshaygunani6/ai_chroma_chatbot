
# # robust_rag_indexer_dynamic_spacy_patched.py
# """
# Full dynamic RAG pipeline with spaCy intent detection (lazy), Groq integration,
# combined reranker, embedding-dimension safety, targeted re-search for attribute queries,
# and added lexical/topic-change safety to avoid stale-topic retrieval.

# PATCHES included:
# - Lexical/topic-change checks to avoid stale-topic retrieval.
# - Forcing web-wide search for open/comparative questions (e.g., "best", "which is best").
# - Post-rerank verification: if the built context lacks lexical evidence/attribute/entity,
#   force a targeted web-search + reindex and re-retrieve once.
# """
# import os
# import logging
# import requests
# import concurrent.futures
# import shutil
# import re
# from datetime import datetime, timezone
# from urllib.parse import quote_plus, urlparse
# from typing import List, Tuple, Optional

# import numpy as np
# from bs4 import BeautifulSoup
# from tqdm import tqdm

# # Vectorstore / embeddings wrappers (adapt imports if needed)
# from langchain_community.vectorstores import Chroma
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_core.documents import Document

# from dotenv import load_dotenv

# # Optional cross-encoder reranker. Import only if available.
# try:
#     from sentence_transformers import CrossEncoder
#     CROSS_ENCODER_AVAILABLE = True
# except Exception:
#     CROSS_ENCODER_AVAILABLE = False

# # -------------------------
# # CONFIG / GLOBALS
# # -------------------------
# logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")

# load_dotenv()

# # Core settings
# CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
# CUSTOM_GOOGLE_CX = os.getenv("CUSTOM_GOOGLE_CX")
# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
# RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# LLM_MODEL_NAME = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")  # adapt as needed

# # Tunable thresholds
# RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.40))
# BEST_SCORE_WEAK = float(os.getenv("BEST_SCORE_WEAK", 0.30))
# MAX_CONTEXT_CHUNKS = int(os.getenv("MAX_CONTEXT_CHUNKS", 5))
# MAX_TOKENS_CONTEXT = int(os.getenv("MAX_TOKENS_CONTEXT", 1500))

# # New tunables for lexical/topic checks
# LEXICAL_THRESHOLD = float(os.getenv("LEXICAL_THRESHOLD", 0.20))
# TOP_LEXICAL_DOCS = int(os.getenv("TOP_LEXICAL_DOCS", 8))
# TOP_SIM_TOPIC_THRESHOLD = float(os.getenv("TOP_SIM_TOPIC_THRESHOLD", 0.15))

# # Comparative / open-question detection regex (used to force web search)
# COMPARATIVE_RE = re.compile(r"\b(best|top|compare|which (is|are)|recommend|vs\b|versus|better)\b", flags=re.IGNORECASE)

# # No denylist — allow results from any domain
# DENY_DOMAINS = set()

# # Conversation state
# _LAST_QUERY_EMB: Optional[np.ndarray] = None
# _LAST_QUERY_TEXT: Optional[str] = None

# # Session indexed URLs
# _indexed_urls = set()

# # -------------------------
# # Helper: determine embedding dimension and ensure Chroma compatibility
# # -------------------------


# def get_embedding_dim(model_name: str) -> int:
#     emb = HuggingFaceEmbeddings(model_name=model_name)
#     vec = emb.embed_query("test")
#     return len(vec)


# def ensure_chroma_for_model(chroma_dir: str, embedding_model_name: str, collection_name: str = "mega_corpus"):
#     """
#     Ensure a Chroma collection compatible with the given embedding dims is available.
#     If an existing DB is incompatible, create a new directory with the embedding model name appended.
#     Returns a tuple (chroma_instance, effective_chroma_dir, embeddings_instance)
#     """
#     logging.info("Checking embedding model and Chroma compatibility...")
#     embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
#     try:
#         test_emb = embeddings.embed_query("probe")
#         emb_dim = len(test_emb)
#     except Exception as e:
#         logging.warning(f"Embedding probe failed for {embedding_model_name}: {e}. Falling back to default dim 1536.")
#         emb_dim = 1536

#     # Try to instantiate Chroma with requested dir
#     try:
#         chroma = Chroma(collection_name=collection_name, persist_directory=chroma_dir, embedding_function=embeddings)
#         # quick probe to detect dimension mismatch: call similarity_search_with_score on a known input
#         try:
#             chroma.similarity_search_with_score("probe", k=1)
#             logging.info(f"Chroma at '{chroma_dir}' compatible with embedding dim {emb_dim}.")
#             return chroma, chroma_dir, embeddings
#         except Exception as e:
#             msg = str(e)
#             logging.warning(f"Chroma probe failed: {msg}")
#             if "dimension" in msg or "expecting embedding" in msg or "vector dimension" in msg:
#                 # create a new directory (safe, non-destructive)
#                 new_dir = f"{chroma_dir}_{embedding_model_name.replace('/', '_')}"
#                 logging.warning(f"Embedding-dimension mismatch detected; creating new chroma directory: {new_dir}")
#                 if os.path.exists(new_dir):
#                     logging.info(f"New chroma dir {new_dir} already exists; using it.")
#                 else:
#                     os.makedirs(new_dir, exist_ok=True)
#                 new_chroma = Chroma(collection_name=collection_name, persist_directory=new_dir, embedding_function=embeddings)
#                 return new_chroma, new_dir, embeddings
#             else:
#                 # Unexpected failure — re-raise
#                 logging.warning("Unexpected Chroma probe error; attempting to continue with new chroma dir.")
#                 new_dir = f"{chroma_dir}_{embedding_model_name.replace('/', '_')}"
#                 os.makedirs(new_dir, exist_ok=True)
#                 new_chroma = Chroma(collection_name=collection_name, persist_directory=new_dir, embedding_function=embeddings)
#                 return new_chroma, new_dir, embeddings
#     except Exception as e:
#         logging.warning(f"Failed to initialize Chroma at {chroma_dir}: {e}. Creating new chroma dir.")
#         new_dir = f"{chroma_dir}_{embedding_model_name.replace('/', '_')}"
#         os.makedirs(new_dir, exist_ok=True)
#         new_chroma = Chroma(collection_name=collection_name, persist_directory=new_dir, embedding_function=embeddings)
#         return new_chroma, new_dir, embeddings


# # Initialize chroma and embeddings (with safety for dim mismatch)
# chroma, CHROMA_DIR, embeddings = ensure_chroma_for_model(CHROMA_DIR, EMBEDDING_MODEL)
# # Determine EMBEDDING_DIM
# try:
#     _test_emb = embeddings.embed_query("test")
#     EMBEDDING_DIM = len(_test_emb)
# except Exception:
#     EMBEDDING_DIM = 1536

# # Load cross-encoder if available (lazy)
# _cross_encoder = None
# if CROSS_ENCODER_AVAILABLE:
#     try:
#         logging.info("Loading cross-encoder for reranking (if available)...")
#         _cross_encoder = CrossEncoder(RERANKER_MODEL)
#     except Exception as e:
#         logging.warning(f"Cross-encoder load failed: {e}")
#         _cross_encoder = None

# # -------------------------
# # UTILITIES: HTML cleaning, embeddings, similarity
# # -------------------------


# def clean_html(html: str) -> str:
#     soup = BeautifulSoup(html, "html.parser")
#     for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
#         tag.decompose()
#     main = soup.find("main") or soup.find("article") or soup.body or soup
#     if main is None:
#         return ""
#     texts: List[str] = []
#     for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "section", "article"]):
#         text = el.get_text(" ", strip=True)
#         if not text:
#             continue
#         lower = text.lower()
#         if len(text.split()) < 5:
#             continue
#         if any(bad in lower for bad in ["cookie", "subscribe", "terms", "privacy", "advertisement", "careers"]):
#             continue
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
#     if a.size == 0 or b.size == 0:
#         m = 0 if a.size == 0 else a.shape[0]
#         n = 0 if b.size == 0 else b.shape[0]
#         return np.zeros((m, n))
#     a_norms = np.linalg.norm(a, axis=1, keepdims=True)
#     b_norms = np.linalg.norm(b, axis=1, keepdims=True)
#     a_norms[a_norms == 0] = 1.0
#     b_norms[b_norms == 0] = 1.0
#     a_unit = a / a_norms
#     b_unit = b / b_norms
#     return np.dot(a_unit, b_unit.T)


# # -------------------------
# # GOOGLE SEARCH + FETCH (web-wide)
# # -------------------------


# def google_search(query: str, max_results: int = 10) -> List[str]:
#     if not GOOGLE_API_KEY or not CUSTOM_GOOGLE_CX:
#         raise RuntimeError("Google API key / CX not configured in environment variables")
#     url = (
#         f"https://www.googleapis.com/customsearch/v1"
#         f"?q={quote_plus(query)}"
#         f"&cx={CUSTOM_GOOGLE_CX}&key={GOOGLE_API_KEY}"
#         f"&num={min(max_results, 10)}"
#     )
#     r = requests.get(url, timeout=15)
#     r.raise_for_status()
#     data = r.json()
#     return [item.get("link") for item in data.get("items", []) if item.get("link")][:max_results]


# def domain_in_denylist(url: str) -> bool:
#     # denylist disabled
#     return False


# def dynamic_google_search(query: str, max_results: int = 10) -> List[str]:
#     if not GOOGLE_API_KEY or not CUSTOM_GOOGLE_CX:
#         logging.info("Google API not configured; skipping web fetch")
#         return []
#     try:
#         urls = google_search(query, max_results=max_results)
#         new_urls = [u for u in urls if u not in _indexed_urls]
#         return new_urls
#     except Exception as e:
#         logging.warning(f"Google search failed: {e}")
#         return []


# def fetch_page(url: str, verify: bool = True) -> Tuple[str, str]:
#     try:
#         r = requests.get(url, timeout=12, verify=verify)
#         r.raise_for_status()
#         return url, clean_html(r.text)
#     except Exception as e:
#         logging.warning(f"Failed to fetch {url}: {e}")
#         return url, ""


# # -------------------------
# # INDEXING PIPELINE
# # -------------------------


# def is_relevant_to_query(text: str, query: str, threshold: float = RELEVANCE_THRESHOLD) -> bool:
#     try:
#         q_emb = embed_query_text(query)
#         t_emb = embed_texts([text])
#         score = float(cosine_sim(q_emb, t_emb)[0, 0]) if t_emb.size else 0.0
#         return score >= threshold
#     except Exception:
#         return True


# def deduplicate(candidate_text: str, candidate_emb: np.ndarray, distance_threshold: float = 0.95) -> bool:
#     try:
#         neighbors = chroma.similarity_search_with_score(candidate_text, k=3)
#         if not neighbors:
#             return True
#         neighbor_texts = [doc.page_content for doc, _ in neighbors]
#         neighbor_embs = embed_texts(neighbor_texts)
#         if neighbor_embs.size == 0:
#             return True
#         sims = cosine_sim(candidate_emb.reshape(1, -1), neighbor_embs)[0]
#         max_sim = float(np.max(sims))
#         return max_sim < distance_threshold
#     except Exception:
#         return True


# def index_urls(urls: List[str], topic: Optional[str] = None, max_workers: int = 6) -> int:
#     n_indexed = 0
#     if not urls:
#         return n_indexed
#     urls_to_index = [u for u in urls if u not in _indexed_urls]
#     if not urls_to_index:
#         logging.info("No new allowed URLs to index (all were already indexed).")
#         return n_indexed
#     n_indexed = _index_urls_core(urls_to_index, topic=topic, max_workers=max_workers)
#     _indexed_urls.update(urls_to_index)
#     return n_indexed


# def _index_urls_core(urls: List[str], topic: Optional[str] = None, max_workers: int = 6) -> int:
#     logging.info(f"Indexing {len(urls)} pages (topic={topic})...")
#     fetched: List[Tuple[str, str]] = []
#     with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
#         futures = [ex.submit(fetch_page, u) for u in urls]
#         for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
#             url, text = fut.result()
#             if text:
#                 fetched.append((url, text))
#     if not fetched:
#         logging.warning("No pages fetched to index.")
#         return 0
#     documents: List[Document] = []
#     splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#     for url, text in fetched:
#         parsed = urlparse(url)
#         domain = parsed.netloc or ""
#         doc = Document(
#             page_content=text,
#             metadata={
#                 "source": url,
#                 "domain": domain,
#                 "indexed_at": datetime.now(timezone.utc).isoformat(),
#                 "topic": topic
#             }
#         )
#         chunks = splitter.split_documents([doc])
#         for chunk in chunks:
#             if topic and not is_relevant_to_query(chunk.page_content, topic):
#                 continue
#             emb = embed_texts([chunk.page_content])
#             if emb.size == 0:
#                 continue
#             emb_vec = emb[0]
#             if not deduplicate(chunk.page_content, emb_vec):
#                 continue
#             documents.append(chunk)
#     if not documents:
#         logging.info("No documents passed the relevance/dedup filters.")
#         return 0
#     chroma.add_documents(documents)
#     try:
#         chroma.persist()
#     except Exception as e:
#         logging.warning(f"Chroma persist failed: {e}")
#     logging.info(f"Indexed {len(documents)} new chunks.")
#     return len(documents)


# # -------------------------
# # RETRIEVAL + RERANKING
# # -------------------------


# def mmr_select(query: str, candidates: List[Document], k: int = MAX_CONTEXT_CHUNKS, lambda_mult: float = 0.5) -> List[Document]:
#     if not candidates:
#         return []
#     texts = [d.page_content for d in candidates]
#     text_embs = embed_texts(texts)
#     q_emb = embed_query_text(query)
#     sims = cosine_sim(q_emb, text_embs)[0]
#     selected: List[Document] = []
#     remaining = set(range(len(candidates)))
#     first_idx = int(np.argmax(sims))
#     selected.append(candidates[first_idx])
#     remaining.remove(first_idx)
#     while len(selected) < min(k, len(candidates)) and remaining:
#         mmr_scores = []
#         for i in list(remaining):
#             relevance = sims[i]
#             if selected:
#                 sel_texts = [s.page_content for s in selected]
#                 sel_embs = embed_texts(sel_texts)
#                 if sel_embs.size == 0:
#                     diversity = 0.0
#                 else:
#                     diversity = float(np.max(cosine_sim(text_embs[i].reshape(1, -1), sel_embs)))
#             else:
#                 diversity = 0.0
#             mmr_score = (1 - lambda_mult) * relevance - lambda_mult * diversity
#             mmr_scores.append((mmr_score, i))
#         mmr_scores.sort(reverse=True, key=lambda x: x[0])
#         sel_i = mmr_scores[0][1]
#         selected.append(candidates[sel_i])
#         remaining.remove(sel_i)
#     return selected


# def rerank_with_cross_encoder(query: str, docs: List[Document]) -> List[Document]:
#     if not _cross_encoder or not docs:
#         return docs
#     pairs = [(query, d.page_content) for d in docs]
#     try:
#         scores = _cross_encoder.predict(pairs)
#         ranked = [d for _, d in sorted(zip(scores, docs), reverse=True, key=lambda x: x[0])]
#         return ranked
#     except Exception as e:
#         logging.warning(f"Reranker failed: {e}")
#         return docs


# # -------------------------
# # Improved reranker: combine semantic + lexical
# # -------------------------


# def _lexical_score(query: str, texts: List[str]) -> np.ndarray:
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
#             if not toks:
#                 scores.append(0.0)
#             else:
#                 inter = q_tokens.intersection(toks)
#                 scores.append(len(inter) / max(1, len(q_tokens.union(toks))))
#         return np.array(scores, dtype=float)


# def combined_rerank(query: str, docs: List[Document], alpha: float = 0.7, use_cross_encoder: bool = True) -> List[Document]:
#     if not docs:
#         return []
#     texts = [d.page_content or "" for d in docs]
#     lex_scores = _lexical_score(query, texts)
#     sem_scores = None
#     if use_cross_encoder and _cross_encoder:
#         try:
#             pairs = [(query, t) for t in texts]
#             sem = _cross_encoder.predict(pairs)
#             sem_scores = np.array(sem, dtype=float)
#         except Exception as e:
#             logging.warning(f"Cross-encoder predict failed: {e}")
#             sem_scores = None
#     if sem_scores is None:
#         try:
#             q_emb = embed_query_text(query)
#             doc_embs = embed_texts(texts)
#             if doc_embs.size == 0:
#                 sem_scores = np.zeros(len(texts), dtype=float)
#             else:
#                 sem_scores = cosine_sim(q_emb, doc_embs)[0]
#         except Exception as e:
#             logging.warning(f"Semantic embedding scoring failed: {e}")
#             sem_scores = np.zeros(len(texts), dtype=float)
#     def _normalize(arr: np.ndarray) -> np.ndarray:
#         arr = np.array(arr, dtype=float)
#         if arr.size == 0:
#             return arr
#         mn, mx = float(np.min(arr)), float(np.max(arr))
#         if mx - mn < 1e-9:
#             return np.zeros_like(arr)
#         return (arr - mn) / (mx - mn + 1e-12)
#     sem_norm = _normalize(sem_scores)
#     lex_norm = _normalize(lex_scores)
#     final_scores = alpha * sem_norm + (1.0 - alpha) * lex_norm
#     idx_sorted = np.argsort(final_scores)[::-1]
#     ranked_docs = [docs[i] for i in idx_sorted]
#     try:
#         for rank, i in enumerate(idx_sorted[:5]):
#             logging.debug("Rerank top %d: final=%.4f sem=%.4f lex=%.4f src=%s", rank+1, final_scores[i], sem_norm[i], lex_norm[i], docs[i].metadata.get("source"))
#     except Exception:
#         pass
#     return ranked_docs


# # -------------------------
# # QA helpers: prompt, extractive fallback
# # -------------------------


# def build_prompt(query: str, context_chunks: List[Document], convo_history: Optional[List[str]] = None) -> str:
#     context = "\n\n".join([f"[Source: {c.metadata.get('source')}]\n{c.page_content}" for c in context_chunks])
#     history_text = ""
#     if convo_history:
#         history_text = "\n\n".join([f"User: {h}" for h in convo_history[-6:]]) + "\n\n"
#     prompt = (
#         "You are a strict knowledge assistant. Use ONLY the provided CONTEXT. Never guess or invent facts.\n"
#         "If the information is missing, say: 'The provided knowledge base does not contain this information.'\n"
#         "Cite your facts by placing the source URL in square brackets after the sentence.\n\n"
#         f"{history_text}\nContext:\n{context}\n\nQuestion: {query}\nAnswer:\n"
#     )
#     return prompt


# def _extractive_answer_from_context(query: str, context_chunks: List[Document], max_chars: int = 2000) -> str:
#     snippets = []
#     q_tokens = set(query.lower().split())
#     for c in context_chunks:
#         txt = c.page_content or ""
#         if any(tok in txt.lower() for tok in q_tokens):
#             excerpt = txt[:max_chars].strip()
#             snippets.append(f"[Source: {c.metadata.get('source')}]\n{excerpt}")
#         if len("\n\n".join(snippets)) > max_chars:
#             break
#     if not snippets:
#         top = context_chunks[0].page_content if context_chunks else ""
#         return top[:max_chars] if top else "The provided knowledge base does not contain this information."
#     return "\n\n".join(snippets)


# # -------------------------
# # Dynamic intent extraction: spaCy (lazy) + LLM + heuristics
# # -------------------------


# # spaCy lazy-load
# try:
#     import spacy
#     SPACY_AVAILABLE = True
#     _spacy_nlp = None
# except Exception:
#     SPACY_AVAILABLE = False
#     _spacy_nlp = None


# def _load_spacy_model(model_name: str = "en_core_web_sm"):
#     global _spacy_nlp
#     if _spacy_nlp is not None:
#         return _spacy_nlp
#     if not SPACY_AVAILABLE:
#         return None
#     try:
#         _spacy_nlp = spacy.load(model_name)
#         return _spacy_nlp
#     except Exception:
#         try:
#             from spacy.cli import download
#             download(model_name)
#             _spacy_nlp = spacy.load(model_name)
#             return _spacy_nlp
#         except Exception:
#             logging.warning("spaCy model load failed; spaCy will be unavailable.")
#             _spacy_nlp = None
#             return None


# def parse_query_with_spacy_safe(query: str):
#     """
#     Use spaCy to extract (entity, attribute, intent_type, confidence).
#     """
#     nlp = _load_spacy_model()
#     if not nlp:
#         return None, None, None, 0.0
#     try:
#         doc = nlp(query)
#         ents = [ent for ent in doc.ents if ent.label_ in ("PERSON", "ORG", "GPE", "PRODUCT", "NORP", "WORK_OF_ART")]
#         entity = ents[0].text if ents else None
#         attr = None
#         intent = None
#         if re.search(r"(how old|age of|what.*age|born|date of birth|dob|birthday)", query.lower()):
#             attr = "age"
#             intent = "attribute_lookup"
#         if not attr:
#             root = [t for t in doc if t.dep_ == "ROOT"]
#             if root:
#                 root = root[0]
#                 for child in root.children:
#                     if child.dep_ in ("dobj", "pobj", "attr", "acomp", "compound", "nsubjpass"):
#                         cand = " ".join([tok.text for tok in child.subtree]).strip()
#                         if len(cand) <= 40 and cand.lower() != (entity or "").lower():
#                             attr = cand
#                             intent = "attribute_lookup"
#                             break
#             if not attr:
#                 for nc in doc.noun_chunks:
#                     txt = nc.text.strip()
#                     if entity and txt.lower() in (entity.lower() or ""):
#                         continue
#                     if len(txt.split()) <= 4:
#                         attr = txt
#                         intent = "attribute_lookup"
#                         break
#         conf = 0.0
#         if entity and attr:
#             conf = 0.95
#         elif entity and not attr:
#             conf = 0.6
#         elif attr and not entity:
#             conf = 0.5
#         return entity, attr, intent, conf
#     except Exception as e:
#         logging.debug(f"spaCy parse failed: {e}")
#         return None, None, None, 0.0


# # LLM parser (Groq/OpenAI) fallback
# def parse_query_with_llm(query: str, convo_history: Optional[List[str]] = None, groq_client=None, llm_client=None, max_tokens=128) -> Optional[dict]:
#     system = (
#         "You are a query parser. Convert the user's question into a small JSON with fields:\n"
#         " - entity: the primary named entity mentioned (person, org, item) or null\n"
#         " - attribute: the attribute/property requested (e.g., 'age', 'CEO', 'birthdate') or null\n"
#         " - intent_type: one of 'attribute_lookup', 'comparison', 'open_question', 'action'\n"
#         "Return ONLY valid JSON, nothing else."
#     )
#     user_msg = f"User query: \"{query}\""
#     if convo_history:
#         user_msg = "\n".join([f"History: {h}" for h in convo_history[-3:]]) + "\n" + user_msg
#     try:
#         if groq_client:
#             completion = groq_client.chat.completions.create(
#                 model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
#                 messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
#                 temperature=0.0,
#                 max_tokens=max_tokens,
#             )
#             text = completion.choices[0].message.content.strip()
#         elif llm_client:
#             completion = llm_client.chat.completions.create(
#                 model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
#                 messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
#                 temperature=0.0,
#                 max_tokens=max_tokens,
#             )
#             text = completion.choices[0].message.content.strip()
#         else:
#             return None
#         m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
#         json_text = m.group(1) if m else text
#         parsed = __import__("json").loads(json_text)
#         return {"entity": parsed.get("entity") if parsed.get("entity") else None,
#                 "attribute": parsed.get("attribute") if parsed.get("attribute") else None,
#                 "intent_type": parsed.get("intent_type") if parsed.get("intent_type") else None,
#                 "raw": parsed}
#     except Exception as e:
#         logging.debug(f"LLM parser failed or returned non-JSON: {e}; output: {locals().get('text','')[:200]}")
#         return None


# # heuristic fallback parser
# def parse_query_heuristic(query: str, convo_history: Optional[List[str]] = None) -> Optional[dict]:
#     low = query.lower()
#     if re.search(r"(how old|what(\'s| is) .* age|age of|what age|what.*birthday|date of birth|dob|born)", low):
#         m = re.search(r"how old is ([A-Za-z \.]+)", query)
#         if m:
#             entity = m.group(1).strip()
#             return {"entity": entity, "attribute": "age", "intent_type": "attribute_lookup"}
#         m = re.search(r"age of ([A-Za-z \.]+)", low)
#         if m:
#             entity = m.group(1).strip()
#             return {"entity": entity, "attribute": "age", "intent_type": "attribute_lookup"}
#         tokens = query.split()
#         if len(tokens) >= 2:
#             entity = " ".join(tokens[-2:])
#             return {"entity": entity, "attribute": "age", "intent_type": "attribute_lookup"}
#     m = re.search(r"who (is|are) (the )?(?P<role>[a-z ]+?) of (?P<entity>.+)", low)
#     if m:
#         role = m.group("role").strip()
#         ent = m.group("entity").strip()
#         return {"entity": ent, "attribute": role, "intent_type": "attribute_lookup"}
#     return None


# def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None, groq_client=None, llm_client=None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
#     """
#     Prefer spaCy (fast local) -> LLM parser (Groq/llm_client) -> heuristic.
#     Returns (entity, attribute, intent_type)
#     """
#     # 1) spaCy
#     try:
#         ent, attr, intent, conf = parse_query_with_spacy_safe(query)
#         if conf and conf >= 0.6:
#             logging.debug(f"spaCy parsed intent (conf={conf:.2f}): entity={ent}, attribute={attr}, intent={intent}")
#             return ent, attr, intent
#         else:
#             logging.debug(f"spaCy parse low-conf ({conf}) or not available; falling back.")
#     except Exception:
#         logging.debug("spaCy parse raised exception; falling back.")

#     # 2) LLM parse
#     if groq_client or llm_client:
#         parsed = parse_query_with_llm(query, convo_history=convo_history, groq_client=groq_client, llm_client=llm_client)
#         if parsed:
#             logging.debug(f"LLM parsed intent: {parsed}")
#             return parsed.get("entity"), parsed.get("attribute"), parsed.get("intent_type")

#     # 3) heuristic
#     parsed = parse_query_heuristic(query, convo_history=convo_history)
#     if parsed:
#         logging.debug(f"Heuristic parsed intent: {parsed}")
#         return parsed.get("entity"), parsed.get("attribute"), parsed.get("intent_type")

#     return None, None, None


# # -------------------------
# # Attribute verification heuristics
# # -------------------------
# NUMBER_REGEX = re.compile(r"\b(?:\d{1,3}(?:,\d{3})*|\d{4})\b")


# def context_contains_attribute(attr: str, query: str, context_chunks: List[Document]) -> bool:
#     """
#     Heuristic check for presence of attribute in context chunks.
#     Works best for numeric/date attributes like age/birthdate but also checks for keywords for other attributes.
#     """
#     if not context_chunks:
#         return False
#     q_low = query.lower()
#     attr_low = (attr or "").lower()
#     # simple keyword sets for attribute types - kept minimal; spaCy/LLM identify attribute phrase itself
#     attr_tokens = set(attr_low.split()) if attr_low else set()
#     for c in context_chunks:
#         txt = (c.page_content or "").lower()
#         if not txt:
#             continue
#         # direct attribute token presence
#         if attr_low and attr_low in txt:
#             # if numeric attribute, look for number nearby
#             if any(tok in attr_low for tok in ("age", "born", "birth", "birthday", "dob", "year")):
#                 for m in re.finditer(re.escape(attr_low), txt):
#                     start = max(0, m.start()-80)
#                     end = min(len(txt), m.end()+80)
#                     window = txt[start:end]
#                     if NUMBER_REGEX.search(window) or re.search(r"born\s+\d{4}", window):
#                         return True
#                 # fallback: find any year or number anywhere plus attr token anywhere
#                 if NUMBER_REGEX.search(txt):
#                     return True
#             else:
#                 # non-numeric attribute presence is likely enough
#                 return True
#         else:
#             # if attribute not explicitly present, look for numbers (age) near entity mention
#             if "age" in attr_low or attr_low in ("age", "birth", "born", "birthday", "dob"):
#                 if NUMBER_REGEX.search(txt) and (attr_low or ""):
#                     # further check if entity name present nearby (best-effort)
#                     # find entity from query
#                     # naive entity token heuristic: last capitalized tokens
#                     # If query contains name tokens, require their presence
#                     # fallback: accept numeric presence
#                     return True
#     return False


# # -------------------------
# # High-level web search + indexing helper
# # -------------------------


# def web_search_and_index(query: str, max_results: int = 8, topic: Optional[str] = None) -> List[str]:
#     q = query.strip()
#     logging.info(f"Web search (target): '{q}'")
#     new_urls = dynamic_google_search(q, max_results=max_results)
#     if not new_urls:
#         logging.info("No new URLs discovered by web search.")
#         return []
#     unique_urls = []
#     seen = set()
#     for u in new_urls:
#         if u in seen:
#             continue
#         seen.add(u)
#         unique_urls.append(u)
#     try:
#         indexed_count = index_urls(unique_urls, topic=topic)
#         logging.info(f"Indexed {indexed_count} URLs from web search.")
#         return unique_urls
#     except Exception as e:
#         logging.warning(f"Indexing during web_search failed: {e}")
#         return []


# def get_groq_client():
#     try:
#         from groq import Groq
#     except Exception as e:
#         logging.warning("groq package not available: %s", e)
#         return None
#     if not GROQ_API_KEY:
#         logging.warning("GROQ_API_KEY not set; Groq client unavailable.")
#         return None
#     try:
#         client = Groq(api_key=GROQ_API_KEY)
#         logging.info("Groq client initialized.")
#         return client
#     except Exception as e:
#         logging.warning("Failed to initialize Groq client: %s", e)
#         return None


# # -------------------------
# # Final dynamic answer function (integrated with lexical/topic checks + open-question forcing + post-rerank verification)
# # -------------------------


# # ---------- Improved synthesis & nicer fallback ----------
# def synthesize_answer_with_llm(query: str, context: List[Document], llm_client=None, groq_client=None) -> str:
#     """
#     Produce a human-like, structured answer using an LLM.
#     Requirements:
#       - context: list of Document objects (with metadata.source)
#       - llm_client: OpenAI-like client with chat.completions.create interface OR groq client
#     Output: a string answer that:
#       - summarizes key facts
#       - lists short pros/cons / recommended option(s)
#       - includes inline citations in square brackets after the sentence: [https://...]
#       - is concise and written in a human tone
#     """
#     if not context:
#         return ""

#     # Prepare compact context (limit per chunk to avoid huge prompts)
#     max_chunk_chars = 1200
#     ctx_lines = []
#     for c in context:
#         src = c.metadata.get("source") if c.metadata else "unknown"
#         txt = (c.page_content or "")[:max_chunk_chars].strip().replace("\n", " ")
#         ctx_lines.append(f"[Source: {src}]\n{txt}")

#     context_block = "\n\n".join(ctx_lines)[:MAX_TOKENS_CONTEXT * 4]

#     # Strong instructive system prompt
#     system = (
#         "You are a succinct, factual assistant that only uses the provided context to answer. "
#         "Write in a helpful, human tone (not robotic). Always follow these rules:\n"
#         "1) Use ONLY the information in the Context below. Never hallucinate.\n"
#         "2) Start with a one-line direct answer (recommendation or conclusion).\n"
#         "3) Then provide 2–4 short bullet points summarizing why, including concrete facts from the context.\n"
#         "4) Provide a concise 'Why this choice' paragraph (1–2 sentences).\n"
#         "5) End with 'Sources:' and list the URLs used (each on its own line).\n"
#         "6) Cite the source inline (place the source URL in square brackets) directly after any sentence that uses facts from that source.\n"
#         "Keep answer length under 450 words unless the question requests a long explanation."
#     )
#     user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"

#     try:
#         if groq_client:
#             completion = groq_client.chat.completions.create(
#                 model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
#                 messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
#                 temperature=0.05,
#                 max_tokens=600,
#             )
#             text = completion.choices[0].message.content.strip()
#             return text
#         elif llm_client:
#             completion = llm_client.chat.completions.create(
#                 model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
#                 messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
#                 temperature=0.05,
#                 max_tokens=600,
#             )
#             text = completion.choices[0].message.content.strip()
#             return text
#     except Exception as e:
#         logging.warning(f"Synthesis LLM failed: {e}")
#         return ""


# def nicely_aggregate_extractive(query: str, context: List[Document], max_chars: int = 1600) -> str:
#     """
#     Better extractive fallback: cluster snippets, rewrite small sentences (light heuristics),
#     and produce a short human-readable answer with source list.
#     This is not as good as LLM, but more readable than a raw stack of chunks.
#     """
#     if not context:
#         return "The provided knowledge base does not contain this information."

#     # pick top 6 chunks and try to extract 1-2 sentences each
#     pieces = []
#     for c in context[:6]:
#         txt = (c.page_content or "").strip()
#         src = c.metadata.get("source") if c.metadata else "unknown"
#         # try to extract first 2 meaningful sentences
#         sents = re.split(r'(?<=[.!?])\s+', txt)
#         excerpt = " ".join(s for s in sents if len(s.split()) > 6)[:400]
#         if not excerpt:
#             excerpt = txt[:300]
#         excerpt = excerpt.replace("\n", " ").strip()
#         pieces.append((excerpt, src))

#     # de-duplicate similar excerpts (naive)
#     seen = set()
#     out_lines = []
#     for excerpt, src in pieces:
#         key = excerpt[:80]
#         if key in seen:
#             continue
#         seen.add(key)
#         if len(excerpt) > 200:
#             excerpt = excerpt[:197].rsplit(" ", 1)[0] + "..."
#         out_lines.append(f"{excerpt} [{src}]")

#     # craft a short summary (simple heuristic)
#     summary_lines = []
#     text_all = " ".join([p for p, s in pieces]).lower()
#     model_cands = ["all-mpnet-base-v2", "all-minilm-l6-v2", "e5", "bge", "mpnet", "minilm", "intfloat/e5"]
#     picked = None
#     for m in model_cands:
#         if m in text_all:
#             picked = m
#             break
#     if picked:
#         summary_lines.append(f"Recommendation (from available context): Prefer **{picked}** based on the cited sources.")
#     else:
#         summary_lines.append("Recommendation (from available context): Several open-source embedding models are recommended — see sources below.")

#     summary_lines.append("")
#     summary_lines.append("Key points:")
#     for ln in out_lines[:4]:
#         summary_lines.append(f"- {ln}")

#     summary_lines.append("")
#     summary_lines.append("Sources:")
#     used = []
#     for _, src in pieces:
#         if src and src not in used:
#             used.append(src)
#     for u in used:
#         summary_lines.append(f"- {u}")

#     return "\n".join(summary_lines)[:max_chars]


# # ---------- End improved synthesis & fallback ----------


# def answer_question_dynamic(query: str, llm_client=None, convo_history: Optional[List[str]] = None) -> Tuple[str, List[str]]:
#     logging.info(f"[DYNAMIC QUERY] {query}")

#     new_topic = True
#     try:
#         new_topic = topic_changed(query)
#     except Exception:
#         new_topic = True

#     if new_topic:
#         logging.debug("Detected topic change or no previous query embedding; treating as fresh.")
#     else:
#         logging.debug("No significant topic change detected.")

#     # 1) local retrieval
#     try:
#         candidates = chroma.similarity_search(query, k=30)
#     except Exception as e:
#         logging.warning(f"Local retrieval failed: {e}")
#         candidates = []

#     # 2) compute top similarity
#     top_sim = is_local_match_strong(query, candidates, n_top=5)
#     logging.info(f"Local top similarity = {top_sim:.3f}")

#     # ---------------------------
#     # NEW: intent-aware + lexical/topic-change checks
#     # ---------------------------
#     groq_client = get_groq_client()
#     entity, attribute, intent_type = detect_intent_dynamic(query, convo_history=convo_history, groq_client=groq_client, llm_client=llm_client)
#     logging.debug(f"Early intent detection: entity={entity}, attribute={attribute}, intent_type={intent_type}")

#     # Force web search for open/comparative questions (patch)
#     force_web_for_open = False
#     try:
#         if intent_type and intent_type == "open_question":
#             logging.info("Detected open_question intent -> forcing web-wide search for fresh results.")
#             force_web_for_open = True
#         elif COMPARATIVE_RE.search(query):
#             logging.info("Detected comparative keywords in query -> forcing web-wide search for fresh results.")
#             force_web_for_open = True
#     except Exception:
#         force_web_for_open = False

#     # 1) topic-change check (query vs last query)
#     try:
#         topic_sim = 0.0
#         if _LAST_QUERY_EMB is not None:
#             q_emb_now = embed_query_text(query)
#             topic_sim = float(cosine_sim(q_emb_now, _LAST_QUERY_EMB)[0, 0])
#         logging.debug(f"Query-to-last-query similarity = {topic_sim:.3f}")
#         if topic_sim < TOP_SIM_TOPIC_THRESHOLD or force_web_for_open:
#             logging.info("Query is a new topic (low similarity to last query) or marked open/comparative -> Forcing web search behavior.")
#             top_sim_effective = 0.0
#         else:
#             top_sim_effective = top_sim
#     except Exception:
#         top_sim_effective = top_sim

#     # 2) lexical overlap / entity presence check among top retrieved docs
#     try:
#         test_docs = (candidates[:TOP_LEXICAL_DOCS] if candidates else [])
#         test_texts = [d.page_content or "" for d in test_docs]
#         lex_scores = _lexical_score(query, test_texts) if len(test_texts) else np.array([])
#         lex_max = float(np.max(lex_scores)) if lex_scores.size else 0.0
#         logging.debug(f"Top lexical overlap (max over top {TOP_LEXICAL_DOCS}) = {lex_max:.3f}")
#         # If semantic sim is high but lexical overlap is tiny, treat as weak match
#         if top_sim_effective >= BEST_SCORE_WEAK and lex_max < LEXICAL_THRESHOLD:
#             logging.info("High semantic similarity but low lexical overlap — treating local match as weak to avoid stale-topic retrieval.")
#             top_sim_effective = 0.0
#         # If entity present but it is not mentioned lexically in top docs -> weak
#         if entity:
#             ent_low = entity.lower()
#             found_ent = any(ent_low in (d.page_content or "").lower() for d in test_docs)
#             logging.debug(f"Entity '{entity}' lexical presence in top docs: {found_ent}")
#             if not found_ent:
#                 logging.info("Entity not found lexically in top docs — treating local match as weak.")
#                 top_sim_effective = 0.0
#     except Exception as e:
#         logging.debug(f"Lexical verification failed: {e}")
#         # fall back to semantic-only behavior
#         top_sim_effective = top_sim_effective if 'top_sim_effective' in locals() else top_sim

#     # 3) Final decision: perform web search if effective sim is weak or no candidates
#     if (top_sim_effective < BEST_SCORE_WEAK) or (not candidates):
#         logging.info(f"Local KB appears weak (effective_top_sim={top_sim_effective:.3f}) — performing web-wide search & indexing.")
#         web_search_and_index(query, max_results=8, topic=query)
#         try:
#             candidates = chroma.similarity_search(query, k=50)
#         except Exception as e:
#             logging.warning(f"Re-retrieval after indexing failed: {e}")
#             candidates = []

#     # --------------------------- end new block
#     if not candidates:
#         logging.info("No candidates available after retrieval and optional indexing.")
#         return ("The provided knowledge base does not contain this information.", [])

#     candidates = list(candidates)

#     # 4) MMR select
#     selected = mmr_select(query, candidates, k=MAX_CONTEXT_CHUNKS, lambda_mult=0.4)

#     # 5) combined rerank
#     ranked = combined_rerank(query, selected, alpha=0.75, use_cross_encoder=True)

#     # 6) Build context respecting char budget
#     context: List[Document] = []
#     char_budget = MAX_TOKENS_CONTEXT * 4
#     acc = 0
#     for d in ranked:
#         l = len(d.page_content or "")
#         if acc + l > char_budget:
#             break
#         context.append(d)
#         acc += l

#     # If we have no built context, force a web search immediately
#     if not context:
#         logging.info("No context selected from rerank — forcing web search & indexing.")
#         web_search_and_index(query, max_results=12, topic=query)
#         try:
#             candidates = chroma.similarity_search(query, k=80)
#             selected = mmr_select(query, candidates, k=MAX_CONTEXT_CHUNKS, lambda_mult=0.4)
#             ranked = combined_rerank(query, selected, alpha=0.75, use_cross_encoder=True)
#             # rebuild context
#             context = []
#             acc = 0
#             for d in ranked:
#                 l = len(d.page_content or "")
#                 if acc + l > char_budget:
#                     break
#                 context.append(d)
#                 acc += l
#         except Exception as e:
#             logging.warning(f"Re-retrieval after forced indexing failed: {e}")
#             context = []

#     # Log chosen sources
#     sources = [c.metadata.get("source") for c in context]
#     logging.info(f"Selected context sources ({len(sources)}):")
#     for s in sources:
#         logging.info(f"  - {s}")

#     # ---------- EXTRA SAFETY: verify context actually answers the query ----------
#     # Compute lexical overlap of the built context (top chunks) with the query.
#     try:
#         built_texts = [c.page_content or "" for c in context[:TOP_LEXICAL_DOCS]]
#         lex_scores_built = _lexical_score(query, built_texts) if built_texts else np.array([])
#         lex_max_built = float(np.max(lex_scores_built)) if lex_scores_built.size else 0.0
#         logging.debug(f"Built-context top lexical overlap = {lex_max_built:.3f}")
#     except Exception as e:
#         logging.debug(f"Built-context lexical scoring failed: {e}")
#         lex_max_built = 0.0

#     # If this is an attribute query, check attribute presence explicitly
#     groq_client = get_groq_client()
#     entity, attribute, intent_type = detect_intent_dynamic(query, convo_history=convo_history, groq_client=groq_client, llm_client=llm_client)
#     logging.debug(f"Post-context intent detection: entity={entity}, attribute={attribute}, intent_type={intent_type}")

#     need_targeted_search = False

#     # If it's an open/comparative question, force web search (we prefer fresh web for recommendations)
#     if intent_type == "open_question" or COMPARATIVE_RE.search(query):
#         logging.info("Detected open/comparative question after rerank — will force web search for fresh results.")
#         need_targeted_search = True

#     # If lexical overlap is too low, force web search
#     if lex_max_built < LEXICAL_THRESHOLD:
#         logging.info("Built context lexical overlap is low — forcing web search to avoid stale-topic answers.")
#         need_targeted_search = True

#     # If attribute query and attribute not present, force targeted web search
#     if attribute:
#         has_attr = context_contains_attribute(attribute, query, context)
#         logging.debug(f"Attribute presence check: {attribute} found={has_attr}")
#         if not has_attr:
#             logging.info(f"Attribute '{attribute}' not found in context — will perform targeted web search.")
#             need_targeted_search = True

#     # If entity detected but not lexically present in built context, force search
#     if entity:
#         ent_low = entity.lower()
#         found_ent = any(ent_low in (c.page_content or "").lower() for c in context)
#         if not found_ent:
#             logging.info(f"Entity '{entity}' not found in built context — forcing web search.")
#             need_targeted_search = True

#     # If we decided to search, do a web search and re-run retrieval & rerank once
#     if need_targeted_search:
#         targeted_query = (f"{entity} {attribute}" if entity and attribute else query).strip()
#         logging.info(f"Performing targeted web-indexing for: '{targeted_query}'")
#         web_search_and_index(targeted_query, max_results=12, topic=query)
#         try:
#             candidates = chroma.similarity_search(query, k=100)
#             selected = mmr_select(query, list(candidates), k=MAX_CONTEXT_CHUNKS, lambda_mult=0.4)
#             ranked = combined_rerank(query, selected, alpha=0.75, use_cross_encoder=True)
#             # rebuild context
#             context = []
#             acc = 0
#             for d in ranked:
#                 l = len(d.page_content or "")
#                 if acc + l > char_budget:
#                     break
#                 context.append(d)
#                 acc += l
#             sources = [c.metadata.get("source") for c in context]
#             logging.info(f"After targeted indexing, selected sources ({len(sources)}):")
#             for s in sources:
#                 logging.info(f"  - {s}")
#         except Exception as e:
#             logging.warning(f"Re-retrieval after targeted indexing failed: {e}")

#     # Final safety: if still no context, return fallback now (avoid silent success)
#     if not context:
#         logging.info("After forced/fallback attempts, no context found. Returning fallback message.")
#         return ("The provided knowledge base does not contain this information.", [])

#     # ---------- LLM generation (Groq preferred) ----------
#     # Replaced the previous minimal LLM block with a stronger synthesis attempt + nicer fallback
#     groq_client = get_groq_client()
#     synth = ""
#     try:
#         synth = synthesize_answer_with_llm(query, context, llm_client=llm_client, groq_client=groq_client)
#     except Exception as e:
#         logging.warning(f"Synthesis attempt raised: {e}")

#     if synth:
#         _update_last_query_state(query)
#         return synth, sources

#     # LLM either not available or failed — use nicer extractive aggregation fallback
#     try:
#         answer = nicely_aggregate_extractive(query, context, max_chars=2000)
#     except Exception as e:
#         logging.warning(f"Extractive aggregation failed: {e}")
#         answer = _extractive_answer_from_context(query, context, max_chars=2000)

#     _update_last_query_state(query)
#     return answer, sources


# # -------------------------
# # Topic change helpers (used earlier)
# # -------------------------
# def is_local_match_strong(query: str, candidates: List[Document], n_top: int = 5) -> float:
#     try:
#         if not candidates:
#             return 0.0
#         q_emb = embed_query_text(query)
#         top_docs = candidates[:n_top]
#         texts = [d.page_content for d in top_docs if getattr(d, "page_content", None)]
#         if not texts:
#             return 0.0
#         emb = embed_texts(texts)
#         sims = cosine_sim(q_emb, emb)[0]
#         if sims.size == 0:
#             return 0.0
#         return float(np.max(sims))
#     except Exception:
#         return 0.0


# def topic_changed(query: str, threshold: float = 0.15) -> bool:
#     global _LAST_QUERY_EMB, _LAST_QUERY_TEXT
#     try:
#         if _LAST_QUERY_EMB is None:
#             return True
#         q_emb = embed_query_text(query)
#         sim = float(cosine_sim(q_emb, _LAST_QUERY_EMB)[0, 0])
#         logging.debug(f"Topic similarity to last query: {sim:.3f}")
#         return sim < threshold
#     except Exception:
#         return True


# def _update_last_query_state(query: str):
#     global _LAST_QUERY_EMB, _LAST_QUERY_TEXT
#     try:
#         _LAST_QUERY_EMB = embed_query_text(query)
#         _LAST_QUERY_TEXT = query
#     except Exception:
#         _LAST_QUERY_EMB = None
#         _LAST_QUERY_TEXT = None



# robust_rag_indexer_optimized_cpu.py
"""
Full dynamic RAG pipeline, optimized for CPU performance by eliminating
redundant embedding calculations and inefficient loops.

OPTIMIZATIONS included:
- Centralized query embedding: The user's query is embedded only ONCE per request.
- Optimized MMR: Replaced O(N^2) embedding loop with an O(N) single-pass algorithm.
- Optimized Deduplication: Uses fast k=1 L2-distance check instead of re-embedding.
- Configurable Reranker: Added USE_CROSS_ENCODER env var to disable the slowest part (cross-encoder) on CPU.
- Future-Proof Device Detection: Automatically uses 'cuda' or 'mps' if available, defaulting to 'cpu'.
"""
import os
import logging
import requests
import concurrent.futures
import shutil
import re
from datetime import datetime, timezone
from urllib.parse import quote_plus, urlparse
from typing import List, Tuple, Optional

import numpy as np
from bs4 import BeautifulSoup
from tqdm import tqdm

# Vectorstore / embeddings wrappers (adapt imports if needed)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from dotenv import load_dotenv

# Optional cross-encoder reranker. Import only if available.
try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except Exception:
    CROSS_ENCODER_AVAILABLE = False

# Device detection (for future-proofing, defaults to 'cpu' if no GPU)
try:
    import torch
    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
except ImportError:
    DEVICE = "cpu"

# -------------------------
# CONFIG / GLOBALS
# -------------------------
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")

load_dotenv()

# Core settings
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CUSTOM_GOOGLE_CX = os.getenv("CUSTOM_GOOGLE_CX")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- CPU OPTIMIZATION NOTES ---
# 'bge-large' is slow on CPU. For faster performance, consider:
# "BAAI/bge-small-en-v1.5" (384 dim) or "sentence-transformers/all-MiniLM-L6-v2" (384 dim)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL_NAME = os.getenv("LLM_MODEL", "llama3-8b-8192") # Groq model

# Set to "false" in your .env for a major speed-up on CPU
USE_CROSS_ENCODER = os.getenv("USE_CROSS_ENCODER", "true").lower() == "true"

# Tunable thresholds
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.40))
BEST_SCORE_WEAK = float(os.getenv("BEST_SCORE_WEAK", 0.30))
MAX_CONTEXT_CHUNKS = int(os.getenv("MAX_CONTEXT_CHUNKS", 5))
MAX_TOKENS_CONTEXT = int(os.getenv("MAX_TOKENS_CONTEXT", 1500))
DEDUPLICATION_THRESHOLD = float(os.getenv("DEDUPLICATION_THRESHOLD", 0.15)) # L2 distance (lower=more similar)

# New tunables for lexical/topic checks
LEXICAL_THRESHOLD = float(os.getenv("LEXICAL_THRESHOLD", 0.20))
TOP_LEXICAL_DOCS = int(os.getenv("TOP_LEXICAL_DOCS", 8))
TOP_SIM_TOPIC_THRESHOLD = float(os.getenv("TOP_SIM_TOPIC_THRESHOLD", 0.15))

# Comparative / open-question detection regex (used to force web search)
COMPARATIVE_RE = re.compile(r"\b(best|top|compare|which (is|are)|recommend|vs\b|versus|better)\b", flags=re.IGNORECASE)

# No denylist — allow results from any domain
DENY_DOMAINS = set()

# Conversation state
_LAST_QUERY_EMB: Optional[np.ndarray] = None
_LAST_QUERY_TEXT: Optional[str] = None

# Session indexed URLs
_indexed_urls = set()

logging.info(f"Using device: {DEVICE}")
if DEVICE == "cpu":
    logging.warning("Running on CPU. Embeddings and reranking may be slow.")
    if USE_CROSS_ENCODER:
        logging.warning("USE_CROSS_ENCODER is 'true'. Set to 'false' in .env for a significant speed-up on CPU.")
    logging.warning(f"Consider a smaller model like 'BAAI/bge-small-en-v1.5' instead of '{EMBEDDING_MODEL}' for faster CPU performance.")

# -------------------------
# Helper: determine embedding dimension and ensure Chroma compatibility
# -------------------------


def get_embedding_dim(model_name: str) -> int:
    emb = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': DEVICE}
    )
    vec = emb.embed_query("test")
    return len(vec)


def ensure_chroma_for_model(chroma_dir: str, embedding_model_name: str, collection_name: str = "mega_corpus"):
    """
    Ensure a Chroma collection compatible with the given embedding dims is available.
    If an existing DB is incompatible, create a new directory with the embedding model name appended.
    Returns a tuple (chroma_instance, effective_chroma_dir, embeddings_instance)
    """
    logging.info("Checking embedding model and Chroma compatibility...")
    
    # Define model and encode kwargs
    model_kwargs = {'device': DEVICE}
    # BGE models recommend normalization for cosine similarity
    encode_kwargs = {'normalize_embeddings': True}
    
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    try:
        test_emb = embeddings.embed_query("probe")
        emb_dim = len(test_emb)
    except Exception as e:
        logging.warning(f"Embedding probe failed for {embedding_model_name}: {e}. Falling back to default dim 1536.")
        emb_dim = 1536

    # Try to instantiate Chroma with requested dir
    try:
        chroma = Chroma(collection_name=collection_name, persist_directory=chroma_dir, embedding_function=embeddings)
        # quick probe to detect dimension mismatch: call similarity_search_with_score on a known input
        try:
            chroma.similarity_search_with_score("probe", k=1)
            logging.info(f"Chroma at '{chroma_dir}' compatible with embedding dim {emb_dim}.")
            return chroma, chroma_dir, embeddings
        except Exception as e:
            msg = str(e)
            logging.warning(f"Chroma probe failed: {msg}")
            if "dimension" in msg or "expecting embedding" in msg or "vector dimension" in msg:
                # create a new directory (safe, non-destructive)
                new_dir = f"{chroma_dir}_{embedding_model_name.replace('/', '_')}"
                logging.warning(f"Embedding-dimension mismatch detected; creating new chroma directory: {new_dir}")
                if os.path.exists(new_dir):
                    logging.info(f"New chroma dir {new_dir} already exists; using it.")
                else:
                    os.makedirs(new_dir, exist_ok=True)
                new_chroma = Chroma(collection_name=collection_name, persist_directory=new_dir, embedding_function=embeddings)
                return new_chroma, new_dir, embeddings
            else:
                # Unexpected failure — re-raise
                logging.warning("Unexpected Chroma probe error; attempting to continue with new chroma dir.")
                new_dir = f"{chroma_dir}_{embedding_model_name.replace('/', '_')}"
                os.makedirs(new_dir, exist_ok=True)
                new_chroma = Chroma(collection_name=collection_name, persist_directory=new_dir, embedding_function=embeddings)
                return new_chroma, new_dir, embeddings
    except Exception as e:
        logging.warning(f"Failed to initialize Chroma at {chroma_dir}: {e}. Creating new chroma dir.")
        new_dir = f"{chroma_dir}_{embedding_model_name.replace('/', '_')}"
        os.makedirs(new_dir, exist_ok=True)
        new_chroma = Chroma(collection_name=collection_name, persist_directory=new_dir, embedding_function=embeddings)
        return new_chroma, new_dir, embeddings


# Initialize chroma and embeddings (with safety for dim mismatch)
chroma, CHROMA_DIR, embeddings = ensure_chroma_for_model(CHROMA_DIR, EMBEDDING_MODEL)
# Determine EMBEDDING_DIM
try:
    _test_emb = embeddings.embed_query("test")
    EMBEDDING_DIM = len(_test_emb)
except Exception:
    EMBEDDING_DIM = 1536 # Fallback

# Load cross-encoder if available (lazy)
_cross_encoder = None
if CROSS_ENCODER_AVAILABLE and USE_CROSS_ENCODER:
    try:
        logging.info("Loading cross-encoder for reranking (if available)...")
        _cross_encoder = CrossEncoder(RERANKER_MODEL, device=DEVICE)
    except Exception as e:
        logging.warning(f"Cross-encoder load failed: {e}")
        _cross_encoder = None
elif not USE_CROSS_ENCODER:
    logging.info("USE_CROSS_ENCODER=false. Skipping cross-encoder load for speed.")


# -------------------------
# UTILITIES: HTML cleaning, embeddings, similarity
# -------------------------


def clean_html(html: str) -> str:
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
    return np.array(emb)


def embed_query_text(query: str) -> np.ndarray:
    emb = embeddings.embed_query(query)
    return np.array(emb).reshape(1, -1)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        m = 0 if a.size == 0 else a.shape[0]
        n = 0 if b.size == 0 else b.shape[0]
        if n == 0: n = b.shape[1]
        return np.zeros((m, n))
    
    # Embeddings should already be normalized if encode_kwargs={'normalize_embeddings': True}
    # This check makes it safe even if they aren't
    a_norms = np.linalg.norm(a, axis=1, keepdims=True)
    b_norms = np.linalg.norm(b, axis=1, keepdims=True)
    
    a_norms[a_norms == 0] = 1.0
    b_norms[b_norms == 0] = 1.0
    
    a_unit = a / a_norms
    b_unit = b / b_norms
    
    return np.dot(a_unit, b_unit.T)


# -------------------------
# GOOGLE SEARCH + FETCH (web-wide)
# -------------------------


def google_search(query: str, max_results: int = 10) -> List[str]:
    if not GOOGLE_API_KEY or not CUSTOM_GOOGLE_CX:
        raise RuntimeError("Google API key / CX not configured in environment variables")
    url = (
        f"https://www.googleapis.com/customsearch/v1"
        f"?q={quote_plus(query)}"
        f"&cx={CUSTOM_GOOGLE_CX}&key={GOOGLE_API_KEY}"
        f"&num={min(max_results, 10)}"
    )
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    data = r.json()
    return [item.get("link") for item in data.get("items", []) if item.get("link")][:max_results]


def domain_in_denylist(url: str) -> bool:
    # denylist disabled
    return False


def dynamic_google_search(query: str, max_results: int = 10) -> List[str]:
    if not GOOGLE_API_KEY or not CUSTOM_GOOGLE_CX:
        logging.info("Google API not configured; skipping web fetch")
        return []
    try:
        urls = google_search(query, max_results=max_results)
        new_urls = [u for u in urls if u not in _indexed_urls]
        return new_urls
    except Exception as e:
        logging.warning(f"Google search failed: {e}")
        return []


def fetch_page(url: str, verify: bool = True) -> Tuple[str, str]:
    try:
        r = requests.get(url, timeout=12, verify=verify)
        r.raise_for_status()
        return url, clean_html(r.text)
    except Exception as e:
        logging.warning(f"Failed to fetch {url}: {e}")
        return url, ""


# -------------------------
# INDEXING PIPELINE
# -------------------------


def is_relevant_to_query(text: str, query: str, threshold: float = RELEVANCE_THRESHOLD) -> bool:
    try:
        q_emb = embed_query_text(query) # This is slow but only runs during indexing
        t_emb = embed_texts([text])
        score = float(cosine_sim(q_emb, t_emb)[0, 0]) if t_emb.size else 0.0
        return score >= threshold
    except Exception:
        return True

# --- OPTIMIZED DEDUPLICATION ---
def deduplicate(candidate_text: str, distance_threshold: float = DEDUPLICATION_THRESHOLD) -> bool:
    """
    Check for duplicates using Chroma's L2 distance score.
    A low distance (e.g., < 0.15) means high similarity (near-duplicate).
    This avoids re-embedding and is much faster.
    """
    try:
        # Search for k=1 (only the closest match)
        neighbors = chroma.similarity_search_with_score(candidate_text, k=1)
        if not neighbors:
            return True # Not a duplicate if no neighbors
            
        doc, score = neighbors[0]
        
        # score is L2 distance. Lower is more similar.
        if score < distance_threshold:
            # logging.debug(f"Duplicate found (L2 score {score:.4f} < {distance_threshold})")
            return False # It's a duplicate
            
        return True # Not a duplicate
    except Exception as e:
        logging.warning(f"Deduplication check failed: {e}")
        return True # Fail open (allow indexing)


def index_urls(urls: List[str], topic: Optional[str] = None, max_workers: int = 6) -> int:
    n_indexed = 0
    if not urls:
        return n_indexed
    urls_to_index = [u for u in urls if u not in _indexed_urls]
    if not urls_to_index:
        logging.info("No new allowed URLs to index (all were already indexed).")
        return n_indexed
    n_indexed = _index_urls_core(urls_to_index, topic=topic, max_workers=max_workers)
    _indexed_urls.update(urls_to_index)
    return n_indexed


def _index_urls_core(urls: List[str], topic: Optional[str] = None, max_workers: int = 6) -> int:
    logging.info(f"Indexing {len(urls)} pages (topic={topic})...")
    fetched: List[Tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(fetch_page, u) for u in urls]
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            url, text = fut.result()
            if text:
                fetched.append((url, text))
    if not fetched:
        logging.warning("No pages fetched to index.")
        return 0
    documents: List[Document] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
    # --- Batch embedding for relevance and deduplication ---
    # This is a trade-off: it's faster to embed in batches, but
    # the original code did it one-by-one. We will stick to one-by-one
    # to keep the logic, but use the optimized deduplicate function.
    
    logging.info(f"Splitting and filtering {len(fetched)} documents...")
    for url, text in tqdm(fetched):
        parsed = urlparse(url)
        domain = parsed.netloc or ""
        doc = Document(
            page_content=text,
            metadata={
                "source": url,
                "domain": domain,
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "topic": topic
            }
        )
        chunks = splitter.split_documents([doc])
        for chunk in chunks:
            if topic and not is_relevant_to_query(chunk.page_content, topic):
                continue
            
            # --- Use optimized deduplicate ---
            if not deduplicate(chunk.page_content):
                continue
            
            documents.append(chunk)

    if not documents:
        logging.info("No documents passed the relevance/dedup filters.")
        return 0
        
    logging.info(f"Adding {len(documents)} new chunks to vector store (this may take a moment)...")
    chroma.add_documents(documents)
    try:
        chroma.persist()
    except Exception as e:
        logging.warning(f"Chroma persist failed: {e}")
    logging.info(f"Indexed {len(documents)} new chunks.")
    return len(documents)


# -------------------------
# RETRIEVAL + RERANKING
# -------------------------

# --- OPTIMIZED MMR SELECT ---
def mmr_select(query: str, q_emb: np.ndarray, candidates: List[Document], k: int = MAX_CONTEXT_CHUNKS, lambda_mult: float = 0.5) -> List[Document]:
    """
    Optimized MMR selection. Embeds all candidates ONCE.
    Accepts pre-computed query embedding 'q_emb'.
    """
    if not candidates:
        return []
    
    texts = [d.page_content for d in candidates]
    text_embs = embed_texts(texts) # Embed all candidates ONCE
    
    if text_embs.size == 0:
        return []
        
    sims = cosine_sim(q_emb, text_embs)[0]
    
    selected_docs: List[Document] = []
    selected_embs: List[np.ndarray] = [] # Store embeddings of selected docs
    remaining = set(range(len(candidates)))
    
    if not remaining:
        return []

    first_idx = int(np.argmax(sims))
    selected_docs.append(candidates[first_idx])
    selected_embs.append(text_embs[first_idx])
    remaining.remove(first_idx)
    
    while len(selected_docs) < min(k, len(candidates)) and remaining:
        mmr_scores = []
        # Stack selected embeddings for efficient batch cosine similarity
        sel_embs_stack = np.array(selected_embs) 
        
        for i in list(remaining):
            relevance = sims[i]
            
            if sel_embs_stack.size > 0:
                # Calculate diversity against all *already selected* embeddings in one go
                diversity_sims = cosine_sim(text_embs[i].reshape(1, -1), sel_embs_stack)
                diversity = float(np.max(diversity_sims)) # Max similarity to any selected doc
            else:
                diversity = 0.0
            
            mmr_score = (1 - lambda_mult) * relevance - lambda_mult * diversity
            mmr_scores.append((mmr_score, i))
            
        mmr_scores.sort(reverse=True, key=lambda x: x[0])
        sel_i = mmr_scores[0][1]
        
        selected_docs.append(candidates[sel_i])
        selected_embs.append(text_embs[sel_i]) # Add the new embedding
        remaining.remove(sel_i)
        
    return selected_docs


def rerank_with_cross_encoder(query: str, docs: List[Document]) -> List[Document]:
    # This check now also includes if the user disabled it
    if not _cross_encoder or not docs:
        return docs
    pairs = [(query, d.page_content) for d in docs]
    try:
        scores = _cross_encoder.predict(pairs)
        ranked = [d for _, d in sorted(zip(scores, docs), reverse=True, key=lambda x: x[0])]
        return ranked
    except Exception as e:
        logging.warning(f"Reranker failed: {e}")
        return docs


# -------------------------
# Improved reranker: combine semantic + lexical
# -------------------------


def _lexical_score(query: str, texts: List[str]) -> np.ndarray:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(stop_words="english", max_features=4096)
        docs = texts + [query]
        X = vec.fit_transform(docs)
        q_vec = X[-1]
        doc_vecs = X[:-1]
        sims = (doc_vecs @ q_vec.T).toarray().reshape(-1)
        doc_norms = np.sqrt(doc_vecs.multiply(doc_vecs).sum(axis=1)).A1 + 1e-9
        q_norm = np.sqrt(q_vec.multiply(q_vec).sum()) + 1e-9
        sims = sims / (doc_norms * q_norm)
        sims = np.nan_to_num(sims)
        return sims
    except Exception:
        q_tokens = set([t for t in query.lower().split() if len(t) > 2])
        scores = []
        for t in texts:
            toks = set([x for x in t.lower().split() if len(x) > 2])
            if not toks:
                scores.append(0.0)
            else:
                inter = q_tokens.intersection(toks)
                scores.append(len(inter) / max(1, len(q_tokens.union(toks))))
        return np.array(scores, dtype=float)


def combined_rerank(query: str, q_emb: np.ndarray, docs: List[Document], alpha: float = 0.7, use_cross_encoder: bool = True) -> List[Document]:
    """
    Optimized combined rerank. Accepts pre-computed query embedding 'q_emb'.
    """
    if not docs:
        return []
    texts = [d.page_content or "" for d in docs]
    lex_scores = _lexical_score(query, texts)
    sem_scores = None
    
    # use_cross_encoder is now passed in, respecting the .env setting
    if use_cross_encoder and _cross_encoder:
        try:
            pairs = [(query, t) for t in texts]
            sem = _cross_encoder.predict(pairs)
            sem_scores = np.array(sem, dtype=float)
        except Exception as e:
            logging.warning(f"Cross-encoder predict failed: {e}")
            sem_scores = None
            
    if sem_scores is None:
        try:
            # --- Use pre-computed q_emb ---
            doc_embs = embed_texts(texts)
            if doc_embs.size == 0:
                sem_scores = np.zeros(len(texts), dtype=float)
            else:
                sem_scores = cosine_sim(q_emb, doc_embs)[0]
        except Exception as e:
            logging.warning(f"Semantic embedding scoring failed: {e}")
            sem_scores = np.zeros(len(texts), dtype=float)
            
    def _normalize(arr: np.ndarray) -> np.ndarray:
        arr = np.array(arr, dtype=float)
        if arr.size == 0:
            return arr
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-9:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn + 1e-12)
        
    sem_norm = _normalize(sem_scores)
    lex_norm = _normalize(lex_scores)
    
    final_scores = alpha * sem_norm + (1.0 - alpha) * lex_norm
    
    idx_sorted = np.argsort(final_scores)[::-1]
    ranked_docs = [docs[i] for i in idx_sorted]
    
    try:
        for rank, i in enumerate(idx_sorted[:5]):
            logging.debug("Rerank top %d: final=%.4f sem=%.4f lex=%.4f src=%s", rank+1, final_scores[i], sem_norm[i], lex_norm[i], docs[i].metadata.get("source"))
    except Exception:
        pass
        
    return ranked_docs


# -------------------------
# QA helpers: prompt, extractive fallback
# -------------------------


def build_prompt(query: str, context_chunks: List[Document], convo_history: Optional[List[str]] = None) -> str:
    context = "\n\n".join([f"[Source: {c.metadata.get('source')}]\n{c.page_content}" for c in context_chunks])
    history_text = ""
    if convo_history:
        history_text = "\n\n".join([f"User: {h}" for h in convo_history[-6:]]) + "\n\n"
    prompt = (
        "You are a strict knowledge assistant. Use ONLY the provided CONTEXT. Never guess or invent facts.\n"
        "If the information is missing, say: 'The provided knowledge base does not contain this information.'\n"
        "Cite your facts by placing the source URL in square brackets after the sentence.\n\n"
        f"{history_text}\nContext:\n{context}\n\nQuestion: {query}\nAnswer:\n"
    )
    return prompt


def _extractive_answer_from_context(query: str, context_chunks: List[Document], max_chars: int = 2000) -> str:
    snippets = []
    q_tokens = set(query.lower().split())
    for c in context_chunks:
        txt = c.page_content or ""
        if any(tok in txt.lower() for tok in q_tokens):
            excerpt = txt[:max_chars].strip()
            snippets.append(f"[Source: {c.metadata.get('source')}]\n{excerpt}")
        if len("\n\n".join(snippets)) > max_chars:
            break
    if not snippets:
        top = context_chunks[0].page_content if context_chunks else ""
        return top[:max_chars] if top else "The provided knowledge base does not contain this information."
    return "\n\n".join(snippets)


# -------------------------
# Dynamic intent extraction: spaCy (lazy) + LLM + heuristics
# -------------------------


# spaCy lazy-load
try:
    import spacy
    SPACY_AVAILABLE = True
    _spacy_nlp = None
except Exception:
    SPACY_AVAILABLE = False
    _spacy_nlp = None


def _load_spacy_model(model_name: str = "en_core_web_sm"):
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp
    if not SPACY_AVAILABLE:
        return None
    try:
        _spacy_nlp = spacy.load(model_name)
        return _spacy_nlp
    except Exception:
        try:
            from spacy.cli import download
            download(model_name)
            _spacy_nlp = spacy.load(model_name)
            return _spacy_nlp
        except Exception:
            logging.warning("spaCy model load failed; spaCy will be unavailable.")
            _spacy_nlp = None
            return None


def parse_query_with_spacy_safe(query: str):
    """
    Use spaCy to extract (entity, attribute, intent_type, confidence).
    """
    nlp = _load_spacy_model()
    if not nlp:
        return None, None, None, 0.0
    try:
        doc = nlp(query)
        ents = [ent for ent in doc.ents if ent.label_ in ("PERSON", "ORG", "GPE", "PRODUCT", "NORP", "WORK_OF_ART")]
        entity = ents[0].text if ents else None
        attr = None
        intent = None
        if re.search(r"(how old|age of|what.*age|born|date of birth|dob|birthday)", query.lower()):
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


# LLM parser (Groq/OpenAI) fallback
def parse_query_with_llm(query: str, convo_history: Optional[List[str]] = None, groq_client=None, llm_client=None, max_tokens=128) -> Optional[dict]:
    system = (
        "You are a query parser. Convert the user's question into a small JSON with fields:\n"
        " - entity: the primary named entity mentioned (person, org, item) or null\n"
        " - attribute: the attribute/property requested (e.g., 'age', 'CEO', 'birthdate') or null\n"
        " - intent_type: one of 'attribute_lookup', 'comparison', 'open_question', 'action'\n"
        "Return ONLY valid JSON, nothing else."
    )
    user_msg = f"User query: \"{query}\""
    if convo_history:
        user_msg = "\n".join([f"History: {h}" for h in convo_history[-3:]]) + "\n" + user_msg
    try:
        if groq_client:
            completion = groq_client.chat.completions.create(
                model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            text = completion.choices[0].message.content.strip()
        elif llm_client:
            completion = llm_client.chat.completions.create(
                model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            text = completion.choices[0].message.content.strip()
        else:
            return None
        m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        json_text = m.group(1) if m else text
        parsed = __import__("json").loads(json_text)
        return {"entity": parsed.get("entity") if parsed.get("entity") else None,
                "attribute": parsed.get("attribute") if parsed.get("attribute") else None,
                "intent_type": parsed.get("intent_type") if parsed.get("intent_type") else None,
                "raw": parsed}
    except Exception as e:
        logging.debug(f"LLM parser failed or returned non-JSON: {e}; output: {locals().get('text','')[:200]}")
        return None


# heuristic fallback parser
def parse_query_heuristic(query: str, convo_history: Optional[List[str]] = None) -> Optional[dict]:
    low = query.lower()
    if re.search(r"(how old|what(\'s| is) .* age|age of|what age|what.*birthday|date of birth|dob|born)", low):
        m = re.search(r"how old is ([A-Za-z \.]+)", query)
        if m:
            entity = m.group(1).strip()
            return {"entity": entity, "attribute": "age", "intent_type": "attribute_lookup"}
        m = re.search(r"age of ([A-Za-z \.]+)", low)
        if m:
            entity = m.group(1).strip()
            return {"entity": entity, "attribute": "age", "intent_type": "attribute_lookup"}
        tokens = query.split()
        if len(tokens) >= 2:
            entity = " ".join(tokens[-2:])
            return {"entity": entity, "attribute": "age", "intent_type": "attribute_lookup"}
    m = re.search(r"who (is|are) (the )?(?P<role>[a-z ]+?) of (?P<entity>.+)", low)
    if m:
        role = m.group("role").strip()
        ent = m.group("entity").strip()
        return {"entity": ent, "attribute": role, "intent_type": "attribute_lookup"}
    return None


def detect_intent_dynamic(query: str, convo_history: Optional[List[str]] = None, groq_client=None, llm_client=None) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Prefer spaCy (fast local) -> LLM parser (Groq/llm_client) -> heuristic.
    Returns (entity, attribute, intent_type)
    """
    # 1) spaCy
    try:
        ent, attr, intent, conf = parse_query_with_spacy_safe(query)
        if conf and conf >= 0.6:
            logging.debug(f"spaCy parsed intent (conf={conf:.2f}): entity={ent}, attribute={attr}, intent={intent}")
            return ent, attr, intent
        else:
            logging.debug(f"spaCy parse low-conf ({conf}) or not available; falling back.")
    except Exception:
        logging.debug("spaCy parse raised exception; falling back.")

    # 2) LLM parse
    if groq_client or llm_client:
        parsed = parse_query_with_llm(query, convo_history=convo_history, groq_client=groq_client, llm_client=llm_client)
        if parsed:
            logging.debug(f"LLM parsed intent: {parsed}")
            return parsed.get("entity"), parsed.get("attribute"), parsed.get("intent_type")

    # 3) heuristic
    parsed = parse_query_heuristic(query, convo_history=convo_history)
    if parsed:
        logging.debug(f"Heuristic parsed intent: {parsed}")
        return parsed.get("entity"), parsed.get("attribute"), parsed.get("intent_type")

    return None, None, None


# -------------------------
# Attribute verification heuristics
# -------------------------
NUMBER_REGEX = re.compile(r"\b(?:\d{1,3}(?:,\d{3})*|\d{4})\b")


def context_contains_attribute(attr: str, query: str, context_chunks: List[Document]) -> bool:
    """
    Heuristic check for presence of attribute in context chunks.
    Works best for numeric/date attributes like age/birthdate but also checks for keywords for other attributes.
    """
    if not context_chunks:
        return False
    q_low = query.lower()
    attr_low = (attr or "").lower()
    # simple keyword sets for attribute types - kept minimal; spaCy/LLM identify attribute phrase itself
    attr_tokens = set(attr_low.split()) if attr_low else set()
    for c in context_chunks:
        txt = (c.page_content or "").lower()
        if not txt:
            continue
        # direct attribute token presence
        if attr_low and attr_low in txt:
            # if numeric attribute, look for number nearby
            if any(tok in attr_low for tok in ("age", "born", "birth", "birthday", "dob", "year")):
                for m in re.finditer(re.escape(attr_low), txt):
                    start = max(0, m.start()-80)
                    end = min(len(txt), m.end()+80)
                    window = txt[start:end]
                    if NUMBER_REGEX.search(window) or re.search(r"born\s+\d{4}", window):
                        return True
                # fallback: find any year or number anywhere plus attr token anywhere
                if NUMBER_REGEX.search(txt):
                    return True
            else:
                # non-numeric attribute presence is likely enough
                return True
        else:
            # if attribute not explicitly present, look for numbers (age) near entity mention
            if "age" in attr_low or attr_low in ("age", "birth", "born", "birthday", "dob"):
                if NUMBER_REGEX.search(txt) and (attr_low or ""):
                    # further check if entity name present nearby (best-effort)
                    # find entity from query
                    # naive entity token heuristic: last capitalized tokens
                    # If query contains name tokens, require their presence
                    # fallback: accept numeric presence
                    return True
    return False


# -------------------------
# High-level web search + indexing helper
# -------------------------


def web_search_and_index(query: str, max_results: int = 8, topic: Optional[str] = None) -> List[str]:
    q = query.strip()
    logging.info(f"Web search (target): '{q}'")
    new_urls = dynamic_google_search(q, max_results=max_results)
    if not new_urls:
        logging.info("No new URLs discovered by web search.")
        return []
    unique_urls = []
    seen = set()
    for u in new_urls:
        if u in seen:
            continue
        seen.add(u)
        unique_urls.append(u)
    try:
        indexed_count = index_urls(unique_urls, topic=topic)
        logging.info(f"Indexed {indexed_count} URLs from web search.")
        return unique_urls
    except Exception as e:
        logging.warning(f"Indexing during web_search failed: {e}")
        return []


def get_groq_client():
    try:
        from groq import Groq
    except Exception as e:
        logging.warning("groq package not available: %s", e)
        return None
    if not GROQ_API_KEY:
        logging.warning("GROQ_API_KEY not set; Groq client unavailable.")
        return None
    try:
        client = Groq(api_key=GROQ_API_KEY)
        logging.info("Groq client initialized.")
        return client
    except Exception as e:
        logging.warning("Failed to initialize Groq client: %s", e)
        return None


# -------------------------
# Final dynamic answer function (integrated with lexical/topic checks + open-question forcing + post-rerank verification)
# -------------------------


# ---------- Improved synthesis & nicer fallback ----------
def synthesize_answer_with_llm(query: str, context: List[Document], llm_client=None, groq_client=None) -> str:
    """
    Produce a human-like, structured answer using an LLM.
    Requirements:
      - context: list of Document objects (with metadata.source)
      - llm_client: OpenAI-like client with chat.completions.create interface OR groq client
    Output: a string answer that:
      - summarizes key facts
      - lists short pros/cons / recommended option(s)
      - includes inline citations in square brackets after the sentence: [https://...]
      - is concise and written in a human tone
    """
    if not context:
        return ""

    # Prepare compact context (limit per chunk to avoid huge prompts)
    max_chunk_chars = 1200
    ctx_lines = []
    for c in context:
        src = c.metadata.get("source") if c.metadata else "unknown"
        txt = (c.page_content or "")[:max_chunk_chars].strip().replace("\n", " ")
        ctx_lines.append(f"[Source: {src}]\n{txt}")

    context_block = "\n\n".join(ctx_lines)[:MAX_TOKENS_CONTEXT * 4]

    # Strong instructive system prompt
    system = (
        "You are a succinct, factual assistant that only uses the provided context to answer. "
        "Write in a helpful, human tone (not robotic). Always follow these rules:\n"
        "1) Use ONLY the information in the Context below. Never hallucinate.\n"
        "2) Start with a one-line direct answer (recommendation or conclusion).\n"
        "3) Then provide 2–4 short bullet points summarizing why, including concrete facts from the context.\n"
        "4) Provide a concise 'Why this choice' paragraph (1–2 sentences).\n"
        "5) End with 'Sources:' and list the URLs used (each on its own line).\n"
        "6) Cite the source inline (place the source URL in square brackets) directly after any sentence that uses facts from that source.\n"
        "Keep answer length under 450 words unless the question requests a long explanation."
    )
    user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"

    try:
        if groq_client:
            completion = groq_client.chat.completions.create(
                model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
                temperature=0.05,
                max_tokens=600,
            )
            text = completion.choices[0].message.content.strip()
            return text
        elif llm_client:
            completion = llm_client.chat.completions.create(
                model=os.getenv("LLM_MODEL", LLM_MODEL_NAME),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
                temperature=0.05,
                max_tokens=600,
            )
            text = completion.choices[0].message.content.strip()
            return text
    except Exception as e:
        logging.warning(f"Synthesis LLM failed: {e}")
        return ""


def nicely_aggregate_extractive(query: str, context: List[Document], max_chars: int = 1600) -> str:
    """
    Better extractive fallback: cluster snippets, rewrite small sentences (light heuristics),
    and produce a short human-readable answer with source list.
    This is not as good as LLM, but more readable than a raw stack of chunks.
    """
    if not context:
        return "The provided knowledge base does not contain this information."

    # pick top 6 chunks and try to extract 1-2 sentences each
    pieces = []
    for c in context[:6]:
        txt = (c.page_content or "").strip()
        src = c.metadata.get("source") if c.metadata else "unknown"
        # try to extract first 2 meaningful sentences
        sents = re.split(r'(?<=[.!?])\s+', txt)
        excerpt = " ".join(s for s in sents if len(s.split()) > 6)[:400]
        if not excerpt:
            excerpt = txt[:300]
        excerpt = excerpt.replace("\n", " ").strip()
        pieces.append((excerpt, src))

    # de-duplicate similar excerpts (naive)
    seen = set()
    out_lines = []
    for excerpt, src in pieces:
        key = excerpt[:80]
        if key in seen:
            continue
        seen.add(key)
        if len(excerpt) > 200:
            excerpt = excerpt[:197].rsplit(" ", 1)[0] + "..."
        out_lines.append(f"{excerpt} [{src}]")

    # craft a short summary (simple heuristic)
    summary_lines = []
    text_all = " ".join([p for p, s in pieces]).lower()
    model_cands = ["all-mpnet-base-v2", "all-minilm-l6-v2", "e5", "bge", "mpnet", "minilm", "intfloat/e5"]
    picked = None
    for m in model_cands:
        if m in text_all:
            picked = m
            break
    if picked:
        summary_lines.append(f"Recommendation (from available context): Prefer **{picked}** based on the cited sources.")
    else:
        summary_lines.append("Recommendation (from available context): Several open-source embedding models are recommended — see sources below.")

    summary_lines.append("")
    summary_lines.append("Key points:")
    for ln in out_lines[:4]:
        summary_lines.append(f"- {ln}")

    summary_lines.append("")
    summary_lines.append("Sources:")
    used = []
    for _, src in pieces:
        if src and src not in used:
            used.append(src)
    for u in used:
        summary_lines.append(f"- {u}")

    return "\n".join(summary_lines)[:max_chars]


# ---------- End improved synthesis & fallback ----------


def answer_question_dynamic(query: str, llm_client=None, convo_history: Optional[List[str]] = None) -> Tuple[str, List[str]]:
    logging.info(f"[DYNAMIC QUERY] {query}")

    # --- OPTIMIZATION: Embed query ONCE ---
    try:
        q_emb = embed_query_text(query)
    except Exception as e:
        logging.error(f"Failed to embed query: {e}")
        return "There was an error processing the request.", []
    # -------------------------------------

    new_topic = True
    topic_sim = 0.0
    try:
        # Pass pre-computed q_emb
        new_topic, topic_sim = topic_changed(q_emb) 
    except Exception:
        new_topic = True

    if new_topic:
        logging.debug("Detected topic change or no previous query embedding; treating as fresh.")
    else:
        logging.debug("No significant topic change detected.")
        
    # Update state immediately
    _update_last_query_state(query, q_emb)

    # 1) local retrieval
    try:
        candidates = chroma.similarity_search(query, k=30)
    except Exception as e:
        logging.warning(f"Local retrieval failed: {e}")
        candidates = []

    # 2) compute top similarity
    # Pass pre-computed q_emb
    top_sim = is_local_match_strong(q_emb, candidates, n_top=5)
    logging.info(f"Local top similarity = {top_sim:.3f}")

    # ---------------------------
    # NEW: intent-aware + lexical/topic-change checks
    # ---------------------------
    groq_client = get_groq_client()
    entity, attribute, intent_type = detect_intent_dynamic(query, convo_history=convo_history, groq_client=groq_client, llm_client=llm_client)
    logging.debug(f"Early intent detection: entity={entity}, attribute={attribute}, intent_type={intent_type}")

    # Force web search for open/comparative questions (patch)
    force_web_for_open = False
    try:
        if intent_type and intent_type == "open_question":
            logging.info("Detected open_question intent -> forcing web-wide search for fresh results.")
            force_web_for_open = True
        elif COMPARATIVE_RE.search(query):
            logging.info("Detected comparative keywords in query -> forcing web-wide search for fresh results.")
            force_web_for_open = True
    except Exception:
        force_web_for_open = False

    # 1) topic-change check (query vs last query)
    # We already have topic_sim from the call to topic_changed()
    logging.debug(f"Query-to-last-query similarity = {topic_sim:.3f}")
    if topic_sim < TOP_SIM_TOPIC_THRESHOLD or force_web_for_open:
        logging.info("Query is a new topic (low similarity to last query) or marked open/comparative -> Forcing web search behavior.")
        top_sim_effective = 0.0
    else:
        top_sim_effective = top_sim

    # 2) lexical overlap / entity presence check among top retrieved docs
    try:
        test_docs = (candidates[:TOP_LEXICAL_DOCS] if candidates else [])
        test_texts = [d.page_content or "" for d in test_docs]
        lex_scores = _lexical_score(query, test_texts) if len(test_texts) else np.array([])
        lex_max = float(np.max(lex_scores)) if lex_scores.size else 0.0
        logging.debug(f"Top lexical overlap (max over top {TOP_LEXICAL_DOCS}) = {lex_max:.3f}")
        # If semantic sim is high but lexical overlap is tiny, treat as weak match
        if top_sim_effective >= BEST_SCORE_WEAK and lex_max < LEXICAL_THRESHOLD:
            logging.info("High semantic similarity but low lexical overlap — treating local match as weak to avoid stale-topic retrieval.")
            top_sim_effective = 0.0
        # If entity present but it is not mentioned lexically in top docs -> weak
        if entity:
            ent_low = entity.lower()
            found_ent = any(ent_low in (d.page_content or "").lower() for d in test_docs)
            logging.debug(f"Entity '{entity}' lexical presence in top docs: {found_ent}")
            if not found_ent:
                logging.info("Entity not found lexically in top docs — treating local match as weak.")
                top_sim_effective = 0.0
    except Exception as e:
        logging.debug(f"Lexical verification failed: {e}")
        # fall back to semantic-only behavior
        top_sim_effective = top_sim_effective if 'top_sim_effective' in locals() else top_sim

    # 3) Final decision: perform web search if effective sim is weak or no candidates
    if (top_sim_effective < BEST_SCORE_WEAK) or (not candidates):
        logging.info(f"Local KB appears weak (effective_top_sim={top_sim_effective:.3f}) — performing web-wide search & indexing.")
        web_search_and_index(query, max_results=8, topic=query)
        try:
            candidates = chroma.similarity_search(query, k=50)
        except Exception as e:
            logging.warning(f"Re-retrieval after indexing failed: {e}")
            candidates = []

    # --------------------------- end new block
    if not candidates:
        logging.info("No candidates available after retrieval and optional indexing.")
        return ("The provided knowledge base does not contain this information.", [])

    candidates = list(candidates)

    # 4) MMR select
    # Pass pre-computed q_emb
    selected = mmr_select(query, q_emb, candidates, k=MAX_CONTEXT_CHUNKS, lambda_mult=0.4)

    # 5) combined rerank
    # Pass pre-computed q_emb
    ranked = combined_rerank(query, q_emb, selected, alpha=0.75, use_cross_encoder=USE_CROSS_ENCODER)

    # 6) Build context respecting char budget
    context: List[Document] = []
    char_budget = MAX_TOKENS_CONTEXT * 4
    acc = 0
    for d in ranked:
        l = len(d.page_content or "")
        if acc + l > char_budget:
            break
        context.append(d)
        acc += l

    # If we have no built context, force a web search immediately
    if not context:
        logging.info("No context selected from rerank — forcing web search & indexing.")
        web_search_and_index(query, max_results=12, topic=query)
        try:
            candidates = chroma.similarity_search(query, k=80)
            # Pass pre-computed q_emb
            selected = mmr_select(query, q_emb, candidates, k=MAX_CONTEXT_CHUNKS, lambda_mult=0.4)
            # Pass pre-computed q_emb
            ranked = combined_rerank(query, q_emb, selected, alpha=0.75, use_cross_encoder=USE_CROSS_ENCODER)
            # rebuild context
            context = []
            acc = 0
            for d in ranked:
                l = len(d.page_content or "")
                if acc + l > char_budget:
                    break
                context.append(d)
                acc += l
        except Exception as e:
            logging.warning(f"Re-retrieval after forced indexing failed: {e}")
            context = []

    # Log chosen sources
    sources = [c.metadata.get("source") for c in context]
    logging.info(f"Selected context sources ({len(sources)}):")
    for s in sources:
        logging.info(f"  - {s}")

    # ---------- EXTRA SAFETY: verify context actually answers the query ----------
    # Compute lexical overlap of the built context (top chunks) with the query.
    try:
        built_texts = [c.page_content or "" for c in context[:TOP_LEXICAL_DOCS]]
        lex_scores_built = _lexical_score(query, built_texts) if built_texts else np.array([])
        lex_max_built = float(np.max(lex_scores_built)) if lex_scores_built.size else 0.0
        logging.debug(f"Built-context top lexical overlap = {lex_max_built:.3f}")
    except Exception as e:
        logging.debug(f"Built-context lexical scoring failed: {e}")
        lex_max_built = 0.0

    # If this is an attribute query, check attribute presence explicitly
    groq_client = get_groq_client()
    entity, attribute, intent_type = detect_intent_dynamic(query, convo_history=convo_history, groq_client=groq_client, llm_client=llm_client)
    logging.debug(f"Post-context intent detection: entity={entity}, attribute={attribute}, intent_type={intent_type}")

    need_targeted_search = False

    # If it's an open/comparative question, force web search (we prefer fresh web for recommendations)
    if intent_type == "open_question" or COMPARATIVE_RE.search(query):
        logging.info("Detected open/comparative question after rerank — will force web search for fresh results.")
        need_targeted_search = True

    # If lexical overlap is too low, force web search
    if lex_max_built < LEXICAL_THRESHOLD:
        logging.info("Built context lexical overlap is low — forcing web search to avoid stale-topic answers.")
        need_targeted_search = True

    # If attribute query and attribute not present, force targeted web search
    if attribute:
        has_attr = context_contains_attribute(attribute, query, context)
        logging.debug(f"Attribute presence check: {attribute} found={has_attr}")
        if not has_attr:
            logging.info(f"Attribute '{attribute}' not found in context — will perform targeted web search.")
            need_targeted_search = True

    # If entity detected but not lexically present in built context, force search
    if entity:
        ent_low = entity.lower()
        found_ent = any(ent_low in (c.page_content or "").lower() for c in context)
        if not found_ent:
            logging.info(f"Entity '{entity}' not found in built context — forcing web search.")
            need_targeted_search = True

    # If we decided to search, do a web search and re-run retrieval & rerank once
    if need_targeted_search:
        targeted_query = (f"{entity} {attribute}" if entity and attribute else query).strip()
        logging.info(f"Performing targeted web-indexing for: '{targeted_query}'")
        web_search_and_index(targeted_query, max_results=12, topic=query)
        try:
            candidates = chroma.similarity_search(query, k=100)
            # Pass pre-computed q_emb
            selected = mmr_select(query, q_emb, list(candidates), k=MAX_CONTEXT_CHUNKS, lambda_mult=0.4)
            # Pass pre-computed q_emb
            ranked = combined_rerank(query, q_emb, selected, alpha=0.75, use_cross_encoder=USE_CROSS_ENCODER)
            # rebuild context
            context = []
            acc = 0
            for d in ranked:
                l = len(d.page_content or "")
                if acc + l > char_budget:
                    break
                context.append(d)
                acc += l
            sources = [c.metadata.get("source") for c in context]
            logging.info(f"After targeted indexing, selected sources ({len(sources)}):")
            for s in sources:
                logging.info(f"  - {s}")
        except Exception as e:
            logging.warning(f"Re-retrieval after targeted indexing failed: {e}")

    # Final safety: if still no context, return fallback now (avoid silent success)
    if not context:
        logging.info("After forced/fallback attempts, no context found. Returning fallback message.")
        return ("The provided knowledge base does not contain this information.", [])

    # ---------- LLM generation (Groq preferred) ----------
    # Replaced the previous minimal LLM block with a stronger synthesis attempt + nicer fallback
    groq_client = get_groq_client()
    synth = ""
    try:
        synth = synthesize_answer_with_llm(query, context, llm_client=llm_client, groq_client=groq_client)
    except Exception as e:
        logging.warning(f"Synthesis attempt raised: {e}")

    if synth:
        # State was already updated at the start
        return synth, sources

    # LLM either not available or failed — use nicer extractive aggregation fallback
    try:
        answer = nicely_aggregate_extractive(query, context, max_chars=2000)
    except Exception as e:
        logging.warning(f"Extractive aggregation failed: {e}")
        answer = _extractive_answer_from_context(query, context, max_chars=2000)

    # State was already updated at the start
    return answer, sources


# -------------------------
# Topic change helpers (used earlier)
# -------------------------
def is_local_match_strong(q_emb: np.ndarray, candidates: List[Document], n_top: int = 5) -> float:
    """Optimized: Accepts pre-computed query embedding 'q_emb'."""
    try:
        if not candidates:
            return 0.0
        # q_emb is passed in
        top_docs = candidates[:n_top]
        texts = [d.page_content for d in top_docs if getattr(d, "page_content", None)]
        if not texts:
            return 0.0
        emb = embed_texts(texts)
        sims = cosine_sim(q_emb, emb)[0]
        if sims.size == 0:
            return 0.0
        return float(np.max(sims))
    except Exception:
        return 0.0


def topic_changed(q_emb: np.ndarray, threshold: float = 0.15) -> Tuple[bool, float]:
    """
    Optimized: Accepts pre-computed query embedding 'q_emb'.
    Returns (topic_has_changed, similarity_score)
    """
    global _LAST_QUERY_EMB, _LAST_QUERY_TEXT
    try:
        if _LAST_QUERY_EMB is None:
            return True, 0.0
        # q_emb is passed in
        sim = float(cosine_sim(q_emb, _LAST_QUERY_EMB)[0, 0])
        logging.debug(f"Topic similarity to last query: {sim:.3f}")
        return sim < threshold, sim
    except Exception:
        return True, 0.0


def _update_last_query_state(query: str, q_emb: np.ndarray):
    """Optimized: Accepts pre-computed query embedding 'q_emb'."""
    global _LAST_QUERY_EMB, _LAST_QUERY_TEXT
    _LAST_QUERY_EMB = q_emb
    _LAST_QUERY_TEXT = query
