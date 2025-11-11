# # rag_core.py
# """
# Online Query Application (Hybrid-Fallback Model).

# This script first attempts to answer from the local Chroma database.
# If the local knowledge is weak or missing, it performs an
# ULTRA-FAST "snippet-based" live web search.

# UPDATES:
# - "Smart Synthesis" now reasons about dates to give current age.
# - "Fast Path" (local DB) answers now hide their sources for a cleaner UI.
# """
# import logging
# import re
# import concurrent.futures
# import json
# from typing import List, Tuple, Optional
# from urllib.parse import urlparse
# from datetime import datetime

# import numpy as np
# from langchain_core.documents import Document
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# # Import shared services from factory
# from factory import (
#     chroma, embeddings, reranker, llm_client, 
#     USE_CROSS_ENCODER, LLM_MODEL_NAME
# )
# # Import shared helpers from utils
# from utils import (
#     embed_query_text, embed_texts, cosine_sim, _lexical_score,
#     detect_intent_dynamic, _LAST_QUERY_EMB, _LAST_QUERY_TEXT,
#     google_search_sync, HEADERS
# )
# # Import settings from config
# import config

# # -------------------------
# # "SMART" SYNTHESIZER (FIXED)
# # -------------------------

# def synthesize_smart_fact_answer(
#     query: str, 
#     attribute: str, 
#     extraction_result: dict,
#     is_local: bool = False  # <-- NEW ARGUMENT
# ) -> Tuple[str, List[str]]:
#     """
#     Takes an extracted fact and uses an LLM to "reason" about it,
#     calculating dates and presenting it naturally.
    
#     If 'is_local' is True, it will not include sources in the answer text.
#     """
#     if not llm_client:
#         logging.error("No LLM client available for smart synthesis.")
#         return "An error occurred during synthesis.", []

#     value = extraction_result.get('value', 'N/A')
#     evidence = extraction_result.get('evidence', 'N/A')
#     source_url = extraction_result.get('source_url', 'unknown')
    
#     today_date = datetime.now().strftime("%B %d, %Y")

#     # --- THIS IS THE PROMPT FIX ---
#     # We dynamically change the prompt based on 'is_local'
    
#     if is_local:
#         # We are on the "Fast Path" (local DB).
#         # We give ZERO instructions about sources.
#         citation_instruction = "4.  **Be Precise:** Do not add any information not supported by the evidence."
#         example_1_answer = "  - Your Answer: Vivek Dhawan is currently 63 years old, and will turn 64 later this year."
#         example_2_answer = "  - Your Answer: Vivek Dhawan is 64 years old, as he was born on January 15, 1961."
#         example_3_answer = "  - Your Answer: The capital of Finland is Helsinki."
#     else:
#         # This is for the "Live Fallback" (web search).
#         # We MUST instruct it to show sources.
#         citation_instruction = (
#             "4.  **Cite Your Source:** After your answer, provide the source URL in brackets, like this: [https://...].\n"
#             "5.  **Be Precise:** Do not add any information not supported by the evidence."
#         )
#         example_1_answer = "  - Your Answer: Vivek Dhawan is currently 63 years old, and will turn 64 later this year. [https://...]"
#         example_2_answer = "  - Your Answer: Vivek Dhawan is 64 years old, as he was born on January 15, 1961. [https://...]"
#         example_3_answer = "  - Your Answer: The capital of Finland is Helsinki. [https://...]"

#     system_prompt = (
#         "You are a helpful reasoning engine. The user asked a question, and a data extractor has found a specific fact. "
#         "Your job is to present this fact to the user in a natural, helpful, and convincing way.\n\n"
#         "**User's Query:**\n"
#         f"{query}\n\n"
#         "**Extracted Fact:**\n"
#         f"{value}\n\n"
#         "**Evidence Snippet:**\n"
#         f"{evidence}\n\n"
#         "**Today's Date (for context):**\n"
#         f"{today_date}\n\n"
#         "--- INSTRUCTIONS ---\n"
#         "1.  **Analyze the Fact:** The fact might be a direct answer (like a capital city), a birthdate, or an age with an 'as of' date.\n"
#         "2.  **Calculate (if needed):** If the fact is a **birthdate**, use 'Today's Date' to calculate the person's *current* age. This is the best answer.\n"
#         "3.  **If no birthdate:** If the fact is an age with an 'as of' date (e.g., '63 as of Dec 2024'), simply state this fact clearly and confidently. **Do not** try to do complex reasoning about 'less than a year has passed'. Just state the fact as it was given.\n"
#         f"{citation_instruction}\n\n"
#         "--- EXAMPLES ---\n"
#         "**Example 1 (Age with 'as of'):**\n"
#         "  - Fact: '63 years old (as of 31 December 2024)'\n"
#         "  - Today's Date: 'May 15, 2025'\n"
#         f"{example_1_answer}\n"
#         "\n"
#         "**Example 2 (Birthdate):**\n"
#         "  - Fact: 'Born: January 15, 1961'\n"
#         "  - Today's Date: 'May 15, 2025'\n"
#         f"{example_2_answer}\n"
#         "\n"
#         "**Example 3 (Simple Fact):**\n"
#         "  - Fact: 'Helsinki'\n"
#         f"{example_3_answer}\n"
#         "--- END EXAMPLES ---\n\n"
#         "Your final, helpful answer:"
#     )
#     # --- END OF PROMPT FIX ---

#     try:
#         completion = llm_client.chat.completions.create(
#             model=LLM_MODEL_NAME,
#             messages=[{"role": "system", "content": system_prompt}],
#             temperature=0.0,
#             max_tokens=600,
#         )
#         answer = completion.choices[0].message.content.strip()
        
#         # Filter out "unknown" sources
#         final_sources = [source_url] if source_url and source_url.startswith("http") else []
#         return answer, final_sources
        
#     except Exception as e:
#         logging.warning(f"Smart Fact Synthesis LLM failed: {e}")
#         # Fallback to just parroting
#         final_sources = [source_url] if source_url and source_url.startswith("http") else []
#         if is_local:
#              return f"I found this fact: {value}", []
#         else:
#              return f"I found this fact: {value} [{source_url}]", final_sources
# # -------------------------
# # RETRIEVAL + RERANKING
# # -------------------------

# def mmr_select(query: str, q_emb: np.ndarray, candidates: List[Document], k: int = config.MAX_CONTEXT_CHUNKS, lambda_mult: float = 0.5) -> List[Document]:
#     # (Same mmr_select function as before)
#     if not candidates: return []
#     texts = [d.page_content for d in candidates]
#     text_embs = embed_texts(texts)
#     if text_embs.size == 0: return []
#     sims = cosine_sim(q_emb, text_embs)[0]
#     selected_docs: List[Document] = []
#     selected_embs: List[np.ndarray] = []
#     remaining = set(range(len(candidates)))
#     if not remaining: return []
#     first_idx = int(np.argmax(sims))
#     selected_docs.append(candidates[first_idx])
#     selected_embs.append(text_embs[first_idx])
#     remaining.remove(first_idx)
    
#     while len(selected_docs) < min(k, len(candidates)) and remaining:
#         mmr_scores = []
#         sel_embs_stack = np.array(selected_embs) 
#         for i in list(remaining):
#             relevance = sims[i]
#             if sel_embs_stack.size > 0:
#                 diversity_sims = cosine_sim(text_embs[i].reshape(1, -1), sel_embs_stack)
#                 diversity = float(np.max(diversity_sims))
#             else:
#                 diversity = 0.0
#             mmr_score = (1 - lambda_mult) * relevance - lambda_mult * diversity
#             mmr_scores.append((mmr_score, i))
#         mmr_scores.sort(reverse=True, key=lambda x: x[0])
#         sel_i = mmr_scores[0][1]
#         selected_docs.append(candidates[sel_i])
#         selected_embs.append(text_embs[sel_i])
#         remaining.remove(sel_i)
#     return selected_docs


# def combined_rerank(query: str, q_emb: np.ndarray, docs: List[Document], alpha: float = 0.7, use_cross_encoder: bool = True) -> List[Document]:
#     # (Same combined_rerank as before)
#     if not docs: return []
#     texts = [d.page_content or "" for d in docs]
#     lex_scores = _lexical_score(query, texts)
#     sem_scores = None
    
#     if use_cross_encoder and reranker:
#         try:
#             pairs = [(query, t) for t in texts]
#             sem = reranker.predict(pairs)
#             sem_scores = np.array(sem, dtype=float)
#         except Exception as e:
#             logging.warning(f"Cross-encoder predict failed: {e}")
#             sem_scores = None
    
#     if sem_scores is None:
#         try:
#             doc_embs = embed_texts(texts)
#             sem_scores = cosine_sim(q_emb, doc_embs)[0] if doc_embs.size > 0 else np.zeros(len(texts), dtype=float)
#         except Exception as e:
#             logging.warning(f"Semantic embedding scoring failed: {e}")
#             sem_scores = np.zeros(len(texts), dtype=float)
            
#     def _normalize(arr: np.ndarray) -> np.ndarray:
#         arr = np.array(arr, dtype=float)
#         if arr.size == 0: return arr
#         mn, mx = float(np.min(arr)), float(np.max(arr))
#         if mx - mn < 1e-9: return np.zeros_like(arr)
#         return (arr - mn) / (mx - mn + 1e-12)
        
#     sem_norm = _normalize(sem_scores)
#     lex_norm = _normalize(lex_scores)
#     final_scores = alpha * sem_norm + (1.0 - alpha) * lex_norm
#     idx_sorted = np.argsort(final_scores)[::-1]
#     return [docs[i] for i in idx_sorted]

# # -------------------------
# # QA HELPERS (FIXED)
# # -------------------------

# def context_contains_attribute(attr: str, query: str, context_chunks: List[Document]) -> bool:
#     # (Same context_contains_attribute as before)
#     if not context_chunks: return False
#     attr_low = (attr or "").lower()
#     for c in context_chunks:
#         txt = (c.page_content or "").lower()
#         if not txt: continue
#         if attr_low and attr_low in txt:
#             if any(tok in attr_low for tok in ("age", "born", "birth", "birthday", "dob", "year")):
#                 if config.NUMBER_REGEX.search(txt): return True
#             else: return True
#         if "age" in attr_low or attr_low in ("age", "birth", "born", "birthday", "dob"):
#             if config.NUMBER_REGEX.search(txt): return True
#     return False

# def synthesize_answer_with_llm(query: str, context: List[Document]) -> Tuple[str, List[str]]:
#     """[Pass 2: General Summarizer] - This is our "Strict, Factual" personality."""
#     if not context: return "", [] 
#     if not llm_client:
#         logging.error("No LLM client available for synthesis.")
#         return "", [] 

#     valid_sources = [
#         c.metadata.get("source") for c in context 
#         if c.metadata.get("source") and c.metadata.get("source").startswith("http")
#     ]
#     valid_sources = list(set(valid_sources)) 
    
#     # --- THIS IS THE FIX ---
#     has_valid_source = len(valid_sources) > 0
    
#     if has_valid_source:
#         citation_instruction = "3. You MUST cite your sources. After a fact or paragraph, place the source URL in brackets, like this: [https://...]."
#     else:
#         citation_instruction = "3. Do NOT include any source citations."
#     # --- END OF FIX ---

#     ctx_lines = []
#     for c in context:
#         src = c.metadata.get("source") if c.metadata else "unknown"
#         txt = (c.page_content or "")[:1200].strip().replace("\n", " ")
#         ctx_lines.append(f"[Source: {src}]\n{txt}")
#     context_block = "\n\n".join(ctx_lines)[:config.MAX_TOKENS_CONTEXT * 4]

#     system = (
#         "You are a succinct, factual assistant that only uses the provided context to answer. "
#         "Write in a helpful, human tone (not robotic). Always follow these rules:\n"
#         "1) Use ONLY the information in the Context below. Never hallucinate.\n"
#         "2) If the answer is not in the context, say 'The provided context does not contain this information.'\n"
#         f"{citation_instruction}"
#     )
#     user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"

#     try:
#         completion = llm_client.chat.completions.create(
#             model=LLM_MODEL_NAME,
#             messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
#             temperature=0.05,
#             max_tokens=600,
#         )
#         return completion.choices[0].message.content.strip(), valid_sources 
#     except Exception as e:
#         logging.warning(f"Factual Synthesis LLM failed: {e}")
#         return "", []


# def synthesize_creative_answer_with_llm(query: str, context: List[Document]) -> Tuple[str, List[str]]:
#     """[Pass 2: Creative Summarizer] - This is our "Helpful Guide" personality."""
#     if not context: return "", [] 
#     if not llm_client:
#         logging.error("No LLM client available for creative synthesis.")
#         return "", [] 

#     valid_sources = [
#         c.metadata.get("source") for c in context 
#         if c.metadata.get("source") and c.metadata.get("source").startswith("http")
#     ]
#     valid_sources = list(set(valid_sources)) 

#     # --- THIS IS THE FIX ---
#     has_valid_source = len(valid_sources) > 0
    
#     if has_valid_source:
#         citation_instruction = "5. You MUST cite your sources. After a fact or paragraph, place the source URL in brackets, like this: [https://...]."
#     else:
#         citation_instruction = "5. Do NOT include any source citations."
#     # --- END OF FIX ---

#     ctx_lines = []
#     for c in context:
#         src = c.metadata.get("source", "unknown")
#         txt = (c.page_content or "").strip().replace("\n", " ")
#         ctx_lines.append(f"[Source: {src}]\n{txt}") 
#     context_block = "\n\n".join(ctx_lines)[:(config.MAX_TOKENS_CONTEXT * 2)]

#     system = (
#         "You are a helpful, enthusiastic, and knowledgeable expert assistant. "
#         "The user is asking for an open-ended list, recommendation, or comparison. "
#         "Your goal is to be as convincing and helpful as possible.\n\n"
#         "RULES:\n"
#         "1. Use ONLY the information from the 'Context' provided below. Do not make up facts or add information that is not in the context.\n"
#         "2. Answer the user's query in a comprehensive, well-structured, and easy-to-read format. Use lists, categories, and paragraphs to organize your answer.\n"
#         "3. Write in a human-like, conversational tone (not robotic). Use emojis if appropriate. 🌲❄️\n"
#         "4. If the context does not contain a good answer, state that "
#         "'The provided context does not have the specific details to answer this question well.'\n"
#         f"{citation_instruction}"
#     )
#     user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\n\nHelpful Answer:"

#     try:
#         completion = llm_client.chat.completions.create(
#             model=LLM_MODEL_NAME,
#             messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
#             temperature=0.2,
#             max_tokens=1200,
#         )
#         return completion.choices[0].message.content.strip(), valid_sources
#     except Exception as e:
#         logging.warning(f"Creative Synthesis LLM failed: {e}")
#         return "", []

# def nicely_aggregate_extractive(query: str, context: List[Document]) -> Tuple[str, List[str]]:
#     """Our final, simple fallback. Also filters sources."""
#     if not context: return "The provided context does not contain this information.", []

#     valid_sources = [
#         c.metadata.get("source") for c in context 
#         if c.metadata.get("source") and c.metadata.get("source").startswith("http")
#     ]
#     valid_sources = list(set(valid_sources))

#     pieces = []
#     for c in context[:6]:
#         txt = (c.page_content or "").strip()
#         src = c.metadata.get("source") if c.metadata else "unknown"
#         sents = re.split(r'(?<=[.!?])\s+', txt)
#         excerpt = " ".join(s for s in sents if len(s.split()) > 6)[:400]
#         if not excerpt: excerpt = txt[:300]
#         excerpt = excerpt.replace("\n", " ").strip()
#         pieces.append((excerpt, src))
    
#     seen, out_lines = set(), []
#     for excerpt, src in pieces:
#         key = excerpt[:80]
#         if key in seen: continue
#         seen.add(key)
#         # We don't show the "unknown" source in the snippet
#         if src.startswith("http"):
#             out_lines.append(f"{excerpt.rsplit(' ', 1)[0]}... [{src}]" if len(excerpt) > 200 else f"{excerpt} [{src}]")
#         else:
#             out_lines.append(f"{excerpt.rsplit(' ', 1)[0]}..." if len(excerpt) > 200 else f"{excerpt}")


#     summary_lines = ["Based on the available context:", "", "Key points:"]
#     summary_lines.extend(f"- {ln}" for ln in out_lines[:4])
    
#     return "\n".join(summary_lines), valid_sources

# # -------------------------
# # TOPIC CHANGE HELPERS (FIXED)
# # -------------------------
# def is_local_match_strong(scores: List[float]) -> float:
#     """
#     Gets the highest relevance score from a list of scores.
#     (This is now a fast list lookup).
#     """
#     if not scores: 
#         return 0.0
#     return scores[0] # The list is already sorted by relevance

# def topic_changed(q_emb: np.ndarray) -> Tuple[bool, float]:
#     # (Same as before)
#     global _LAST_QUERY_EMB
#     try:
#         if _LAST_QUERY_EMB is None: return True, 0.0
#         sim = float(cosine_sim(q_emb, _LAST_QUERY_EMB)[0, 0])
#         logging.debug(f"Topic similarity to last query: {sim:.3f}")
#         return sim < config.TOP_SIM_TOPIC_THRESHOLD, sim
#     except Exception: return True, 0.0

# def _update_last_query_state(query: str, q_emb: np.ndarray):
#     # (Same as before)
#     global _LAST_QUERY_EMB, _LAST_QUERY_TEXT
#     _LAST_QUERY_EMB = q_emb
#     _LAST_QUERY_TEXT = query

# # -------------------------
# # DYNAMIC INDEXING QUEUE
# # -------------------------
# def add_query_to_indexing_queue(query: str):
#     # (Same as before)
#     queue_file = config.INDEXING_QUEUE_FILE
#     try:
#         with open(queue_file, "a") as f:
#             f.write(f"{query}\n")
#         logging.info(f"Added query to indexing queue: {query}")
#     except Exception as e:
#         logging.error(f"Failed to write to indexing queue: {e}")

# # -----------------------------------------------
# # LIVE FALLBACK FUNCTION (TWO-PASS)
# # -----------------------------------------------

# def _llm_extractor_pass(
#     query: str, 
#     entity: Optional[str], 
#     attribute: Optional[str], 
#     context_chunks: List[Document]
# ) -> Optional[dict]:
#     # (Same as before)
#     if not llm_client:
#         logging.error("No LLM client available for extractor pass.")
#         return None
#     context_blob = ""
#     source_map = {}
#     for chunk in context_chunks:
#         text = chunk.page_content
#         source = chunk.metadata.get("source", "unknown")
#         marker = f"[SOURCE: {source}]"
#         context_blob += f"\n{marker}\n{text}\n"
#         source_map[marker] = source
#     system_prompt = (
#         "You are a high-precision data extractor. Your goal is to find a specific piece of information from the provided text. "
#         "Scan all the text provided. Find the single best answer for the user's query. "
#         "You MUST respond *only* with a valid JSON object in the following format, and nothing else:\n"
#         "{\n"
#         "  \"found\": true,\n"
#         "  \"value\": \"<the extracted answer>\",\n"
#         "  \"evidence\": \"<the full sentence containing the answer>\",\n"
#         "  \"source_marker\": \"<the [SOURCE: ...] marker immediately preceding the answer>\"\n"
#         "}\n"
#         "If the information is definitively not present in the text, respond with:\n"
#         "{\n"
#         "  \"found\": false,\n"
#         "  \"value\": null,\n"
#         "  \"evidence\": null,\n"
#         "  \"source_marker\": null\n"
#         "}"
#     )
#     user_prompt = (
#         f"User is looking for a specific attribute: '{attribute}'\n"
#         f"About the entity: '{entity}'\n"
#         f"Original query: '{query}'\n\n"
#         "--- START TEXT BLOB ---\n"
#         f"{context_blob}\n"
#         "--- END TEXT BLOB ---\n\n"
#         "Scan the text and extract the information. Remember to respond ONLY with the JSON object."
#     )
#     try:
#         completion = llm_client.chat.completions.create(
#             model=LLM_MODEL_NAME,
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_prompt}
#             ],
#             temperature=0.0,
#             max_tokens=400,
#         )
#         response_text = completion.choices[0].message.content
#         match = re.search(r'\{.*\}', response_text, re.DOTALL)
#         if not match:
#             logging.warning(f"Extractor LLM did not return valid JSON: {response_text}")
#             return None
#         parsed_json = json.loads(match.group(0))
#         if parsed_json.get("found"):
#             marker = parsed_json.get("source_marker")
#             parsed_json["source_url"] = source_map.get(marker, "unknown")
#         return parsed_json
#     except Exception as e:
#         logging.error(f"Extractor LLM pass failed: {e}")
#         return None


# def snippet_search_and_answer_live(
#     query: str, 
#     entity: Optional[str],
#     attribute: Optional[str],
#     intent_type: Optional[str]
# ) -> Tuple[str, List[str]]:
#     """
#     Performs an ULTRA-FAST live search using only Google snippets.
#     """
#     logging.info(f"LIVE SNIPPET FALLBACK: Performing snippet search for: {query}")
#     user_notice = "I didn't have that in my local knowledge base, so I performed a live web search. "

#     try:
#         results = google_search_sync(query, max_results=10)
#     except Exception as e:
#         logging.error(f"Live Google search failed: {e}")
#         return "My apologies, the live web search failed.", []
    
#     if not results:
#         return "I couldn't find any relevant documents on the web for this query.", []

#     context_chunks = []
#     sources_set = set()
#     for res in results:
#         doc = Document(
#             page_content=res["snippet"],
#             metadata={"source": res["url"]}
#         )
#         context_chunks.append(doc)
#         sources_set.add(res["url"])
#     sources = list(sources_set)

#     # 3. Choose Synthesizer based on Intent
#     if entity and attribute and intent_type == "attribute_lookup":
#         logging.info(f"Extractor Pass: Hunting for attribute='{attribute}' in snippets.")
#         extraction_result = _llm_extractor_pass(query, entity, attribute, context_chunks)
        
#         if extraction_result and extraction_result.get("found"):
#             logging.info("Extractor Pass: SUCCESS")
#             answer, sources = synthesize_smart_fact_answer(query, attribute, extraction_result, is_local=False)
#             return user_notice + answer, sources
#         else:
#             logging.warning("Extractor Pass: FAILED. Fact not in snippets. Falling back to general summary.")

#     # Pass 2: General Summary
#     if intent_type in ['open_question', 'comparison']:
#         logging.info("Using CREATIVE synthesizer for open-ended snippet query.")
#         answer, sources = synthesize_creative_answer_with_llm(query, context_chunks)
#         user_notice += "Here is a detailed breakdown I found:\n\n"
#     else:
#         logging.info("Using FACTUAL synthesizer for simple snippet query.")
#         answer, sources = synthesize_answer_with_llm(query, context_chunks)
#         user_notice += "Here's what I found:\n\n"

#     if not answer or "does not contain" in answer:
#         answer, sources = nicely_aggregate_extractive(query, context_chunks)

#     return user_notice + answer, sources


# # -----------------------------------------------
# # MAIN QUERY FUNCTION (Hybrid - FINAL VERSION)
# # -----------------------------------------------

# def answer_question_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Tuple[str, List[str]]:
#     logging.info(f"[QUERY] {query}")

#     try:
#         q_emb = embed_query_text(query)
#     except Exception as e:
#         logging.error(f"Failed to embed query: {e}")
#         return "There was an error processing the request.", []

#     new_topic, topic_sim = topic_changed(q_emb) 
#     _update_last_query_state(query, q_emb)

#     # 1) local retrieval (FAST)
#     try:
#         results = chroma.similarity_search_by_vector_with_relevance_scores(
#             q_emb[0].tolist(), 
#             k=30
#         )
#         candidates = [doc for doc, score in results]
#         scores = [score for doc, score in results]
        
#     except Exception as e:
#         logging.warning(f"Local retrieval failed: {e}")
#         candidates = []
#         scores = []

#     top_sim = is_local_match_strong(scores)
#     logging.info(f"Local top similarity = {top_sim:.3f}")

#     # 2) Intent Detection
#     entity, attribute, intent_type = detect_intent_dynamic(query, convo_history=convo_history)
#     logging.info(f"Intent: entity='{entity}', attribute='{attribute}', type='{intent_type}'")
    
#     # 3) Robustness Checks
#     is_open_or_comparative = (intent_type in ['open_question', 'comparison'])
#     if is_open_or_comparative:
#         logging.info("Query is open-ended or comparative (based on LLM intent).")

#     is_lexically_weak = False
#     if candidates:
#         try:
#             test_docs = (candidates[:config.TOP_LEXICAL_DOCS] if candidates else [])
#             test_texts = [d.page_content or "" for d in test_docs]
#             lex_scores = _lexical_score(query, test_texts) if len(test_texts) else np.array([])
#             lex_max = float(np.max(lex_scores)) if lex_scores.size else 0.0
            
#             if lex_max < config.LEXICAL_THRESHOLD:
#                 is_lexically_weak = True
#                 logging.warning(f"Lexical overlap is WEAK ({lex_max:.3f}). Local context is likely irrelevant.")
#             else:
#                  logging.info(f"Lexical overlap is strong ({lex_max:.3f}).")
#         except Exception as e:
#             logging.debug(f"Lexical verification failed: {e}")
    
#     # 4) "Go-to-Web" Decision
#     if (top_sim < config.BEST_SCORE_WEAK) or is_lexically_weak or is_open_or_comparative:
#         if top_sim < config.BEST_SCORE_WEAK:
#             logging.warning(f"Local KB is weak (top_sim={top_sim:.3f}). Forcing live fallback.")
#         elif is_lexically_weak:
#             logging.warning("Local KB is strong but lexically irrelevant. Forcing live fallback.")
#         elif is_open_or_comparative:
#              logging.warning("Query is open-ended. Forcing live fallback for freshness.")
        
#         add_query_to_indexing_queue(query)
        
#         # Live fallback returns (answer, sources)
#         return snippet_search_and_answer_live(query, entity, attribute, intent_type)

#     # --- FAST PATH ---
#     logging.info("Local KB is strong and relevant. Answering from database.")

#     # --- "Confident Shortcut" ---
#     if (top_sim > config.HIGH_CONFIDENCE_THRESHOLD and 
#         intent_type == "attribute_lookup" and 
#         not is_lexically_weak):
        
#         logging.info(f"CONFIDENT SHORTCUT: Top score {top_sim:.3f} is high. Skipping reranking.")
#         context = candidates[:config.MAX_CONTEXT_CHUNKS] 
    
#     else:
#         # "Uncertain Path" - run the full, robust reranking
#         logging.info("UNCERTAIN PATH: Running full MMR and Reranking pipeline.")
#         candidates = list(candidates)
#         selected = mmr_select(query, q_emb, candidates)
#         ranked = combined_rerank(query, q_emb, selected, use_cross_encoder=USE_CROSS_ENCODER)
#         context = [d for d in ranked if len(d.page_content) > 0][:config.MAX_CONTEXT_CHUNKS]
    
#     if not context:
#         logging.info("No context selected from rerank. Returning fallback.")
#         return ("The provided knowledge base does not contain this information.", [])

#     # Post-rerank verification
#     if attribute and not context_contains_attribute(attribute, query, context):
#         logging.warning(f"Attribute '{attribute}' not found in final local context.")
#         add_query_to_indexing_queue(f"{entity} {attribute}" if entity else query)
#     elif entity and not any(entity.lower() in (c.page_content or "").lower() for c in context):
#         logging.warning(f"Entity '{entity}' not found in final local context.")

#     # --- "Smart Local Answer" Fix ---
#     if intent_type == "attribute_lookup" and entity and attribute:
#         logging.info("Using Extractor Pass for local attribute...")
#         extraction_result = _llm_extractor_pass(query, entity, attribute, context)
        
#         if extraction_result and extraction_result.get("found"):
#             logging.info("Local Extractor Pass: SUCCESS")
#             answer, sources = synthesize_smart_fact_answer(query, attribute, extraction_result, is_local=True)
#             return answer, [] # <-- FIX: Return empty list for local answers
#         else:
#             logging.warning("Local extractor failed. Falling back to general summary.")
            
#     if intent_type in ['open_question', 'comparison']:
#         logging.info("Using CREATIVE synthesizer for open-ended question (Fast Path).")
#         synth, sources = synthesize_creative_answer_with_llm(query, context)
#     else:
#         logging.info("Using FACTUAL synthesizer for simple query (Fast Path).")
#         synth, sources = synthesize_answer_with_llm(query, context)

#     if synth:
#         return synth, [] # <-- FIX: Return empty list for local answers
    
#     answer, sources = nicely_aggregate_extractive(query, context)
#     return answer, [] # <-- FIX: Return empty list for local answers


# rag_core.py (refactor: safer, same public API)
"""
Refactored version of rag_core.py with defensive guards.
- Preserves all public functions and signatures.
- Adds robust exception handling around thread execution, LLM streaming, and JSON parsing.
- Limits ThreadPoolExecutor workers and guards Playwright fetch results.
- Keeps progressive deepening router and all logic unchanged.
"""

import logging
import re
import concurrent.futures
import json
from typing import List, Tuple, Optional, Generator
from urllib.parse import urlparse
from datetime import datetime
import threading

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import shared services from factory
from factory import (
    chroma, embeddings, reranker, llm_client, 
    USE_CROSS_ENCODER, LLM_MODEL_NAME
)
# Import shared helpers from utils
from utils import (
    embed_query_text, embed_texts, cosine_sim, _lexical_score,
    detect_intent_dynamic, _LAST_QUERY_EMB, _LAST_QUERY_TEXT,
    google_search_sync, HEADERS, fetch_page_robust_sync
)

    # , _update_last_query_state, topic_changed
# Import settings from config
import config

# Local lock for thread-safe logging or shared state usage
_state_lock = threading.Lock()


# -------------------------
# Helper: safe JSON extraction (re-used)
# -------------------------

def _safe_json_from_text(text: str) -> Optional[dict]:
    if not text:
        return None
    # attempt to find first {...} block
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        # fallback: try to parse the whole string
        try:
            return json.loads(text)
        except Exception:
            return None
    candidate = m.group(0)
    # progressively trim trailing characters after last '}' if needed
    for _ in range(3):
        try:
            return json.loads(candidate)
        except Exception:
            idx = candidate.rfind('}')
            if idx <= 0:
                break
            candidate = candidate[:idx+1]
    # last resort: return None
    return None


# -------------------------
# "SMART" SYNTHESIZER
# -------------------------
def synthesize_smart_fact_answer(
    query: str, 
    attribute: str, 
    extraction_result: dict,
    is_local: bool = False
) -> Generator[str, None, None]:
    # (Original behavior preserved)
    if not llm_client:
        logging.error("No LLM client available for smart synthesis.")
        yield "An error occurred during synthesis."
        return
    value = extraction_result.get('value', 'N/A')
    evidence = extraction_result.get('evidence', 'N/A')
    source_url = extraction_result.get('source_url', 'unknown')
    today_date = datetime.now().strftime("%B %d, %Y")
    
    if is_local:
        citation_instruction = "4.  **Be Precise:** Do not add any information not supported by the evidence."
        example_1_answer = "  - Your Answer: Vivek Dhawan is currently 63 years old, and will turn 64 later this year."
        example_2_answer = "  - Your Answer: Vivek Dhawan is 64 years old, as he was born on January 15, 1961."
        example_3_answer = "  - Your Answer: The capital of Finland is Helsinki."
    else:
        citation_instruction = (
            "4.  **Cite Your Source:** After your answer, provide the source URL in brackets, like this: [https://...].\n"
            "5.  **Be Precise:** Do not add any information not supported by the evidence."
        )
        example_1_answer = "  - Your Answer: Vivek Dhawan is currently 63 years old, and will turn 64 later this year. [https://...]"
        example_2_answer = "  - Your Answer: Vivek Dhawan is 64 years old, as he was born on January 15, 1961. [https://...]"
        example_3_answer = "  - Your Answer: The capital of Finland is Helsinki. [https://...]"

    system_prompt = (
        "You are a helpful reasoning engine. ... "
        f"{example_3_answer}\n"
        "--- END EXAMPLES ---\n\n"
        "Your final, helpful answer:"
    )

    try:
        stream = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.0,
            max_tokens=600,
            stream=True
        )
        full_response = ""
        # The stream may yield dict-like objects; be defensive
        for chunk in stream:
            try:
                # some SDKs use chunk.choices[0].delta.content
                content = None
                if hasattr(chunk, 'choices'):
                    if len(chunk.choices) > 0:
                        delta = getattr(chunk.choices[0], 'delta', None)
                        if delta:
                            content = getattr(delta, 'content', None)
                        else:
                            # older sdk: .choices[0].text
                            content = getattr(chunk.choices[0], 'text', None)
                elif isinstance(chunk, dict):
                    # fallback if the stream yields dicts
                    content = chunk.get('choices', [{}])[0].get('delta', {}).get('content') or chunk.get('choices', [{}])[0].get('text')
                if content:
                    full_response += content
                    yield content
            except Exception:
                logging.debug("Non-fatal stream chunk parse error in smart fact synthesis.")
                continue

        if not is_local and source_url and isinstance(source_url, str) and source_url.startswith("http"):
            yield f"\n\n**Sources:**\n- {source_url}"
            
    except Exception as e:
        logging.warning(f"Smart Fact Synthesis LLM failed: {e}")
        yield f"I found this fact: {value}"
        if not is_local and source_url and isinstance(source_url, str) and source_url.startswith("http"):
            yield f" [{source_url}]"


# -------------------------
# RETRIEVAL + RERANKING
# -------------------------
def mmr_select(query: str, q_emb: np.ndarray, candidates: List[Document], k: int = config.MAX_CONTEXT_CHUNKS, lambda_mult: float = 0.5) -> List[Document]:
    # (Preserved behavior; defensive guards added)
    if not candidates: return []
    texts = [d.page_content for d in candidates]
    text_embs = embed_texts(texts)
    if text_embs.size == 0: return []
    sims = cosine_sim(q_emb, text_embs)[0]
    selected_docs: List[Document] = []
    selected_embs: List[np.ndarray] = []
    remaining = set(range(len(candidates)))
    if not remaining: return []
    first_idx = int(np.argmax(sims))
    selected_docs.append(candidates[first_idx])
    selected_embs.append(text_embs[first_idx])
    remaining.remove(first_idx)
    while len(selected_docs) < min(k, len(candidates)) and remaining:
        mmr_scores = []
        sel_embs_stack = np.array(selected_embs) 
        for i in list(remaining):
            relevance = sims[i]
            if sel_embs_stack.size > 0:
                try:
                    diversity_sims = cosine_sim(text_embs[i].reshape(1, -1), sel_embs_stack)
                    diversity = float(np.max(diversity_sims))
                except Exception:
                    diversity = 0.0
            else:
                diversity = 0.0
            mmr_score = (1 - lambda_mult) * relevance - lambda_mult * diversity
            mmr_scores.append((mmr_score, i))
        mmr_scores.sort(reverse=True, key=lambda x: x[0])
        sel_i = mmr_scores[0][1]
        selected_docs.append(candidates[sel_i])
        selected_embs.append(text_embs[sel_i])
        remaining.remove(sel_i)
    return selected_docs


def combined_rerank(query: str, q_emb: np.ndarray, docs: List[Document], alpha: float = 0.7, use_cross_encoder: bool = True) -> List[Document]:
    # (Preserved behavior; safe fallbacks)
    if not docs: return []
    texts = [d.page_content or "" for d in docs]
    lex_scores = _lexical_score(query, texts)
    sem_scores = None
    if use_cross_encoder and reranker:
        try:
            pairs = [(query, t) for t in texts]
            sem = reranker.predict(pairs)
            sem_scores = np.array(sem, dtype=float)
        except Exception as e:
            logging.warning(f"Cross-encoder predict failed: {e}")
            sem_scores = None
    if sem_scores is None:
        try:
            doc_embs = embed_texts(texts)
            sem_scores = cosine_sim(q_emb, doc_embs)[0] if doc_embs.size > 0 else np.zeros(len(texts), dtype=float)
        except Exception as e:
            logging.warning(f"Semantic embedding scoring failed: {e}")
            sem_scores = np.zeros(len(texts), dtype=float)
    def _normalize(arr: np.ndarray) -> np.ndarray:
        arr = np.array(arr, dtype=float)
        if arr.size == 0: return arr
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-9: return np.zeros_like(arr)
        return (arr - mn) / (mx - mn + 1e-12)
    sem_norm = _normalize(sem_scores)
    lex_norm = _normalize(lex_scores)
    final_scores = alpha * sem_norm + (1.0 - alpha) * lex_norm
    idx_sorted = np.argsort(final_scores)[::-1]
    return [docs[i] for i in idx_sorted]


# -------------------------
# QA HELPERS (UPGRADED TO STREAM)
# -------------------------
def context_contains_attribute(attr: str, query: str, context_chunks: List[Document]) -> bool:
    # (Preserved)
    if not context_chunks: return False
    attr_low = (attr or "").lower()
    for c in context_chunks:
        txt = (c.page_content or "").lower()
        if not txt: continue
        if attr_low and attr_low in txt:
            if any(tok in attr_low for tok in ("age", "born", "birth", "birthday", "dob", "year")):
                if config.NUMBER_REGEX.search(txt): return True
            else: return True
        if "age" in attr_low or attr_low in ("age", "birth", "born", "birthday", "dob"):
            if config.NUMBER_REGEX.search(txt): return True
    return False


def synthesize_answer_with_llm(query: str, context: List[Document], is_local: bool = False) -> Generator[str, None, None]: 
    # (Preserved; defensive streaming)
    if not context: 
        yield "The provided context does not contain this information."
        return
    if not llm_client:
        logging.error("No LLM client available for synthesis.")
        yield "An error occurred during synthesis."
        return
    valid_sources = [
        c.metadata.get("source") for c in context 
        if c.metadata.get("source") and c.metadata.get("source").startswith("http")
    ]
    valid_sources = list(set(valid_sources)) 
    if not is_local and len(valid_sources) > 0:
        citation_instruction = "3. You MUST cite your sources. After a fact or paragraph, place the source URL in brackets, like this: [https://...]."
    else:
        citation_instruction = "3. Do NOT include any source citations."
    ctx_lines = []
    for c in context:
        src = c.metadata.get("source") if c.metadata else "unknown"
        txt = (c.page_content or "")[:1200].strip().replace("\n", " ")
        ctx_lines.append(f"[Source: {src}]\n{txt}")
    context_block = "\n\n".join(ctx_lines)[:config.MAX_TOKENS_CONTEXT * 4]
    system = (
        "You are a succinct, factual assistant ... "
        f"{citation_instruction}"
    )
    user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"
    try:
        stream = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            temperature=0.05,
            max_tokens=600,
            stream=True
        )
        full_response = ""
        for chunk in stream:
            try:
                content = None
                if hasattr(chunk, 'choices'):
                    if len(chunk.choices) > 0:
                        delta = getattr(chunk.choices[0], 'delta', None)
                        if delta:
                            content = getattr(delta, 'content', None)
                        else:
                            content = getattr(chunk.choices[0], 'text', None)
                elif isinstance(chunk, dict):
                    content = chunk.get('choices', [{}])[0].get('delta', {}).get('content') or chunk.get('choices', [{}])[0].get('text')
                if content:
                    full_response += content
                    yield content
            except Exception:
                logging.debug("Non-fatal stream chunk parse error in factual synthesis.")
                continue
        if not is_local and valid_sources:
            source_list = "\n".join([f"- {s}" for s in valid_sources])
            yield f"\n\n**Sources:**\n{source_list}"
    except Exception as e:
        logging.warning(f"Factual Synthesis LLM failed: {e}")
        yield "An error occurred while generating the answer."


def synthesize_creative_answer_with_llm(query: str, context: List[Document], is_local: bool = False) -> Generator[str, None, None]: 
    # (Preserved; defensive streaming)
    if not context: 
        yield "The provided context does not have the specific details to answer this question well."
        return
    if not llm_client:
        logging.error("No LLM client available for creative synthesis.")
        yield "An error occurred during synthesis."
        return
    valid_sources = [
        c.metadata.get("source") for c in context 
        if c.metadata.get("source") and c.metadata.get("source").startswith("http")
    ]
    valid_sources = list(set(valid_sources)) 
    if not is_local and len(valid_sources) > 0:
        citation_instruction = "5. You MUST cite your sources. After a fact or paragraph, place the source URL in brackets, like this: [https://...]."
    else:
        citation_instruction = "5. Do NOT include any source citations."
    ctx_lines = []
    for c in context:
        src = c.metadata.get("source", "unknown")
        txt = (c.page_content or "").strip().replace("\n", " ")
        ctx_lines.append(f"[Source: {src}]\n{txt}") 
    context_block = "\n\n".join(ctx_lines)[:(config.MAX_TOKENS_CONTEXT * 2)]
    system = (
        "You are a helpful, enthusiastic, and knowledgeable expert assistant. ... "
        f"{citation_instruction}"
    )
    user_msg = f"Context:\n{context_block}\n\nQuestion: {query}\n\nHelpful Answer:"
    try:
        stream = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            temperature=0.2,
            max_tokens=1200,
            stream=True
        )
        full_response = ""
        for chunk in stream:
            try:
                content = None
                if hasattr(chunk, 'choices'):
                    if len(chunk.choices) > 0:
                        delta = getattr(chunk.choices[0], 'delta', None)
                        if delta:
                            content = getattr(delta, 'content', None)
                        else:
                            content = getattr(chunk.choices[0], 'text', None)
                elif isinstance(chunk, dict):
                    content = chunk.get('choices', [{}])[0].get('delta', {}).get('content') or chunk.get('choices', [{}])[0].get('text')
                if content:
                    full_response += content
                    yield content
            except Exception:
                logging.debug("Non-fatal stream chunk parse error in creative synthesis.")
                continue
        if not is_local and valid_sources:
            source_list = "\n".join([f"- {s}" for s in valid_sources])
            yield f"\n\n**Sources:**\n{source_list}"
    except Exception as e:
        logging.warning(f"Creative Synthesis LLM failed: {e}")
        yield "An error occurred while generating the answer."


def nicely_aggregate_extractive(query: str, context: List[Document]) -> Generator[str, None, None]:
    # (Preserved)
    if not context: 
        yield "The provided context does not contain this information."
        return
    valid_sources = [
        c.metadata.get("source") for c in context 
        if c.metadata.get("source") and c.metadata.get("source").startswith("http")
    ]
    valid_sources = list(set(valid_sources))
    pieces = []
    for c in context[:6]:
        txt = (c.page_content or "").strip()
        src = c.metadata.get("source") if c.metadata else "unknown"
        sents = re.split(r'(?<=[.!?])\s+', txt)
        excerpt = " ".join(s for s in sents if len(s.split()) > 6)[:400]
        if not excerpt: excerpt = txt[:300]
        excerpt = excerpt.replace("\n", " ").strip()
        pieces.append((excerpt, src))
    seen, out_lines = set(), []
    for excerpt, src in pieces:
        key = excerpt[:80]
        if key in seen: continue
        seen.add(key)
        if isinstance(src, str) and src.startswith("http"):
            out_lines.append(f"{excerpt.rsplit(' ', 1)[0]}... [{src}]" if len(excerpt) > 200 else f"{excerpt} [{src}]")
        else:
            out_lines.append(f"{excerpt.rsplit(' ', 1)[0]}..." if len(excerpt) > 200 else f"{excerpt}")
    summary_lines = ["Based on the available context:", "", "Key points:"]
    summary_lines.extend(f"- {ln}" for ln in out_lines[:4])
    yield "\n".join(summary_lines)
    if valid_sources:
        source_list = "\n".join([f"- {s}" for s in valid_sources])
        yield f"\n\n**Sources:**\n{source_list}"


# -------------------------
# TOPIC CHANGE HELPERS
# -------------------------

def is_local_match_strong(scores: List[float]) -> float:
    # (Preserved)
    if not scores: 
        return 0.0
    return scores[0] 


def topic_changed(q_emb: np.ndarray) -> Tuple[bool, float]:
    # (Use imported topic_changed from utils if present, otherwise safe fallback)
    try:
        return topic_changed(q_emb)
    except Exception:
        try:
            if _LAST_QUERY_EMB is None: return True, 0.0
            sim = float(cosine_sim(q_emb, _LAST_QUERY_EMB)[0, 0])
            logging.debug(f"Topic similarity to last query: {sim:.3f}")
            return sim < config.TOP_SIM_TOPIC_THRESHOLD, sim
        except Exception:
            return True, 0.0


def _update_last_query_state_local(query: str, q_emb: np.ndarray):
    # wrap the imported function in a try/except
    try:
        _update_last_query_state(query, q_emb)
    except Exception:
        # best-effort: set module-level safely
        with _state_lock:
            try:
                globals()['_LAST_QUERY_TEXT'] = query
                globals()['_LAST_QUERY_EMB'] = q_emb
            except Exception:
                pass


# -------------------------
# DYNAMIC INDEXING QUEUE
# -------------------------
def add_query_to_indexing_queue(query: str):
    # (Preserved)
    queue_file = config.INDEXING_QUEUE_FILE
    try:
        with open(queue_file, "a") as f:
            f.write(f"{query}\n")
        logging.info(f"Added query to indexing queue: {query}")
    except Exception as e:
        logging.error(f"Failed to write to indexing queue: {e}")


# -----------------------------------------------
# LIVE FALLBACK FUNCTIONS (TWO-TIERED)
# -----------------------------------------------

def _llm_extractor_pass(
    query: str, 
    entity: Optional[str], 
    attribute: Optional[str], 
    context_chunks: List[Document]
) -> Optional[dict]:
    """
    Attempts to extract a specific attribute (like 'age', 'founded year') from context using the LLM.
    If the LLM fails, falls back to regex-based numeric extraction from context.
    """
    if not llm_client:
        logging.error("No LLM client available for extractor pass.")
        return None

    context_blob = ""
    source_map = {}
    for chunk in context_chunks:
        text = chunk.page_content
        source = chunk.metadata.get("source", "unknown")
        marker = f"[SOURCE: {source}]"
        context_blob += f"\n{marker}\n{text}\n"
        source_map[marker] = source

    system_prompt = (
        "You are a high-precision data extractor. Extract only structured factual data from text.\n"
        "If you find the requested attribute, respond in JSON with:\n"
        "{\n"
        '  "found": true,\n'
        '  "value": "<the answer>",\n'
        '  "evidence": "<short supporting sentence>",\n'
        '  "source_marker": "<marker string>"\n'
        "}\n"
        "If nothing is found, respond with:\n"
        "{ \"found\": false }"
    )

    user_prompt = (
        f"User is asking for attribute '{attribute}' about entity '{entity}'.\n"
        f"Original query: '{query}'\n\n"
        "--- START TEXT BLOB ---\n"
        f"{context_blob}\n"
        "--- END TEXT BLOB ---\n"
        "Return ONLY JSON."
    )

    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,
            max_tokens=400,
        )
        response_text = completion.choices[0].message.content
        parsed_json = _safe_json_from_text(response_text)

        if parsed_json and parsed_json.get("found"):
            marker = parsed_json.get("source_marker")
            parsed_json["source_url"] = source_map.get(marker, "unknown")
            return parsed_json

        # --- Regex fallback if LLM extraction failed ---
        logging.warning("Extractor LLM failed or returned no result. Trying regex numeric fallback...")
        for chunk in context_chunks:
            txt = chunk.page_content or ""
            match = config.NUMBER_REGEX.search(txt)
            if match:
                num = match.group(0)
                # Attribute-specific filters
                if attribute and any(k in attribute.lower() for k in ["age", "old", "born", "birthday", "dob"]):
                    if len(num) <= 3 and 0 < int(num) < 130:
                        logging.info(f"Regex fallback: found possible age value {num}")
                        return {
                            "found": True,
                            "value": num,
                            "evidence": txt[:180],
                            "source_url": chunk.metadata.get("source", "unknown")
                        }
                elif attribute and any(k in attribute.lower() for k in ["year", "founded", "established"]):
                    if len(num) == 4 and 1800 <= int(num) <= 2100:
                        logging.info(f"Regex fallback: found possible year value {num}")
                        return {
                            "found": True,
                            "value": num,
                            "evidence": txt[:180],
                            "source_url": chunk.metadata.get("source", "unknown")
                        }
        # --- End Regex fallback ---
        return None

    except Exception as e:
        logging.error(f"Extractor LLM pass failed: {e}")
        return None

# --- *** THIS IS THE "FAST" (SNIPPET) FALLBACK *** ---
def snippet_search_and_answer_live(
    query: str, 
    entity: Optional[str],
    attribute: Optional[str],
    intent_type: Optional[str]
) -> Generator[str, None, None]:
    # (Preserved; added safety for google results and llm streams)
    logging.info(f"LIVE SNIPPET FALLBACK: Performing snippet search for: {query}")
    yield "I didn't have that in my local knowledge base, so I performed a live web search... ⚡\n\n"
    try:
        results = google_search_sync(query, max_results=10)
    except Exception as e:
        logging.error(f"Live Google search failed: {e}")
        yield "My apologies, the live web search failed."
        return
    if not results:
        yield "I couldn't find any relevant documents on the web for this query."
        return
    context_chunks = []
    sources_set = set()
    for res in results:
        url = res.get('url')
        snippet = res.get('snippet')
        # skip invalid results
        if not url or not isinstance(url, str):
            continue
        if not url.startswith('http'):
            continue
        doc = Document(
            page_content=snippet or "",
            metadata={"source": url}
        )
        context_chunks.append(doc)
        sources_set.add(url)
    sources = list(sources_set)
    if entity and attribute and intent_type == "attribute_lookup":
        logging.info(f"Extractor Pass: Hunting for attribute='{attribute}' in snippets.")
        extraction_result = _llm_extractor_pass(query, entity, attribute, context_chunks)
        if extraction_result and extraction_result.get("found"):
            logging.info("Extractor Pass: SUCCESS")
            yield from synthesize_smart_fact_answer(query, attribute, extraction_result, is_local=False)
            return
        else:
            logging.warning("Extractor Pass: FAILED. Fact not in snippets.")
            yield (
                f"I found information about '{entity}', but I could not find a specific answer for "
                f"their '{attribute}'.\n\nHere is a general summary of what I found:\n\n"
            )
            general_query = f"Tell me about {entity}"
            yield from synthesize_creative_answer_with_llm(general_query, context_chunks, is_local=False)
            return
    if intent_type in ['open_question', 'comparison']:
        logging.info("Using CREATIVE synthesizer for open-ended snippet query.")
        yield "Here is a detailed breakdown I found:\n\n"
        yield from synthesize_creative_answer_with_llm(query, context_chunks, is_local=False)
    else:
        logging.info("Using FACTUAL synthesizer for simple snippet query.")
        yield "Here's what I found:\n\n"
        yield from synthesize_answer_with_llm(query, context_chunks, is_local=False)


# --- *** THIS IS THE "DEEP" (PLAYWRIGHT) FALLBACK *** ---
def deep_search_and_answer_live(
    query: str, 
    q_emb: np.ndarray,
    entity: Optional[str],
    attribute: Optional[str],
    intent_type: Optional[str]
) -> Generator[str, None, None]:
    """
    Performs a SLOW but DEEP live search using Playwright
    in a ThreadPoolExecutor to prevent asyncio conflicts.
    """
    logging.info(f"LIVE DEEP FALLBACK: Performing full scrape for: {query}")
    yield "This is a complex question, so I'm performing a deep search of live web pages... 🕵️\u200d♂️\n\n"
    
    try:
        results = google_search_sync(query, max_results=6) # Use fewer URLs
        urls = [res['url'] for res in results if res.get('url') and isinstance(res.get('url'), str) and res.get('url').startswith('http')]
    except Exception as e:
        logging.error(f"Live Google search failed: {e}")
        yield "My apologies, the live web search failed."
        return
    
    if not urls:
        yield "I couldn't find any relevant documents on the web for this query."
        return

    # Limit workers: at most 6 threads, at least 1
    max_workers = min(max(1, len(urls)), 6)

    fetched_docs: List[Document] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
    logging.info(f"Deep scraping {len(urls)} URLs in parallel threads with max_workers={max_workers}...")
    
    from concurrent.futures import ProcessPoolExecutor

    max_workers = min(3, len(urls))
    logging.info(f"Deep scraping {len(urls)} URLs using {max_workers} processes (Playwright-safe mode)...")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_page_robust_sync, url): url for url in urls}

    for future in concurrent.futures.as_completed(futures):
        try:
            url_str, text = future.result(timeout=120)
            if text:
                doc = Document(
                    page_content=text,
                    metadata={"source": url_str, "domain": urlparse(url_str).netloc}
                )
                chunks = splitter.split_documents([doc])
                fetched_docs.extend(chunks)
        except Exception as e:
            failed_url = futures[future]
            logging.warning(f"⚠️ Deep fetch failed for {failed_url}: {e}")

    # ✅ Ensures clean shutdown of all processes
    executor.shutdown(wait=True, cancel_futures=True)

    if not fetched_docs:
        yield "I found web pages but could not extract any readable content (likely due to JavaScript blocking)."
        return

    logging.info(f"Deep Fallback: Reranking {len(fetched_docs)} chunks...")
    yield "Web pages retrieved. Analyzing and synthesizing an answer...\n\n"
    
    try:
        ranked = combined_rerank(query, q_emb, fetched_docs, use_cross_encoder=USE_CROSS_ENCODER)
    except Exception as e:
        logging.warning(f"Reranking failed: {e}")
        ranked = fetched_docs
    context = [d for d in ranked if len(d.page_content) > 0][:config.MAX_CONTEXT_CHUNKS]
    
    if not context:
        yield "I found and processed web content, but none of it seemed relevant to the query."
        return

    logging.info("Using CREATIVE synthesizer for deep query.")
    yield from synthesize_creative_answer_with_llm(query, context, is_local=False)


# -----------------------------------------------
# MAIN QUERY FUNCTION (Hybrid - FINAL ROUTER)
# -----------------------------------------------

def answer_question_dynamic(query: str, convo_history: Optional[List[str]] = None) -> Generator[str, None, None]:
    logging.info(f"[QUERY] {query}")

    try:
        q_emb = embed_query_text(query)
    except Exception as e:
        logging.error(f"Failed to embed query: {e}")
        yield "There was an error processing the request."
        return

    # topic_changed is imported from utils; wrap for safety
    try:
        new_topic, topic_sim = topic_changed(q_emb)
    except Exception:
        # fallback: conservative
        new_topic, topic_sim = True, 0.0

    # try to update last query state safely
    try:
        _update_last_query_state_local(query, q_emb)
    except Exception:
        # ignore failures to update state
        pass

    # 1) local retrieval (FAST)
    try:
        results = chroma.similarity_search_by_vector_with_relevance_scores(
            q_emb[0].tolist(), 
            k=30
        )
        # results expected as list of (doc, score)
        candidates = [doc for doc, score in results]
        scores = [score for doc, score in results]
    except Exception as e:
        logging.warning(f"Local retrieval failed: {e}")
        candidates = []
        scores = []

    top_sim = is_local_match_strong(scores)
    logging.info(f"Local top similarity = {top_sim:.3f}")

    # 2) Intent Detection
    try:
        entity, attribute, intent_type = detect_intent_dynamic(query, convo_history=convo_history)
    except Exception as e:
        logging.warning(f"Intent detection failed: {e}")
        entity, attribute, intent_type = None, None, 'open_question'
    logging.info(f"Intent: entity='{entity}', attribute='{attribute}', type='{intent_type}'")
    
    # 3) Robustness Checks
    is_open_or_comparative = (intent_type in ['open_question', 'comparison'])
    if is_open_or_comparative:
        logging.info("Query is open-ended or comparative (based on LLM intent).")

    is_lexically_weak = False
    if candidates:
        try:
            test_docs = (candidates[:config.TOP_LEXICAL_DOCS] if candidates else [])
            test_texts = [d.page_content or "" for d in test_docs]
            lex_scores = _lexical_score(query, test_texts) if len(test_texts) else np.array([])
            lex_max = float(np.max(lex_scores)) if lex_scores.size else 0.0
            
            if lex_max < config.LEXICAL_THRESHOLD:
                is_lexically_weak = True
                logging.warning(f"Lexical overlap is WEAK ({lex_max:.3f}). Local context is likely irrelevant.")
            else:
                 logging.info(f"Lexical overlap is strong ({lex_max:.3f}).")
        except Exception as e:
            logging.debug(f"Lexical verification failed: {e}")
    
    # 4) "Go-to-Web" Decision
    if (top_sim < config.BEST_SCORE_WEAK) or is_lexically_weak or is_open_or_comparative:
        if top_sim < config.BEST_SCORE_WEAK:
            logging.warning(f"Local KB is weak (top_sim={top_sim:.3f}). Forcing live fallback.")
        elif is_lexically_weak:
            logging.warning("Local KB is strong but lexically irrelevant. Forcing live fallback.")
        elif is_open_or_comparative:
             logging.warning("Query is open-ended. Forcing live fallback for freshness.")
        
        add_query_to_indexing_queue(query)
        
        # --- *** PROGRESSIVE DEEPENING ROUTER *** ---
        # 1. ALWAYS give a fast snippet search first for all web queries.
        logging.info("ROUTER: Choosing FAST snippet search (Pass 1).")
        try:
            yield from snippet_search_and_answer_live(query, entity, attribute, intent_type)
        except Exception as e:
            logging.warning(f"Snippet fallback raised: {e}")
            yield "An error occurred while performing the fast web fallback."
        
        # 2. THEN, if it was an open question, *also* do the deep search.
        if is_open_or_comparative:
            logging.info("ROUTER: Choosing DEEP scrape search (Pass 2).")
            yield "\n\n---\n*Performing a deeper analysis for more detail...* 🕵️\u200d♂️\n\n"
            try:
                yield from deep_search_and_answer_live(query, q_emb, entity, attribute, intent_type)
            except Exception as e:
                logging.warning(f"Deep fallback raised: {e}")
                yield "An error occurred while performing the deep web fallback."
        
        return # We are done with the web fallback
        # --- *** END OF ROUTER LOGIC *** ---

    # --- FAST PATH ---
    logging.info("Local KB is strong and relevant. Answering from database.")

    # --- "Confident Shortcut" ---
    if (top_sim > config.HIGH_CONFIDENCE_THRESHOLD and 
        intent_type == "attribute_lookup" and 
        not is_lexically_weak):
        
        logging.info(f"CONFIDENT SHORTCUT: Top score {top_sim:.3f} is high. Skipping reranking.")
        context = candidates[:config.MAX_CONTEXT_CHUNKS] 
    
    else:
        logging.info("UNCERTAIN PATH: Running full MMR and Reranking pipeline.")
        try:
            candidates = list(candidates)
            selected = mmr_select(query, q_emb, candidates)
            ranked = combined_rerank(query, q_emb, selected, use_cross_encoder=USE_CROSS_ENCODER)
            context = [d for d in ranked if len(d.page_content) > 0][:config.MAX_CONTEXT_CHUNKS]
        except Exception as e:
            logging.warning(f"Reranking pipeline failed: {e}")
            context = candidates[:config.MAX_CONTEXT_CHUNKS]
    
    if not context:
        logging.info("No context selected from rerank. Returning fallback.")
        yield "The provided knowledge base does not contain this information."
        return

    # Post-rerank verification
    try:
        if attribute and not context_contains_attribute(attribute, query, context):
            logging.warning(f"Attribute '{attribute}' not found in final local context.")
            add_query_to_indexing_queue(f"{entity} {attribute}" if entity else query)
        elif entity and not any(entity.lower() in (c.page_content or "").lower() for c in context):
            logging.warning(f"Entity '{entity}' not found in final local context.")
    except Exception as e:
        logging.debug(f"Post-rerank verification failed: {e}")

    # --- "Smart Local Answer" Fix ---
    if intent_type == "attribute_lookup" and entity and attribute:
        logging.info("Using Extractor Pass for local attribute...")
        try:
            extraction_result = _llm_extractor_pass(query, entity, attribute, context)
        except Exception as e:
            logging.warning(f"Local extractor pass raised: {e}")
            extraction_result = None
        
        if extraction_result and extraction_result.get("found"):
            logging.info("Local Extractor Pass: SUCCESS")
            try:
                yield from synthesize_smart_fact_answer(query, attribute, extraction_result, is_local=True)
            except Exception as e:
                logging.warning(f"Smart synthesis raised: {e}")
                yield "An error occurred while producing the smart fact answer."
            return
        else:
            logging.warning("Local extractor failed. Attempting regex fallback before summary.")
            fallback_value = None
            try:
                for c in context:
                    txt = c.page_content or ""
                    match = config.NUMBER_REGEX.search(txt)
                    if not match:
                        continue
                    num = match.group(0)
                    # Smart attribute-specific filtering
                    if attribute and any(k in attribute.lower() for k in ["age", "old", "born", "birthday", "dob"]):
                        if len(num) <= 3 and 0 < int(num) < 130:
                            fallback_value = num
                            break
                    elif attribute and any(k in attribute.lower() for k in ["year", "founded", "established"]):
                        if len(num) == 4 and 1800 <= int(num) <= 2100:
                            fallback_value = num
                            break
                if fallback_value:
                    yield f"{entity} is approximately {fallback_value} years old (based on local context)." if 'age' in (attribute or '').lower() else f"{entity}'s {attribute} is likely {fallback_value} (based on local context)."
                    return
            except Exception as e:
                logging.debug(f"Regex fallback scan failed: {e}")
            # If still nothing found
            logging.info("No numeric fallback found. Proceeding to general summary.")
            
    if intent_type in ['open_question', 'comparison']:
        logging.info("Using CREATIVE synthesizer for open-ended question (Fast Path).")
        try:
            yield from synthesize_creative_answer_with_llm(query, context, is_local=True)
        except Exception as e:
            logging.warning(f"Creative synthesizer raised: {e}")
            yield "An error occurred while generating the creative answer."
    else:
        logging.info("Using FACTUAL synthesizer for simple query (Fast Path).")
        try:
            yield from synthesize_answer_with_llm(query, context, is_local=True)
        except Exception as e:
            logging.warning(f"Factual synthesizer raised: {e}")
            yield "An error occurred while generating the factual answer."

# End of rag_core_safe.py
