# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Layout

Every `.py` file in the repo is live. There is no dead or legacy code — the previous
generation (`mega_rag.py`, `mega_rag_old.py`, `app.py`, `app_old.py`, `test_script.py`,
`test_api.py`) was deleted, along with `google_search_output.json`. If you need any of
it, recover from git history rather than reasoning about it: `git log --diff-filter=D --name-only`.

**Dependency order:**
`config.py` + `scoring.py` + `prompts.py` + `cache.py` → `factory.py` → `utils.py` / `knowledge_graph.py` / `feedback.py` → `indexer.py` (offline) + `rag_core.py` (online) → `streamlit_app.py` (UI)

`answer_question_dynamic(query, convo_history, stats=None)` populates the caller's `stats` dict in place with `route` / `intent` / `sources` / `pages_read` / `elapsed`. The UI renders those as provenance badges. It is passed in rather than stored on the module so concurrent sessions cannot overwrite each other.

There is **no README, no lockfile, no CI, no Dockerfile.**

Two separate test layers:
* `tests/` — 320 unit tests over the pure logic (scoring, prompts, citations, cache, extraction, MMR, intent guards, normalization). No model stack, no network, runs in ~14s.
* `eval/` — the golden question set, run against the **real** pipeline. `tests/` proves a function behaves; `eval/` proves the assistant answers well. Both are needed: every quality bug in this project was invisible to unit tests.

## Commands

```powershell
# Setup (Windows / PowerShell)
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
python -m playwright install chromium
python -m spacy download en_core_web_sm

# Tests — scoring.py has no heavy deps, so these run in <1s without torch
python -m pytest tests/ -q
python -m pytest tests/test_scoring.py -k inverted      # single test

# If the venv is not activated, call its interpreter directly. `python` and
# `streamlit` on PATH are the global 3.11 install and do NOT have this
# project's dependencies — this is the usual cause of ModuleNotFoundError.
.\.venv\Scripts\python.exe -m pytest tests/ -q
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
.\.venv\Scripts\python.exe indexer.py --watch

# Chat UI (online query path) — opens on http://localhost:8501
streamlit run streamlit_app.py

# NEVER `python streamlit_app.py`. Without the `streamlit run` harness there is
# no ScriptRunContext, so every st.* call warns ("missing ScriptRunContext!")
# and nothing renders. First load takes ~20s while factory.py loads BGE-large
# and the cross-encoder; the page stays blank until then.

# Evaluation — the golden question set. Run this before and after any change to
# retrieval, prompts or thresholds; it is the only way to tell an improvement
# from a regression. Non-zero exit on failure, so it can gate a deploy.
# Costs one Google CSE + Groq query per case.
python eval/run_eval.py                    # all cases
python eval/run_eval.py --only momos       # one case, while iterating
python eval/run_eval.py --no-cache --json eval/report.json

# Offline indexer — populates Chroma + the knowledge graph
python indexer.py --query "some topic"          # one search, index results
python indexer.py --file topics.txt             # batch: one topic per line
python indexer.py --watch                       # daemon: drains indexing_queue.txt every 10s

# Changing EMBEDDING_CONFIG["model_name"] invalidates the vector store (the
# collection's dimension is fixed at creation). Re-embed the STORED TEXT instead
# of re-scraping the web — and use --into while the app is running, because
# Windows holds file locks on an open Chroma store:
python migrate_embeddings.py --into ./chroma_db_new   # then point CHROMA_DIR at it
python migrate_embeddings.py --verify                 # counts + dimensions

```

Required in `.env`: `GROQ_API_KEY`, `GOOGLE_API_KEY`, `CUSTOM_GOOGLE_CX`. Optional: `SCRAPINGBEE_API_KEY` (needed in practice for JS-heavy/bot-protected pages), `USE_CROSS_ENCODER`, `REDIS_URL`, plus any threshold in `config.py`.

**Redis is not required.** `cache.py` is three tiers — in-process dict (0.001ms) → SQLite file (1.9ms) → Redis (only if `REDIS_URL` is set). A read walks the tiers and back-fills the faster ones. SQLite is the default because it needs no service, survives restarts, and beats managed Redis (~50-200ms round trip) by 25-100x. Redis earns its place only once several app servers need a shared cache.

### How the assistant learns from usage

No fine-tuning. Four layers, all in place:

1. **Query-driven indexing** — a query that falls through to the web is appended to `indexing_queue.txt`; `indexer.py --watch` indexes it, so the next equivalent question is answered locally.
2. **Answer cache** — `cache.py`, 24h TTL, keyed by normalized query.
3. **Verified answer memory** — `feedback.py`. An approved answer is stored in its own `curated_qa` Chroma collection and reused when a later question matches. Checked *before* retrieval, intent detection or any API call, so a hit costs nothing.

4. **Source reliability** — `cache.record_domain_result()` records whether each fetch produced readable content, and `_rerank_search_results` demotes domains with a proven failure rate. Unknown domains are never penalised (a new source must not be punished for being new), and it takes `DOMAIN_MIN_ATTEMPTS` attempts before any opinion forms. Authority cannot be inferred from relevance, so `config.TRUSTED_DOMAINS` states it explicitly — extend that set per deployment; it is the main lever for "answer from sources my client trusts".

`feedback.py` also logs every interaction to `data/interactions.jsonl` and ratings to `data/feedback.jsonl`; `failing_topics()` turns downvotes into an indexing worklist.

## Architecture

### Two processes, one shared Chroma directory

`indexer.py` (offline, async) and `rag_core.py` (online, sync generator) are separate entry points that both mount the same persisted Chroma collection via `factory.py`. They communicate one-way through `indexing_queue.txt`: when the online path falls back to the web, it appends the query to that file; the indexer's `--watch` mode drains it and back-fills the vector store for next time.

### `prompts.py` holds every answer-shaping prompt

Stdlib-only, so prompt text is unit-testable without the model stack. **The answer shape is chosen by intent** (`prompts.shape_for`): `attribute_lookup` gets one bolded sentence and a two-sentence cap, `comparison` gets a verdict plus a markdown table, `how_to` gets numbered steps, and so on. A single generic "answer from the context" prompt is what makes a RAG bot read as vague and unfinished — if you add an intent to `scoring.INTENT_TYPES`, add its shape here too (`test_every_intent_has_a_shape` enforces this). `max_tokens_for()` scales the budget with the shape, and `_context_char_budget()` then sizes the context to fit under the TPM cap.

### `scoring.py` holds the pure retrieval maths

Dependency-light on purpose (numpy only). It must stay importable without torch,
chromadb, spacy or `factory.py`, so the scoring and intent logic can be unit-tested
without loading the model stack. **Never import config, factory or utils from it.**
`utils.py` re-exports its helpers, so existing `from utils import ...` call sites keep working.

### `config.py` → `factory.py` is the only wiring layer

`config.py` holds every tunable (models, thresholds, paths) read from env with defaults. `factory.py` reads it and constructs **module-level singletons at import time** — `embeddings`, `chroma`, `llm_client`, `reranker`, plus `EMBEDDING_DIM` (computed by actually embedding the string `"test"`) and a probe query against Chroma. **Importing anything in this project loads BGE-large + a cross-encoder into memory.** That is also why `feedback.py` keeps its factory imports inside functions — so log reading and analytics work without loading models.

Provider abstraction: the LLM client is a Groq client used through the OpenAI-compatible `chat.completions.create` surface, so `groq` and `openai` are interchangeable in `factory.get_llm_client`.

### The online query router (`rag_core.answer_question_dynamic`)

A generator that yields text chunks; `streamlit_app.py` pipes it into `st.write_stream`. Decision order:

1. **Answer cache** (`cache.py`, memory → SQLite → optional Redis) — hit returns immediately.
1b. **Verified answer memory** (`feedback.py`) — an approved answer for an equivalent question is returned before any retrieval or API call.
2. **Embed query**.
3. **Local Chroma retrieval**, k=`LOCAL_RETRIEVAL_K`. Distances are converted to similarities immediately.
4. **Intent detection** (`utils.detect_intent_full`) — spaCy parse *and* an LLM JSON call, LLM winning. Returns a dict with `entity`, `attribute`, `intent_type` (always one of `scoring.INTENT_TYPES`), `requires_realtime`, and a standalone `search_query`.
5. **Knowledge-graph pre-check** — on an `attribute_lookup` with a direct edge match, short-circuits.
6. **Route to web** if the top local similarity is below `BEST_SCORE_WEAK`, TF-IDF overlap is below `LEXICAL_THRESHOLD`, or the intent needs fresh data.
7. **Otherwise answer locally**: MMR select → `combined_rerank` → prepend KG facts → synthesize.

**One question produces exactly one answer.** `web_answer` runs search → rank → *fetch and read the top `WEB_FETCH_TOP_N` pages* → chunk → rerank → synthesize. Google snippets are a per-URL fallback for pages that fail to fetch, never the primary evidence.

Status lines ("*Searching the web…*") are yielded to the UI but excluded from `answer_parts`, so only real answer text reaches the cache. `_maybe_cache` additionally refuses anything under 80 chars or matching `_FAILURE_MARKERS`.

Prompt roles in `rag_core.py`: `_llm_extractor_pass` (strict JSON attribute extraction, with verbatim-evidence verification against the context), `synthesize_smart_fact_answer` (reasons over an extracted value, e.g. DOB → age today), and `_synthesize` with `style="factual"` (temp 0.05) or `style="detailed"` (temp 0.2). `is_local=True` suppresses citations. `synthesize_answer_with_llm` / `synthesize_creative_answer_with_llm` remain as thin wrappers over `_synthesize`.

### Fetching strategy (`utils.fetch_pages_parallel`)

Three tiers, cheapest first, each entered **only while still short of `min_pages`**:

1. **httpx**, all URLs concurrently, ~2s. Handles static sites.
2. **ScrapingBee** for the failures (if `SCRAPINGBEE_API_KEY` is set). Renders JS and gets past bot protection. On JS-heavy finance/market pages httpx returns 0/5 and this tier is what actually retrieves anything.
3. **Playwright**, one shared browser for whatever still failed.

Escalating is worth it to rescue an empty result set, not to add a fifth source when four already answered. The old code launched a *separate Chromium per URL* from `fetch_page_sync`, which dominated latency (32s for five pages).

`indexer.hybrid_fetch_page_async` is the offline equivalent and judges the fast pass by **cleaned-text length**, not `is_html_shell()` — see invariant 10.

### Knowledge graph (`knowledge_graph.py`)

A NetworkX `DiGraph` of LLM-extracted (subject, predicate, object) triples, pickled to `data/knowledge_graph.gpickle`. Written during indexing (`add_document_to_graph` per fetched page), read at query time. It is a precision layer on top of vector RAG, not a replacement — it degrades to `(None, None)` whenever networkx, the LLM, or a matching entity is missing.

## Invariants — breaking these silently degrades answer quality

These encode bugs that were already found and fixed. Re-introducing them does not raise; it just makes answers worse.

1. **Never compare a raw Chroma score to a config threshold.** `similarity_search_by_vector_with_relevance_scores` returns a squared-L2 *distance* (lower = better, unbounded). Every config threshold is a cosine *similarity* in [0,1] (higher = better). Always convert with `scoring.distance_to_similarity()`. Getting this backwards inverted both the web-fallback decision and the dedup filter — strong local matches were sent to the web, unrelated chunks were answered locally, and novel chunks were dropped as duplicates while repeats were kept. Covered by `test_routing_is_not_inverted` and `test_dedup_threshold_direction`.
2. **The intent enum in the prompt must match `scoring.INTENT_TYPES` exactly.** The router dispatches on exact strings. That enum was once a literal `[...]` placeholder, so the model invented its own labels and every routing decision downstream was arbitrary. Always run LLM output through `normalize_intent()`; it guarantees a member of the taxonomy.
3. **Never apply an absolute cut-off to min-max normalized scores.** After `normalize_scores`, the worst item is always 0.0 and the best always 1.0 regardless of true quality, so a fixed `min_score` discards good results and keeps bad ones. Rank and take top-k instead; let chunk-level reranking do the quality filtering.
4. **Answer from page text, not snippets.** Google snippets are ~160 chars. Synthesizing from them alone was the main source of vague and wrong answers. `_fetch_and_chunk` reads the pages; snippets are only a per-URL fallback.
5. **Emit one answer per question.** The old flow streamed a snippet answer and then appended a second, independently synthesized deep answer, reading as two contradictory replies.
6. **Cache only successful answer text.** Status lines must stay out of `answer_parts`, and `_maybe_cache` must keep rejecting short/failure-shaped output — otherwise an error is served from cache for 24h. Bump `CACHE_VERSION` in `cache_redis.py` whenever prompts or routing change.
7. **Redis, spaCy, the KG and the reranker are all optional.** Each degrades to a no-op. Never let one become load-bearing in the request path.
8. **The Groq TPM limit, not the context window, is the binding constraint.** The free tier allows 8000 tokens/minute for `gpt-oss-120b` and rejects a request with **HTTP 413** when `prompt_tokens + max_tokens` exceeds it. `_context_char_budget()` derives the context size from `max_tokens` so raising one shrinks the other. Never set `MAX_CONTEXT_CHARS` from the model's window. Raise `LLM_TPM_LIMIT` only after upgrading the Groq tier.
9. **`gpt-oss` is a reasoning model: reasoning tokens are spent from `max_tokens` before any visible output.** A budget that looks ample for the answer can be consumed entirely by reasoning, leaving `delta.content` empty and the answer blank — this is exactly what produced "I could not generate an answer" on a query whose retrieval had worked perfectly. Keep real headroom, keep `LLM_REASONING_EFFORT=low`, and keep the non-streaming retry in `_stream_answer`.
10. **`fetch_page_fast_async` returns CLEANED TEXT, not HTML.** Passing it to `clean_html()` again yields `""`, because BeautifulSoup finds no tags in plain text. This silently destroyed every page the indexer fetched — runs logged several successful "[Fast Pass] Scraped..." lines and then "Indexed 0". For the same reason never pass it to `is_html_shell()`, which judges raw markup and calls anything under 2000 bytes an empty shell.
11. **Never rank search results with the embedding model.** BGE-large over ten title+snippet strings measured 14s on CPU — about a third of query latency — to reorder a list Google already ranked well. `_rerank_search_results` uses TF-IDF + entity match + Google's own rank as a prior. The expensive models stay in `combined_rerank`, which scores full page chunks and actually changes the answer.
12. **Never wrap a thread-executor call in `asyncio.wait_for` and assume it is bounded.** Threads cannot be cancelled and `ThreadPoolExecutor.__exit__` waits for them, so a 12s bound measured 21s. Use `wait(timeout=...)` plus `shutdown(wait=False, cancel_futures=True)`, as `_fetch_many_scrapingbee` does.
13. **Curated Q&A embeds the QUESTION ALONE**, in its own `curated_qa` collection. Storing `"Question: ... Answer: ..."` as one blob and embedding that compares an incoming question against question-plus-answer text, which dilutes the signal badly — measured: an identical question scored only 0.923, and a contraction ("What's" vs "What is") missed entirely. With the question alone: identical 1.000, contraction 0.996, keyword form 0.956. A separate collection also keeps bare questions out of ordinary RAG context.
14. **Citation hygiene is enforced in code, not by prompting.** `_sanitize_citations` is the last word: it drops placeholders (`[source]`, `[1]`, `【source】`), drops URLs that were never retrieved, **collapses a source repeated on consecutive lines** (observed: a 12-item list carrying the identical healthline.com URL on every bullet, despite the prompt forbidding it), and rewrites survivors to a compact `([domain](url))` markdown link. Prompts are advisory; models ignore them under load. Anything that must always hold belongs here.
15. **Diversity selection uses TF-IDF, not embeddings.** `mmr_diverse()` takes the already-ranked list and breaks up near-duplicate chunks using term overlap. The embedding-based `mmr_select()` re-embeds every candidate — measured **68.9s** for a 24-chunk pool with BGE-large on CPU, most of the query. `MMR_DIVERSITY` is 0.25: at 0.45 it favoured lexically-different but less relevant passages and a ranked answer lost most of its figures.
16. **Answer completeness is capped by `LLM_TPM_LIMIT`, not by ranking.** With 8000 TPM only ~8 chunks of ~50 retrieved fit the context, so a broad "list the best X" answer is necessarily partial. No reranking change fixes this — raising the Groq tier and `LLM_TPM_LIMIT` does.
17. **`clean_html` must strip navigation and keep tables.** Both failed live on a "best mutual funds" page: the site had no `<nav>` element so the menu came through as `<li>` text, and the extractor never looked at `<table>` at all. The answer then presented nav links — "Invest in World's Best Brands", "Mutual Funds Better Than FD" — as if they were fund names, while the actual fund table was discarded. Chrome is now removed by id/class/role pattern **and** by link density (menus are ~100% linked text); tables are rendered as pipe-separated rows; nested containers are no longer double-extracted. A link-dense `<li>` is kept only when it also carries a number, because a fund/stock row is often a link plus its figures.
18. **A long fetch result is not a successful one.** A JS-rendered page returned 16,225 characters over plain HTTP that were almost entirely menu items. Judged by length that counted as a win, so `fetch_pages_parallel` never escalated to the renderer that would have returned the real table. `looks_like_boilerplate()` gates every tier on prose density (12+ word lines), with an exemption for pipe-delimited table rows, which are content even without sentences.
19. **An `attribute_lookup` with no real attribute is not one.** The LLM returned `attribute="which"` for "which is best mutual funds ... in July 2026", so an open ranking took the single-fact path: capped at two sentences and answered locally. `scoring.clean_attribute()` rejects question words and superlatives; when nothing survives, the intent is demoted to `recommendation` (superlative wording) or `open_question`.
20. **Trust `is_time_sensitive()` over the model's `requires_realtime` flag.** The model reported false for a question naming July 2026, so a query about a specific recent month was answered from a static corpus that could not contain it. The regex check on month names, relative periods and recent years overrides the flag **upward only**. A year counts as recent only within a year of now — "the 2011 World Cup" is settled history.
21. **Search must be region- and recency-filtered.** Google CSE defaults returned Vanguard and Forbes for a question about *Indian* mutual funds, and evergreen articles for a question about last month. `detect_country()` sets `gl`; time-bound intents set `dateRestrict` (`SEARCH_DATE_RESTRICT`, default `m6`), with an unfiltered retry if the filter returns nothing. This one change took the query from "no data found" in 39.5s to a sourced ranked answer in 15.5s.
22. **Sites fail in two different ways, and the fixes are different.** Measured across six finance sites: a *hard block* returns **403** to plain HTTP (valueresearchonline) — ScrapingBee or a real browser gets through, yielding 48k characters where httpx got nothing. A *client-rendered page* returns **HTTP 200 with zero usable content** (groww, moneycontrol, nseindia) — headers and HTTP/2 make no difference because it is a rendering problem, not an access problem. Rich browser headers changed nothing in either case. Do not add header spoofing; escalate to a renderer instead.
23. **Plain Playwright beats "stealth" Playwright.** Measured: `networkidle` timed out at 30s and a cookie warm-up took 101s, both for no extra content, while a plain `domcontentloaded` navigation returned 14-16k characters. Chromium needs `--disable-http2` (nseindia fails every navigation with `ERR_HTTP2_PROTOCOL_ERROR` otherwise). A few sites resist everything short of a real session — for those the Google snippet is the fallback, and an official API is the only real answer.
24. **A skipped URL is not a failed one.** `fetch_pages_parallel` stops escalating once it has `WEB_MIN_PAGES`, and the URLs it never retried must not be recorded as domain failures — groww.in was demoted that way despite working fine in a browser. It reports per-URL `ok` / `failed` / `skipped`; only the first two are learned from.
25. **Judge context relevance with the CROSS-ENCODER, never with embedding cosine.** Measured on real pairs from this corpus, cosine cannot separate the classes — relevant min 0.548 vs irrelevant max 0.614, i.e. an irrelevant chunk outscored a relevant one, so no threshold works. (The BGE query-instruction prefix made it worse, which is why it is not used.) The cross-encoder separated cleanly. `CE_RELEVANCE_MIN` is 0.0, calibrated live: on-topic +5.10 to +9.32, off-topic -2.32 to -11.03. Note the near-miss case scored -2.3, not -11, because the corpus holds adjacent material — a threshold tuned only on obviously-unrelated queries lets it through.
26. **When retrieval finds nothing on topic, answer from general knowledge and say so.** Strict grounding is right *with* sources; without them it dead-ends on "the sources do not contain this" for questions that have perfectly good general answers. `_answer_from_general_knowledge` opens with an explicit unsourced label, cites nothing (`allowed_urls=[]`), and clears `stats["sources"]` so the UI does not present the irrelevant pages as provenance — a "why do girls like momos" answer once cited a Reddit potty-training thread.
27. **Never fabricate group psychology, and never merely refuse.** For a question resting on an unsupported premise, `_PREMISE_RULES` requires saying the premise is not established, then answering the closest answerable question. Inventing a gender/nationality difference and flatly refusing are both failures.
28. **Normalize typographic look-alikes before anything reads the text.** Models emit U+202F (narrow no-break space), U+00A0, U+2011 (non-breaking hyphen). Observed as `Vivek Dhawan` and `3‑ounce`: they look correct, but break substring matching, copy-paste and search, and render inconsistently. `normalize_text` runs inside `_sanitize_citations`, so every streamed answer passes through it. A correct answer once failed evaluation purely on an invisible character.
29. **A request to PRODUCE something is not a lookup.** "Help me create a campaign for NAT B" was classified `attribute_lookup`, whose shape caps the answer at two sentences — so a campaign brief came back as two lines of generic marketing advice. `scoring.looks_like_task_request()` deterministically overrides the model's label to `task_request`, whose shape demands the artifact itself: concrete channels, real numbers on every decision, assumptions marked, and three ordered next actions. Add production verbs to `_TASK_VERBS` / `_DELIVERABLES` rather than relying on the classifier.
30. **Ranked-list ordering is prompt-enforced, not guaranteed.** The `recommendation` shape tells the model to sort and verify, and it usually does — but the same query can produce a correctly ordered list on one run and a slipped one on the next. `eval/run_eval.py` checks it (`descending: true`) and will catch a bad run. Deterministic enforcement would mean parsing and re-sorting the model's output, which risks reordering it wrongly; flagging is currently preferred to rewriting.
31. **Never emit a citation that was not retrieved.** Streamed answers go through `_sanitize_citations`, which drops placeholder brackets (`[source]`, `[1]`, `【source】`) and — when given `allowed_urls` — any URL that is not among the actually-retrieved sources. Both failure modes were observed live from `gpt-oss-120b`: it emitted `【source】`, and after that was tightened it cited `megawecare.com` when the only retrieved page was a `facebook.com` URL. A confident citation to a page that was never read is worse than no citation. Keep passing `allowed_urls` at every call site.

## Remaining known issues

1. **`_indexed_urls` is a process-local in-memory set** in `utils.py`, so the online and offline processes never share it and it resets on restart. Dedup should come from Chroma metadata.
2. **`knowledge_graph._find_direct_attribute_edge` scans every edge in the graph** on each attribute query — O(E), no index. It also builds the KG with one LLM call per indexed page, which dominates indexing cost.
3. **`factory.py` builds every model as a module-level singleton at import**, and calls `logging.basicConfig` as a side effect. Importing anything loads BGE-large plus a cross-encoder. This is the main obstacle to testing `rag_core`/`indexer` and to running under a multi-worker server.
4. **No structured logging, request IDs, metrics, rate limiting, or auth.** Streamlit `st.error(f"...{e}")` surfaces raw exception text to users.
5. `utils.fetch_page_sync`'s ScrapingBee branch is only reachable when `SCRAPINGBEE_API_KEY` is set, so that path is untested in the default configuration.
6. **The local KB is only as good as the indexer.** If answers are still weak, check that `python indexer.py --watch` is actually running and draining `indexing_queue.txt`; otherwise every query takes the slower web path forever.

## Conventions

- `config.py` is the single source of truth. Never hardcode a model name, threshold, or path elsewhere — add it to `config.py` with an env-var override and a default.
- New shared helpers go in `utils.py` and are added to its `__all__`. New model/service construction goes in `factory.py`.
- Answer functions in `rag_core.py` are **generators that yield text chunks**, never returning a full string — the UI depends on streaming. Anything calling them must iterate.
- Every external call (LLM, search, fetch, KG) is wrapped in `try/except` with a degraded fallback; the pipeline is expected to produce *some* answer rather than raise. Preserve that when editing — the Redis call is the one place it was missed.
- **If you change `EMBEDDING_CONFIG["model_name"]`, the existing `chroma_db_prod` directory becomes unreadable** (dimension mismatch). It must be deleted and re-indexed. `factory.get_vector_store` only warns about this.
