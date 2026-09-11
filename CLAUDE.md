# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Layout

Every `.py` file in the repo is live. There is no dead or legacy code — the previous
generation (`mega_rag.py`, `mega_rag_old.py`, `app.py`, `app_old.py`, `test_script.py`,
`test_api.py`) was deleted, along with `google_search_output.json`. If you need any of
it, recover from git history rather than reasoning about it: `git log --diff-filter=D --name-only`.

**Dependency order:**
`config.py` + `scoring.py` + `prompts.py` + `cache.py` + `grounding.py` + `retrieval.py` → `factory.py` → `llm.py` → `utils.py` / `knowledge_graph.py` / `feedback.py` → `indexer.py` (offline) + `rag_core.py` (online) → `streamlit_app.py` (UI)

`answer_question_dynamic(query, convo_history, stats=None)` populates the caller's `stats` dict in place with `route` / `intent` / `sources` / `pages_read` / `elapsed`. The UI renders those as provenance badges. It is passed in rather than stored on the module so concurrent sessions cannot overwrite each other.

There is **no README, no lockfile, no CI, no Dockerfile.**

Two separate test layers:
**Product vs deployment.** Everything in `*.py` is product code and must work for any
customer, any sector, any country. Customer-specific facts live in the environment
(`OWN_DOMAINS`, `EXTRA_TRUSTED_DOMAINS`, `TRUSTED_DOMAINS`) or in a selected golden set
(`eval/run_eval.py --cases`). Test fixtures use a fictional catalogue — Vitalis Health,
Zyntrix 400, Hepalin Forte, Nova C — so no real brand is baked into the suite. See
invariant 52.

* `tests/` — 841 unit tests over the pure logic (scoring, prompts, citations, cache, extraction, MMR, intent guards, normalization, BM25/RRF/contextual headers). No model stack, no network, runs in ~10s.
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
python eval/run_eval.py --cases eval/cases.acme.yaml   # a deployment's own set

# Turn user downvotes into regression cases, so the suite grows from real usage
# rather than from someone happening to notice. Writes to a separate file.
python eval/from_feedback.py --dry-run
python eval/from_feedback.py

# Diagnose ONE answer: shows route, intent, sources, grounding and which stage
# is at fault. Use this before editing a prompt — most "bad prompt" reports
# turn out to be retrieval or a stale cache entry.
python ask.py "why there are no job calls in 2026?"
python ask.py "..." --fresh --chunks --trace

# Offline indexer — populates Chroma + the knowledge graph
python indexer.py --query "some topic"          # one search, index results
python indexer.py --file topics.txt             # batch: one topic per line
python indexer.py --watch                       # daemon: drains indexing_queue.txt every 10s

# Load a whole site from its sitemap. This is how you get YOUR OWN content into
# the knowledge base — searching Google for your own products returns resellers
# and marketplace listings, while the sitemap is authoritative and complete.
# Needs no search API key: the sitemap already says what exists.
python indexer.py --site https://example.com --limit 200

# Retrofit contextual headers onto chunks indexed before headers existed.
# Close Streamlit first — Windows holds file locks on an open Chroma store.
python backfill_context.py --verify     # how many chunks carry a header
python backfill_context.py --dry-run    # what would change
python backfill_context.py              # rewrite + re-embed
python backfill_context.py --no-reembed # text only: lexical channel benefits now

# Changing EMBEDDING_CONFIG["model_name"] invalidates the vector store (the
# collection's dimension is fixed at creation). Re-embed the STORED TEXT instead
# of re-scraping the web — and use --into while the app is running, because
# Windows holds file locks on an open Chroma store:
python migrate_embeddings.py --into ./chroma_db_new   # then point CHROMA_DIR at it
python migrate_embeddings.py --verify                 # counts + dimensions

```

Required in `.env`: `GROQ_API_KEY`. `GOOGLE_API_KEY` + `CUSTOM_GOOGLE_CX` are optional now that `SEARCH_PROVIDER=duckduckgo` needs no key at all. **Set `USER_COUNTRY`** to the market you serve (`in`, `ke`, `ph`, `gb`…) — without it, questions that name no country get a US/UK answer. Optional: `SCRAPINGBEE_API_KEY` (needed in practice for JS-heavy/bot-protected pages), `USE_CROSS_ENCODER`, `REDIS_URL`, plus any threshold in `config.py`.

**Redis is not required.** `cache.py` is three tiers — in-process dict (0.001ms) → SQLite file (1.9ms) → Redis (only if `REDIS_URL` is set). A read walks the tiers and back-fills the faster ones. SQLite is the default because it needs no service, survives restarts, and beats managed Redis (~50-200ms round trip) by 25-100x. Redis earns its place only once several app servers need a shared cache.

### How the assistant learns from usage

No fine-tuning. Four layers, all in place:

1. **Query-driven indexing** — a query that falls through to the web is appended to `indexing_queue.txt`; `indexer.py --watch` indexes it, so the next equivalent question is answered locally.
2. **Answer cache** — `cache.py`, 24h TTL, keyed by normalized query.
3. **Verified answer memory** — `feedback.py`. An approved answer is stored in its own `curated_qa` Chroma collection and reused when a later question matches. Checked *before* retrieval, intent detection or any API call, so a hit costs nothing.

4. **Source reliability** — `cache.record_domain_result()` records whether each fetch produced readable content, and `_rerank_search_results` demotes domains with a proven failure rate. Unknown domains are never penalised (a new source must not be punished for being new), and it takes `DOMAIN_MIN_ATTEMPTS` attempts before any opinion forms. Authority cannot be inferred from relevance, so `config.TRUSTED_DOMAINS` states it explicitly — extend that set per deployment; it is the main lever for "answer from sources my client trusts".

`feedback.py` also logs every interaction to `data/interactions.jsonl` and ratings to `data/feedback.jsonl`; `failing_topics()` turns downvotes into an indexing worklist.

5. **Downvotes become regression cases.** `python eval/from_feedback.py` reads those
two logs and writes golden-set cases into `eval/cases.from_feedback.yaml` (never into
`cases.yaml` — generated cases are deployment data, invariant 52). Before this, every
case existed because a human noticed a bad answer and bothered to encode it, which does
not scale and does not survive anyone leaving.

A generated case cannot know the RIGHT answer — nobody recorded one — so it asserts
precisely how this answer FAILED: refused, too short, cited nothing, opened with a
preamble, too slow. That is what a regression case is for. Cases with no detectable
defect are emitted with `TIGHTEN THIS CASE` in the `why`, rather than pretending to
check something. Re-runs are idempotent: a question already covered in either file is
skipped, whitespace-normalised.

    python eval/from_feedback.py --dry-run
    python eval/run_eval.py --cases eval/cases.from_feedback.yaml

### Diagnosing a bad answer

`python ask.py "<question>"` prints the answer plus the trail that produced it:
detected names and lexical keys, intent, route, top local similarity, sources,
grounding ratio, and a "what to look at" verdict. `--fresh` bypasses the answer
cache (a cached answer hides the bug that produced it), `--chunks` prints the
retrieved text, `--trace` shows the pipeline's own routing and fetch log.

The point is that the failure modes are indistinguishable from the outside and
have completely different fixes:

| Symptom | Actual stage at fault |
|---|---|
| Wrong answer, good sources | prompt / answer shape |
| Wrong answer, off-topic sources | search query or ranking |
| Vague answer, no sources | fetching (or the query returned nothing) |
| "the sources do not contain this" | grounding contract vs. intent (inv. 57) |
| Answer contradicts a fix you just made | it was served from cache — use `--fresh` |

Every real fix in this project started from that trail. Reach for it before
changing a prompt: most "bad prompt" reports have turned out to be retrieval.

## Architecture

### Two processes, one shared Chroma directory

`indexer.py` (offline, async) and `rag_core.py` (online, sync generator) are separate entry points that both mount the same persisted Chroma collection via `factory.py`. They communicate one-way through `indexing_queue.txt`: when the online path falls back to the web, it appends the query to that file; the indexer's `--watch` mode drains it and back-fills the vector store for next time.

### `llm.py` is the only module that talks to a model

Every LLM call in the project goes through `llm.create()` / `llm.chat()` — answer synthesis, intent parsing in `utils.py`, and triple extraction in `knowledge_graph.py`. Before this existed each made its own bare client call, so a rate-limit refusal in intent parsing retried immediately and never tried the other models.

It walks `config.LLM_FALLBACK_CHAIN` in order, skipping any model in quota cooldown. **Rate limits are per model** — a 429 names the model it applies to — so chaining several multiplies the daily allowance rather than sharing one. That is what lets a second question succeed after the first has exhausted the primary model. `QuotaExceeded` is raised only when every model is unavailable.

Add capacity by setting `OPENROUTER_API_KEY`; those models have a separate allowance and are appended to the chain automatically. `llm.pool_status()` drives the sidebar panel.

**Never import `rag_core` or `utils` from `llm.py`** — it sits below them, and `utils` imports it lazily inside the function to avoid a cycle.

### `grounding.py` checks the finished answer

Every other safeguard acts BEFORE the answer exists — prompt rules, the relevance gate, citation validation, subject research. `check_grounding()` is the only one that inspects what was actually written: it pulls the specifics out of the answer (figures with units, ingredient/brand/place names) and checks each against the retrieved text by plain string matching. No model call, no latency, no tokens.

Measured on the two real Hepalin Forte answers: the fabricated one scored **25%**, the grounded one **100%**. The ratio lands in `stats["grounding"]` and drives a UI badge; unverified items are listed for the reader.

It is **advisory, never a gate** — it reports what could not be verified rather than deleting text, because removing a correct sentence is worse than flagging one. It cannot catch a fluent lie built entirely from real words; it catches invented specifics, which is what actually went wrong here. Lines the answer marks as assumptions (budgets, targets, timelines) are exempt: those are supposed to be absent from sources, and flagging them would drown the signal.

### `prompts.py` holds every answer-shaping prompt

Stdlib-only, so prompt text is unit-testable without the model stack. **The answer shape is chosen by intent** (`prompts.shape_for`): `attribute_lookup` gets one bolded sentence and a two-sentence cap, `comparison` gets a verdict plus a markdown table, `how_to` gets numbered steps, and so on. A single generic "answer from the context" prompt is what makes a RAG bot read as vague and unfinished — if you add an intent to `scoring.INTENT_TYPES`, add its shape here too (`test_every_intent_has_a_shape` enforces this). `max_tokens_for()` scales the budget with the shape, and `_context_char_budget()` then sizes the context to fit under the TPM cap.

### `retrieval.py` holds the hybrid-retrieval maths

Same rule as `scoring.py`: stdlib + numpy, **no project imports**, so BM25, RRF and the
header logic stay unit-testable without loading BGE-large. Three things live here.

**Hybrid retrieval.** Local retrieval runs two channels and fuses them with Reciprocal
Rank Fusion. Dense (Chroma vectors) is good at meaning and bad at names — embeddings
place sibling products within a hair of each other because they *are* semantically
near-identical, so the exact token the user typed is precisely what gets smoothed away.
The lexical channel is Chroma's own `$contains` filter, BM25-rescored. RRF is used
rather than weighted score averaging because BM25 scores are unbounded and cosines are
in [0,1]; there is no stable way to normalize one onto the other. `HYBRID_RETRIEVAL=0`
falls back to dense-only.

**Contextual chunk headers.** `contextualize()` prepends `[Name — domain]` to every
chunk *before embedding*, at index time. Anthropic measured a 35% drop in retrieval
failures from this alone. Derived from the URL slug and title rather than an LLM call,
because a per-chunk LLM pass would consume the entire 200k daily token budget on
indexing. `_build_context_block` strips it again before the model reads it.
`backfill_context.py` retrofits chunks indexed before headers existed.

**Follow-up resolution.** `resolve_followup()` rewrites "what about its dosage?" into a
standalone question before retrieval or caching. Deterministic and free — a rewrite
needing a model would be skipped under quota exactly when the user is deep in a
conversation. Conservative by design: pasting a stale entity onto a self-contained
question silently answers the wrong one.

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

**A URL in the question is read directly.** `extract_urls()` finds it (bare domains included), and `site_answer` fetches that page — plus, when the question is about the site as a whole, other pages discovered from `robots.txt` / `sitemap.xml` / homepage links. This path runs *before* cache, retrieval and search: the user has said where to look. Its context deliberately bypasses the relevance gate (`require_relevance=False`), because a strategy question does not lexically match a company's product pages even though those pages are exactly the evidence the answer needs.

**Depth is chosen per question.** `_snippets_may_suffice()` decides whether a search snippet could hold the whole answer: only `attribute_lookup` / `fact_lookup`, only short questions, never anything time-sensitive, and never wording that implies depth (compare, best, top N, how, why, explain, list). When eligible, the strict extractor runs over the snippets first — measured 3.5s versus ~25s for the same question read from pages. This does NOT weaken invariant 4: the shortcut never *writes* from snippets, it extracts one fact whose evidence must appear verbatim, and anything else falls through to the full read.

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
31. **NEVER retry a 429.** Groq enforces both a per-minute (8000 TPM) and a per-DAY cap (200,000 TPD). `_create`'s parameter fallbacks originally retried on any exception, so one question produced three 429s in 132ms — each spending more of an allowance the provider had just reported as gone, and the daily cap does not recover for hours. `_as_quota_error()` classifies the refusal and it is re-raised immediately; the "drop the unsupported parameter and retry" path fires only for genuine 400-class parameter complaints (`_is_bad_parameter`). Quota text is also in `_FAILURE_MARKERS`, because caching "daily limit reached" for 24h would outlive the limit itself.
32. **The daily cap is the real production ceiling.** At ~5-9k tokens per query, 200,000 TPD is roughly 25-40 questions a day — nowhere near a client demo, let alone production. `cache.token_budget_status()` tracks an estimate (prompt chars / CHARS_PER_TOKEN + reserved `max_tokens`) and the sidebar shows it, so the wall is visible before it is hit. It is an early-warning gauge, not the provider's own accounting.
33. **Rate limits are per MODEL, so a chain multiplies the allowance.** One exhausted model does not exhaust the others. `llm.create()` benches a refusing model for its stated reset (`parse_retry_seconds`, or `QUOTA_COOLDOWN_DAILY` for a per-day refusal since that means hours, not minutes) and moves on. Cooldowns live in SQLite, so a restart does not walk straight back into an exhausted model. `qwen/qwen3.6-27b` is deliberately excluded from the chain: it leaks its raw `<think>` block into answer content.
34. **Keep `llm.quota_message` wording in step with `_FAILURE_MARKERS`.** The message must be recognised as uncacheable, or "daily limit reached" gets served for 24h — outliving the limit it describes. The wording drifted out of range once when the message moved into `llm.py`; `test_quota_messages_stay_out_of_the_answer_cache` catches it.
35. **A named URL means "read this", not "search for this".** Sending it to Google returns pages *about* the domain, or nothing — and the assistant then answers from general knowledge having never opened the site it was asked about. Observed on a "how do we improve engagement on <our url>" question. Site mode is checked first in `answer_question_dynamic`.
36. **Content the user pointed us at must skip the relevance gate.** The cross-encoder correctly scores a company's product pages as off-topic for "how do we increase engagement" — they do not discuss engagement — but they are the only evidence about what that site currently offers. With the gate on, a successful 6-page crawl was discarded and replaced with generic advice. `require_relevance=False` exists solely for this.
37. **Off-topic local context falls through to the WEB, never straight to general knowledge.** The local corpus can match numerically and still be about something else. Observed: asked to plan a campaign for "Zyntrix 400 of Vitalis Health", local retrieval scored 0.648, the relevance gate correctly rejected it, and the assistant then INVENTED the product — describing an ibuprofen analgesic as an "immune support supplement" for a US market the company does not sell in — while the manufacturer's own product page was the first web result. Order is local → web → general knowledge.
38. **A task request researches its SUBJECT, not its task wording.** `search_query` for "plan a marketing campaign for Zyntrix 400 of Vitalis Health" must be "Zyntrix 400 Vitalis Health". Searching the task returned LinkedIn profiles and academic papers; searching the subject returns the product page first. `scoring.subject_of_task()` strips task verbs and deliverable nouns deterministically, because the model got this wrong on exactly this query. Note "we" is NOT stripped as a pronoun — it is part of the brand name.
39. **Never invent attributes of a real named subject.** The `task_request` shape requires every claim about what a product is, contains, treats or costs to come from the context, and forbids stating a medical indication, ingredient or approval that is not there. Invented budgets and timelines are acceptable when labelled as assumptions; invented product facts are not, because a plan acted on can breach advertising law.
40. **The snippet shortcut extracts, it never synthesises.** Invariant 4 stands: prose written from ~160-character snippets is what made this bot vague originally. The shortcut is allowed only because `_llm_extractor_pass` must quote its evidence VERBATIM from the snippet text and returns `found=false` otherwise, at which point the full page read happens anyway. A shortcut that could invent would be worse than no shortcut. Widen `_SNIPPET_ELIGIBLE_INTENTS` only with an eval case proving the answers stay correct.
41. **The groundedness check must not cry wolf.** A check that fires on ordinary English gets ignored, which defeats it. `_GENERIC_TERMS` carries marketing scaffolding and common six-plus-letter words for exactly this reason, and assumption-marked lines are skipped entirely. When adding a word there, confirm it is not a fabrication signal first — "united" was nearly added as filler, which would have silently un-flagged the invented "United States" market.
42. **Sibling products share a name prefix, so similarity scoring cannot separate them.** Vitalis Health sells NOVA C, NOVA-C Ester, NOVA C 1000 and NOVA C Yummy Gummyz — every one CONTAINS "Nova C", so lexical, embedding and entity scores rate them equally and Google's own order decides. It ranked the Ester page first and a campaign was planned for the wrong product, in an answer that looked perfectly coherent. `scoring.name_specificity()` scores an exact slug/title match at 1.0 and penalises each extra qualifier word (`nova-c` 1.00 vs `nova-c-ester` 0.38), weighted by `NAME_EXACT_BOOST`.
43. **When siblings exist, name them.** `variant_names()` feeds a one-line note above the answer — "this brand also has NOVA-C Ester, Nova C Chewable; the answer below is about Nova C". Silently choosing a variant is the failure mode the reader cannot detect. Labels are prettified from the slug when a page carries no title, because "nova-c-chewable-orange" is a URL fragment, not a product name.
44. **A chunk without its document identity is an orphan.** Splitting strips the name: measured on the live store, the word "zyntrix" appeared in ZERO of 757 chunks even though a product page by that name was indexed — the body text said "ibuprofen", "tablet", "pain", never the brand, which lived only in the URL. So the lexical channel had nothing to match and the dense channel could not tell that page from any other analgesic. `retrieval.contextualize()` prepends `[Name — domain]` before embedding, at INDEX time; doing it at query time changes nothing because the stored vectors are already context-free. Idempotent, so re-indexing does not stack headers.
45. **Chroma's `$contains` is a case-sensitive raw SUBSTRING filter, and both halves of that bite.** Substring: "nat" matched *natural*, "liver" matched *delivers*, "400" matched *1400 calories* — the channel returned 20 chunks for a product query, every one from an unrelated blog, and RRF duly promoted them, making hybrid retrieval WORSE than dense alone. Case: query tokens arrive lowercased from `tokenize` while the text is capitalised, so searching "zyntrix" found nothing in a corpus containing "Zyntrix". Fixes are `contains_term()` (word-boundary re-check) and `casing_variants()` (`$or` over spellings). Neither is optional.
46. **The lexical channel is the PRECISION channel; it must stay silent rather than guess.** When a distinctive term has no hits, the named thing is simply not in the corpus, and falling back to whatever generic term did match is actively harmful — it contributes off-topic chunks, RRF promotes them, and they dilute the relevance gate that would have sent the query to the web. Requires AND-semantics over every discriminating term. Dense retrieval supplies recall; this one is free to trade recall for precision.
47. **Which words are "too common to be a key" is a property of the CORPUS, not of English.** "supplement" is filler in a pharmacy catalogue and a strong key in a news corpus, so no hardcoded list can be right — an early version listed pharma and geography terms and silently tuned the retriever to one company's catalogue. The `$contains` hit count per term IS document frequency, so the loaded data answers this itself at query time (`LEXICAL_MAX_DF`, default 0.40). `_WEAK_TERMS` is only a domain-neutral pre-filter for navigational words ("click", "here", "more") that carry no subject in any corpus. Never add domain vocabulary to it.
48. **Order lexical terms by how name-like they are, then truncate — never by query order.** The subject often arrives last ("what is the best supplement for X"), so taking the first `limit` tokens keeps the question's framing and throws away the thing being asked about. `_name_prior()` scores capitalisation-mid-sentence and embedded digits, both language-general signals, with length as a weak tie-break.
49. **Resolve follow-ups BEFORE the cache lookup.** "what about its dosage?" is not a cache key — the same four words mean something different in every conversation, so caching or retrieving on them directly is wrong in both directions. `resolve_followup()` runs first and is deliberately conservative: silently answering a different question is far worse than retrieving poorly for one turn.
50. **A cached or curated answer must NAME the same thing as the question asking for it.** `feedback.find_curated_answer` matches on embedding similarity, and it runs *before* retrieval, intent detection and every API call — so nothing downstream can catch a wrong hit. "plan a digital campaign for X" and the same sentence with a different product are one word apart; the nine shared words of structure dominate the one word carrying the meaning, so they embed almost identically and an answer approved for one product gets served, verbatim and confidently, for another. `retrieval.same_subject()` gates it: whatever each question NAMES — proper nouns, model numbers, URL hosts — the other must name too. Ordinary words differ freely, so genuine rephrasings still match. **Always pass `query=`**; without it the check cannot run. The answer cache itself is safe (exact hash of the normalized query), but any similarity-matched store needs this gate.
51. **Names are detected structurally, never from a list.** `retrieval.name_tokens()` uses three language-general signals — capitalised mid-sentence, contains a digit, is a URL host — and no vocabulary. A brand list would have to be edited per deployment and would silently fail for every customer who did not edit it. When a question is all-lowercase and names nothing detectable, `same_subject` falls back to term overlap at a high bar (0.7), because the swap it must still catch is a single word out of three.
52. **This is a PRODUCT, not one customer's deployment. Never hardcode a customer's data.** Domains, products, markets and golden questions are deployment configuration: `TRUSTED_DOMAINS` / `EXTRA_TRUSTED_DOMAINS` / `OWN_DOMAINS` are environment variables with domain-neutral defaults, and `eval/run_eval.py --cases` selects a golden set so a product upgrade never overwrites a customer's questions. The failure mode is silent and severe — one customer's brand baked into a threshold, a word list or a test fixture makes the bot answer *every* customer's question as if it were about that brand. `_WEAK_TERMS` once listed pharma and geography terms; the fix was to delete them and let corpus document frequency decide (invariant 47). When a real failure needs recording, describe its SHAPE ("a catalogue with sibling products sharing a name prefix"), and keep the real example in `eval/cases.yaml`, which is deployment data.
53. **Never advertise a Content-Encoding you cannot decode.** `Accept-Encoding: gzip, deflate, br` was hardcoded while the `brotli` package was absent, so httpx returned the raw compressed bytes as `.text`. Measured live on three unrelated sites: HTTP 200, 41,637 bytes of binary, `clean_html` returned `""` because BeautifulSoup finds no tags in binary, all three fetch tiers reported "failed", and the answer was synthesised from nothing — while the retrieved sources were perfect. Most CDNs prefer Brotli, so this silently blanked a large share of the web. `utils._supported_encodings()` now builds the header from what is actually importable, and `looks_like_html()` rejects a binary body loudly instead of returning an empty string that reads like "this page was empty". Asking for less than the server can send costs a few KB; asking for something undecodable costs the entire page.
54. **Chrome removal must never be able to delete the document.** Smashing Magazine serves `<body class="no-js no-ads no-panels articlepage">`; `_CHROME_RE` matched `-ads` inside **`no-ads`** — the page declaring it has NO ads — and decomposed the whole body, turning 234,833 characters of article into `""`. Three guards, all needed: structural elements (`_NEVER_CHROME`: html/body/main/article) are never chrome because a class there describes the page; `_NEGATED_CHROME_RE` rejects a chrome word behind a negation (`no-`, `hide-`, `without-`); and if removal deletes more than 85% of the text, `clean_html` falls back to the unstripped document. Any pattern precise enough to be useful will eventually match something structural on some site, so the heuristic has to be able to notice it destroyed the page.
55. **Do not announce sibling products unless there is a product family.** Asked "UI design principles in 2026", the entity resolved to "UI", every article slug containing `ui` matched, and the answer opened by telling the reader the brand "also has UI UX Design Principles Powered BY AI IN 2026" — for a brand that does not exist. `scoring.looks_like_product_family()` requires an entity substantial enough to anchor a family (≥4 characters and either multi-token or carrying a digit), and `MAX_VARIANT_QUALIFIERS` rejects a candidate that adds more than three words, because a sibling adds "Ester" or "1000", not eight. Missing a sibling costs a redirect; inventing one is a confident false claim about a catalogue.
56. **The groundedness check must not flag an answer for describing its own sources.** "No specific principles are listed in the provided sources" asserts an ABSENCE — there is nothing in it to verify — yet it was flagged for `provided`, `reference`, `article`, `discuss`, `detailing`: the very words used to talk about sources. A check that contradicts an answer for being careful is worse than no check, because it trains the reader to ignore the badge. `grounding.is_meta_statement()` skips such lines entirely, and document vocabulary is in `_GENERIC_TERMS`. This is invariant 41 restated: the check exists to catch invented specifics, and every false alarm spends its credibility.
57. **The grounding contract depends on the INTENT, and applying one contract to all of them answers nothing.** For a question about what IS, the sources are the answer and stopping when they lack it is correct. For a question about what SHOULD BE — "what features can we add to this page so users engage and give first-party data" — the sources are the SITUATION and the recommendations are the model's job. Under the strict rules the model obeyed perfectly and replied "the provided sources do not contain information on UI/UX principles", on a question that named the exact page. A product page never discusses its own design. `prompts.ADVISORY_INTENTS` selects `_ADVISORY_GROUNDING_RULES`, which forbids that refusal by name. Invariant 39 does not relax: what the subject IS still comes from the context; only the recommendations are free. `how_to` is deliberately NOT advisory — "how do I install X" is a lookup wearing a verb.
58. **Advisory intent is detected deterministically, because the model cannot be trusted with a decision that changes the grounding rules.** `scoring.looks_like_advice_request()` needs both an advisory verb (add, improve, increase, capture…) and an advisory frame ("what can we…", "how do we…", "suggest…", "ideas for…"). The verb alone is too loose — "what does this supplement improve" is a lookup. Widen it only with cases proving lookups stay strict; a false positive licenses invention on a factual question.
59. **The groundedness check measures the wrong thing on an advisory answer.** A recommendation is supposed to introduce words the sources never used — "quiz", "reminder", "carousel" ARE the answer. Checking terms scored a good, page-specific improvement answer at 33% and flagged `dosage`, `instructions`, `interactive`. `check_grounding(..., advisory=True)` keeps only FIGURE claims, because an invented "clinically proven 40% reduction" attached to a real product is a regulatory problem whatever the question was.
60. **`%` cannot carry a trailing `\b`.** The entire unit list sat inside one `(?:...)\b` group; `%` is a non-word character, so `%` followed by a space has no word boundary and the match fails. **No percentage was ever checked** by the groundedness module — and a fabricated clinical percentage is the most damaging claim it exists to catch. Symbol units and alphabetic units need separate alternatives.
61. **Ask a clarifying question only where guessing is genuinely worse than asking.** `scoring.clarifying_question()` fires only when the user wants something produced or recommended AND there is no subject anywhere — no entity, no URL, no capitalised name, nothing on topic in the corpus. With any subject in hand, state an assumption and deliver: a clarifying question the user could have been spared reads as evasion, and this product's whole problem has been answers that do not answer.
62. **`search_query` is the text a DOCUMENT contains, never the user's question reworded.** A search engine matches documents, not questions. "why there are no job calls in year 2026?" produced the query `why are there no job calls in 2026`, which returned a Missouri state jobs board, an SSA disability page and an Oracle recruiting portal; every result failed the relevance gate and the answer fell through to generic general-knowledge advice. Three rules, all in the intent prompt: drop question framing; use the CONVENTIONAL term rather than the user's wording (measured — `job calls 2026` returns EU *funding* calls and a film hotline, while `hiring slowdown 2026 job market trends` returns BambooHR's State of Hiring, the Fed and Goldman Sachs); and for a question about something ABSENT, MISSING or NOT WORKING, search the POSITIVE topic plus an analysis word, because nothing is written about an absence. Verified to generalise on held-out phrasings, with lookups unaffected. **Naive stripping is not the fix** — it made this query worse.
63. **Never let a model put a year in a search query.** With today at 2026, `gpt-oss` date-stamped queries `2024` from its training data on questions that named no year at all. Stale year, stale pages, relevance gate discards them: the same dead end as no search, reached more expensively. The intent prompt now carries today's date, and `scoring.fix_query_year()` deterministically strips any year the user did not ask for that is more than a year off — a year the USER gave is always kept, because "the 2011 World Cup" is a legitimate historical query. Note `_ANY_YEAR_RE` is deliberately named apart from `_YEAR_RE`: reusing that name shadowed the 20xx-only pattern `is_time_sensitive` depends on, whose capturing group then returned "20" instead of "2026", silently disabling the freshness check itself.
64. **A shape rule beats a voice rule, so a shape must never ask for what the voice rules ban.** `_VOICE_RULES` says "never open with a preamble or a summary of what you are about to say"; the `how_to` shape said "one line on what the reader will end up with". The more specific instruction won, and the answer opened "You'll get a concise list of practical ways to earn income while on the road." When adding a shape, check it against the voice block.
65. **An answer that relists its sources has done none of the work.** The sources for a broad question are usually listicles, and copying them out produces a listicle: "how to make money while travelling" returned ten obvious bullets, no figures, no ordering, with paid-survey apps weighted the same as freelancing. Every item was in the sources and the answer was still worthless, because the reader could have read the sources. `_VOICE_RULES` now requires merging what several sources repeat, carrying across every figure/rate/timeframe the sources give, ordering by what actually works, and saying plainly which options are marginal. Same answer, same sources, afterwards: `$10-20/hour`, `$2-40 per 1,000 views`, `$500-2,000 per event`, named platforms, ranked.
66. **Relevance and substance are different properties, and only relevance was ever scored.** A cross-encoder rates "Freelancing can be a great way to earn money while you travel" as highly relevant to a question about earning money while travelling, and it carries no information. Feed eight such chunks to the model and it writes a listicle, because a listicle is all the evidence supports. `retrieval.substance_score()` scores figure density, mid-sentence proper nouns and SEO filler phrasing ("there are many ways to", "read on to"), and `SUBSTANCE_WEIGHT` (0.12) adds it to reranking. Deliberately small: it breaks ties between passages that are already on topic and must never promote an off-topic one, which stays the cross-encoder's decision (invariant 25).
67. **Term-checking an answer with no named subject measures vocabulary, not honesty.** "How to make money while travelling" scored 52% grounded, flagging `marketable`, `freelance`, `graphic`, `design` — ordinary English, no product to misrepresent. The full term check earns its keep only when the question NAMES something the sources describe, which is where an invented ingredient, market or approval does real damage (invariant 39). `rag_core` decides with `retrieval.name_tokens(query)` — structural, no plumbing, consistent with invariant 51 — and falls back to figures-only otherwise. Figures are always checked: a fabricated rate is a fabricated rate.
68. **A refusal is not an answer, and only the generator can tell.** The relevance gate can pass chunks that merely SHARE VOCABULARY with the question: query-driven indexing had filled the corpus with pages matching "girl", "psychology" and "momos" — a grief blog, an anime-feminism essay, an Instagram post — local similarity scored 0.784, the gate said yes, and the model correctly reported that none of them answered it. That refusal then WAS the answer: 92 characters with eight irrelevant sources attached. `_looks_like_refusal` inspects the opening (`_REFUSAL_PEEK_CHARS`, held back so the swap is still possible) and falls through to general knowledge per invariant 26. Only SHORT output counts — a thorough answer that notes one missing detail is still an answer.
69. **Every path that can emit a URL must go through `_sanitize_citations` AND declare its sources.** Two leaks found by the eval, both invariant-68 violations the unit tests could not see. The knowledge-graph path yielded `kg_direct` raw, so it printed a citation while recording ZERO sources — sourced-looking answer, nothing to check it against. And the sanitizer only ever inspected URLs inside brackets, so a BARE url in prose was never checked at all: a campaign plan cited `https://shorturl.at/U5LZI`, a link shortener the pipeline has never fetched. Bare-URL stripping holds back the text after the last whitespace, because a URL splits across streaming chunks.
70. **Region has to reach the PROMPT, not just the search.** Google's `gl` biases which pages come back; it does nothing about how the answer is written. A user in India asked a question that named no country and got a UK answer — right topic, wrong currency, wrong regulator, wrong availability. `USER_COUNTRY` supplies the default market, `scoring.region_for()` lets a country NAMED in the question override it (someone in India asking about the US means it), and `prompts.region_rule()` tells the model to use that market's currency and rules and to say so rather than silently substituting another. It matters most on the general-knowledge path: with no sources, the prompt is the only thing holding the answer to the right market. `USER_COUNTRY` ships EMPTY — the product cannot know where it is deployed (invariant 52).
71. **A URL inside pasted CODE is data, not a destination.** Invariant 35 is about a user POINTING at a site; a hostname in a config file is neither. Observed: a user pasted a `next.config.js` containing `hostname: '**.example.com'` and asked how to speed up their site — the pipeline crawled that company's marketing pages and answered a webpack question from product brochures, citing them as sources. It escaped TWICE — first a hostname in a `next.config.js` object literal, then `src="https://cdn.example.com/pixel.js"` in JSX, which walked past the first fix because markup uses `=` where an object uses `:`. Span detection alone is not enough: a span built from CONSECUTIVE code-looking lines breaks on the first line that does not match, and markup produces those constantly. So there are two layers — `scoring.code_spans()` for fenced and unfenced blocks, and a whole-message gate: when `looks_like_code()` is true, a URL counts only if its LINE reads as prose and the URL is not wrapped in quotes. A quoted URL is a string literal; in prose people paste bare addresses. A URL in the PROSE alongside code still counts.
72. **The TLD pattern needs a right-hand boundary, and file extensions are not domains.** Without `(?![a-z0-9-])` after the TLD, `co` matched inside `config`: `next.config.js` became `next.co`, and so did `total.income` -> `total.in`, `x.commerce` -> `x.com`, `test.development` -> `test.dev`. Any prose containing such a word could trigger a crawl. `_FILE_EXT_RE` is needed as well, because several extensions ARE real TLDs (`.dev`, `.app`, `.io`, `.sh`) and the boundary rule alone lets `webpack.dev.js` through.
73. **Pasted code is CONTEXT; the prose is the QUESTION.** Embedding sixty lines of JavaScript puts the query vector somewhere unrelated to what was asked, and sending it to a search engine is worse. `strip_code()` feeds retrieval, intent detection and search; `query` stays intact so the model still sees the code. `code_technologies()` then names what to search FOR — dependencies from import/require plus the config filename — because a question that pastes code is a question about the technology in it. Only the FIRST technology is added to the search query, so its ordering decides what gets searched: config filenames first, then dependency roots ranked by IMPORT FREQUENCY — a framework is imported from repeatedly (`next/dynamic`, `next/script`) while a utility appears once. Prepending a plugin (`next-intl`) to a performance question returned a localization tutorial. Two traps in extraction: `@/styles/main.scss` is a bundler path alias with an EMPTY scope, not a scoped package, and `import dynamic from 'next/dynamic'` names `next` — capturing the identifier yields the local variable `dynamic`.
74. **Unsourced advice about a framework must own its uncertainty.** APIs deprecate, and a confident wrong option costs an afternoon. Answering a Next.js question from memory produced three authoritative-sounding errors at once: use `domains` *instead of* `remotePatterns` (backwards — `domains` is the deprecated one), enable HTTP/2 Server Push (removed from Chrome in 2022), and `compress: { brotli: true }`, which is not a real option. Rule 7 of `general_knowledge_prompt` requires naming the version, preferring options it is confident are current, and marking the rest '(verify against the current docs)'.
75. **Google CSE's 100 queries/day is a SECOND ceiling, and it fails silently.** Alongside the 200,000 LLM tokens/day (invariant 32), every web-routed question spends one search — and past the cap Google simply returns nothing, so each downstream stage reports "nothing relevant found" as though the web had no answer. `utils.web_search()` tries Google then falls back to DuckDuckGo (`ddgs`, no API key, no quota). Measured on the same queries: DDG returned nextjs.org's OFFICIAL DOCS first for a Next.js question in 1.2s where Google returned blog posts. `SEARCH_PROVIDER` selects auto/google/duckduckgo; `ddgs` is optional and degrades to [] (invariant 7).
76. **The relevance gate judges "does this ANSWER the question", which is the wrong test for reference material.** Measured on a Next.js question whose search had just returned the perfect source — `nextjs.org/docs/.../next-config-js`, ranked first, fetched cleanly: the official docs scored **-1.87 and were REJECTED at threshold 0.0**, while unrelated local chunks scored -5.90. The answer then fell through to model memory, which is exactly where the deprecated-API advice comes from. -1.87 also sits ABOVE the worst measured off-topic score (-2.32, invariant 25), so it was never off-topic — the threshold was wrong for this class. `CE_RELEVANCE_MIN_ADVISORY` (-3.5) applies to ADVISORY_INTENTS and admits documentation while still rejecting the -5.9 case. This is invariant 36 generalised: content ABOUT the subject is the evidence, even when it does not read like a direct answer.
77. **Chunk by TOKENS, never by characters — the embedding model truncates silently.** Measured on the live store with `chunk_size=2000` characters and bge-base (512-token limit): **278 of 1810 chunks (15%) were over, the longest at 998 tokens.** Nothing anywhere reported it. The chunk is stored whole, so it looks complete in Chroma and reads complete in the context block — but the VECTOR only ever saw the first 512 tokens, so retrieval could not find that chunk by anything in its second half. A character budget cannot express this: tokens-per-character varies with prose, code, tables and CJK. `factory.get_text_splitter()` splits with the embedding model's own tokenizer at `CHUNK_TOKENS` (85% of `EMBED_MAX_TOKENS`, leaving room for the contextual header of invariant 44). **`EMBED_MAX_TOKENS` must be updated whenever `EMBEDDING_CONFIG` changes** — bge-base is 512, nomic-embed-text-v1.5 and bge-m3 are 8192.
78. **The task_request override must cover `how_to` and `recommendation`.** A production request phrased as a procedure is still a production request. Observed: "we have to plan online digital campaign for NAT B product of Mega we care, how we can proceed it?" classified as `how_to`, which was NOT in the override list — so the deterministic research-the-SUBJECT path (invariant 38) never ran. It searched *"how to plan an online digital campaign"* and returned Harvard Business School, Adobe and GoDaddy marketing blogs; the plan then described the product using a competitor's plant-based positioning taken from unilever.com. `looks_like_task_request` requires a production verb AND a deliverable noun, so "how do I install Python" is unaffected.
79. **A single character can be the whole product name.** `subject_of_task` dropped tokens shorter than two characters, turning **"NAT B" into "NAT"** — a different product. Keep a one-character token when it is a DESIGNATION (uppercase or a digit): the B in NAT B, the C in Nat C, the 3 in Omega 3. Also strip a trailing category noun from the entity ("NAT B product" -> "NAT B"), and keep the "we" inside "Mega We Care" — the PHRASE "we have to" is what `_TASK_NOISE` removes, not the word.
80. **Bare invented domains are the most dangerous citation, and `_URL_RE` cannot see them.** It requires `https://` or `www.`, so an address written the way people actually write them walked straight past the stripper: a campaign plan told the reader to build a landing page on **`megawecare.in/natb`** — a domain that does not exist, for a company whose site is `.com`. It reads as a researched detail and would have been typed into a browser. `_strip_bare_urls` now uses `scoring._URL_IN_TEXT_RE`, already hardened against filenames and against TLDs matched inside ordinary words (invariant 72). The region rule also gained "localise CONTENT, never ADDRESSES" — swapping `.com` for `.in` by analogy is fabrication, not localisation.
81. **`OWN_DOMAINS` is invisible until it produces a bad answer, so warn at startup.** It stayed empty for weeks; the cost surfaced only when a campaign plan for the operator's OWN product cited `unilever.com` and a Cambodian regional homepage. Nothing was wrong with the ranking code — it had simply never been told whose site is authoritative. `factory.py` now logs a warning when it is unset.
82. **Advice needs something to be ABOUT, and the intent override must DEMOTE as well as promote.** `advice_request` conflated two different questions: "what should we add to THIS PAGE" has an artifact — the context IS that artifact — while "what should I do to control diabetes" has none. The advisory contract is built for the first: it lowers the relevance bar (inv. 76) and selects a shape that opens by describing what the thing does today. Applied to the second it produced a plan for adding a "Diabetes-Friendly Lifestyle" section to an ibuprofen product page — every step coherent, the whole absurd. Three compounding faults: the model labelled it advice_request and the override only ever PROMOTED, so a wrong label stood unchallenged; the lowered bar admitted an off-topic product page; the shape assumed an artifact. `scoring.has_advice_target()` requires a URL, pasted code, a named thing, or a possessive pointing at one ("our website", "this page"), and `detect_intent_full` demotes to `how_to` without one. **Any intent that changes the grounding contract must be validated in BOTH directions.**
83. **A test must assert the CODE, not the operator's `.env`.** Written twice now — first for `USER_COUNTRY`, then for `OWN_DOMAINS`: both asserted "empty by default" by reading the ambient environment, and both started failing the moment the setting was correctly adopted. A deployment that configures the product is not a failing product. Clear the variable with `monkeypatch.delenv` AND stub `dotenv.load_dotenv`, since `.env` is re-read on every `importlib.reload(config)`.
84. **Never emit a citation that was not retrieved.** Streamed answers go through `_sanitize_citations`, which drops placeholder brackets (`[source]`, `[1]`, `【source】`) and — when given `allowed_urls` — any URL that is not among the actually-retrieved sources. Both failure modes were observed live from `gpt-oss-120b`: it emitted `【source】`, and after that was tightened it cited `vitalishealth.com` when the only retrieved page was a `facebook.com` URL. A confident citation to a page that was never read is worse than no citation. Keep passing `allowed_urls` at every call site.

## Remaining known issues

1. **`_indexed_urls` is a process-local in-memory set** in `utils.py`, so the online and offline processes never share it and it resets on restart. Dedup should come from Chroma metadata.
2. **`knowledge_graph._find_direct_attribute_edge` scans every edge in the graph** on each attribute query — O(E), no index. It also builds the KG with one LLM call per indexed page, which dominates indexing cost.
3. **`factory.py` builds every model as a module-level singleton at import**, and calls `logging.basicConfig` as a side effect. Importing anything loads BGE-large plus a cross-encoder. This is the main obstacle to testing `rag_core`/`indexer` and to running under a multi-worker server.
4. **No structured logging, request IDs, metrics, rate limiting, or auth.** Streamlit `st.error(f"...{e}")` surfaces raw exception text to users.
5. `utils.fetch_page_sync`'s ScrapingBee branch is only reachable when `SCRAPINGBEE_API_KEY` is set, so that path is untested in the default configuration.
6. **The local KB is only as good as the indexer.** If answers are still weak, check that `python indexer.py --watch` is actually running and draining `indexing_queue.txt`; otherwise every query takes the slower web path forever.
7. **Corpus coverage is the ceiling on local answers, and it is the cheapest thing to fix.** Retrieval tuning cannot find what was never indexed. Measured: a 757-chunk store held almost no content from the deployment's own site, so every product question took the slow web path and competed with marketplace listings for its own products. `python indexer.py --site <your-url>` loads a whole catalogue from the sitemap in one pass. **Diagnose before tuning** — `[HYBRID] ... absent from the corpus` in the logs means the answer is missing from the KB, not mis-ranked in it, and no threshold change will help.
8. **The lexical channel is per-query, not a standing index.** It cannot surface a document the dense channel missed entirely and `$contains` never returned; it can only add and reorder within what the two filters find. A standing BM25 index would add real recall, at the cost of rebuilding on every write and holding it in memory in both processes — the same shared-mutable-state problem as `_indexed_urls`.

## Conventions

- `config.py` is the single source of truth. Never hardcode a model name, threshold, or path elsewhere — add it to `config.py` with an env-var override and a default.
- New shared helpers go in `utils.py` and are added to its `__all__`. New model/service construction goes in `factory.py`.
- Answer functions in `rag_core.py` are **generators that yield text chunks**, never returning a full string — the UI depends on streaming. Anything calling them must iterate.
- Every external call (LLM, search, fetch, KG) is wrapped in `try/except` with a degraded fallback; the pipeline is expected to produce *some* answer rather than raise. Preserve that when editing — the Redis call is the one place it was missed.
- **If you change `EMBEDDING_CONFIG["model_name"]`, the existing `chroma_db_prod` directory becomes unreadable** (dimension mismatch). It must be deleted and re-indexed. `factory.get_vector_store` only warns about this.
