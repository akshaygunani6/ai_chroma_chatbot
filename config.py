# config.py
"""
Single Source of Truth.
This is the ONLY file you need to edit to change models,
API keys, paths, and system-wide settings.
"""
import os
import re
import torch
from dotenv import load_dotenv

load_dotenv()

# Silence Chroma's anonymized telemetry. Current chromadb/posthog combinations
# raise "capture() takes 1 positional argument but 3 were given" on every call
# and log it at ERROR, which buries real errors. Must be set before chromadb is
# imported — factory.py imports this module before it imports Chroma.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "False")

# -----------------------------------------------------------------
# 1. CORE PROVIDER CONFIGURATION
# -----------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CUSTOM_GOOGLE_CX = os.getenv("CUSTOM_GOOGLE_CX")
# Optional paid fallback used by utils when httpx is blocked and before Playwright.
SCRAPINGBEE_API_KEY = os.getenv("SCRAPINGBEE_API_KEY")

# --- Detect hardware ---
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# -----------------------------------------------------------------
# 2. MODEL SELECTION (The "Control Panel")
# -----------------------------------------------------------------

# bge-base over bge-large is a measured win on CPU, not a guess:
#   encode/chunk   bge-large 182.6ms   ->   bge-base 18.0ms   (10x faster)
#   top-1 retrieval agreement with bge-large: 100%; top-3: 92%
# Do NOT drop to bge-small or all-MiniLM-L6: both scored only 25% top-1
# agreement, and bge-small ranked a page's navigation bar above the fund table
# on a real query — exactly the failure clean_html exists to prevent.
# CHANGING THIS INVALIDATES chroma_db_prod (1024 vs 768 dims): delete the
# directory and re-index, or every query fails on a dimension mismatch.
EMBEDDING_CONFIG = {
    "provider": "huggingface",  # 'huggingface', 'openai'
    "model_name": os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
    "device": DEVICE,
    "normalize_embeddings": True
}

RERANKER_CONFIG = {
    "use_cross_encoder": os.getenv("USE_CROSS_ENCODER", "true").lower() == "true",
    "model_name": os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    "device": DEVICE
}

LLM_CONFIG = {
    "provider": "groq",  # 'groq', 'openai', 'huggingface_local'
    "model_name": os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
    "api_key": GROQ_API_KEY
}

# gpt-oss is a REASONING model: its internal reasoning tokens are billed against
# max_tokens before a single visible character is emitted. A budget that looks
# generous for the answer alone can be consumed entirely by reasoning, leaving
# delta.content empty and the answer blank. Keep real headroom here.
LLM_MAX_TOKENS_FACTUAL = int(os.getenv("LLM_MAX_TOKENS_FACTUAL", 1600))
LLM_MAX_TOKENS_DETAILED = int(os.getenv("LLM_MAX_TOKENS_DETAILED", 2600))
LLM_MAX_TOKENS_EXTRACT = int(os.getenv("LLM_MAX_TOKENS_EXTRACT", 1200))
# "low" | "medium" | "high" — low cuts reasoning tokens and latency sharply and
# is plenty for grounded extraction/summarisation over supplied context.
# Ignored (and silently retried without) by models that don't support it.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

# -----------------------------------------------------------------
# 3. SYSTEM & PIPELINE CONFIGURATION
# -----------------------------------------------------------------

# chroma_db_base holds the corpus re-embedded with bge-base (768-dim). The older
# chroma_db_prod is 1024-dim (bge-large) and is NOT readable by the current
# model — keep it only until you are satisfied, then delete it.
# A collection's dimension is fixed at creation, so any future embedding-model
# change needs `python migrate_embeddings.py --into <new-dir>` rather than an
# edit here. That re-embeds the stored text instead of re-scraping the web.
VECTOR_DB_CONFIG = {
    "path": os.getenv("CHROMA_DIR", "./chroma_db_base"),
    "collection_name": "rag_corpus"
}

INDEXING_QUEUE_FILE = "indexing_queue.txt"

# --- Tunable Thresholds ---
# NOTE: every *_SIM / *_SCORE threshold below is a TRUE COSINE SIMILARITY in
# [0, 1] where HIGHER = MORE SIMILAR. Chroma returns squared-L2 *distances*,
# so all retrieval code must convert via utils.distance_to_similarity() before
# comparing against these. Do not compare raw Chroma scores to these values.
HIGH_CONFIDENCE_THRESHOLD = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", 0.80))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.40))
BEST_SCORE_WEAK = float(os.getenv("BEST_SCORE_WEAK", 0.45))
MAX_CONTEXT_CHUNKS = int(os.getenv("MAX_CONTEXT_CHUNKS", 8))
MAX_TOKENS_CONTEXT = int(os.getenv("MAX_TOKENS_CONTEXT", 1500))  # legacy, unused
DEDUPLICATION_THRESHOLD = float(os.getenv("DEDUPLICATION_THRESHOLD", 0.05))
# TF-IDF query/doc cosine overlap is naturally low (short query vs long chunk).
# 0.20 was so high that almost every query was flagged "lexically weak" and
# forced to the web, which is a large part of why local answers never surfaced.
LEXICAL_THRESHOLD = float(os.getenv("LEXICAL_THRESHOLD", 0.08))
TOP_LEXICAL_DOCS = int(os.getenv("TOP_LEXICAL_DOCS", 8))
TOP_SIM_TOPIC_THRESHOLD = float(os.getenv("TOP_SIM_TOPIC_THRESHOLD", 0.15))

# --- Retrieval / context budget ---
LOCAL_RETRIEVAL_K = int(os.getenv("LOCAL_RETRIEVAL_K", 30))

# The binding constraint is the provider's tokens-per-minute limit, NOT the
# model's context window. Groq's free tier allows 8000 TPM for gpt-oss-120b, and
# a request is rejected with HTTP 413 when prompt_tokens + max_tokens exceeds it.
# rag_core sizes the context block from this at request time, so raising
# max_tokens automatically shrinks the context rather than blowing the limit.
# Raise LLM_TPM_LIMIT after upgrading the Groq tier.
LLM_TPM_LIMIT = int(os.getenv("LLM_TPM_LIMIT", 8000))
LLM_TPM_HEADROOM = float(os.getenv("LLM_TPM_HEADROOM", 0.85))  # leave slack for the estimate
CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN", 3.6))     # conservative for English prose

MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", 12000))
PER_CHUNK_CHARS = int(os.getenv("PER_CHUNK_CHARS", 2000))

# Maximal Marginal Relevance, applied to the top-ranked slice before the context
# is built. Ranking on relevance alone packs the budget with near-duplicate
# passages about the same few items; MMR trades a little relevance for coverage.
# lambda 0 = pure relevance, 1 = pure diversity.
# lambda 0.45 gave diversity too much weight: it favoured lexically-different
# but less relevant passages, and a "rank foods by protein" answer lost most of
# its figures. 0.25 keeps the relevance order largely intact while still
# breaking up near-duplicate chunks, which is all this needs to do.
MMR_POOL = int(os.getenv("MMR_POOL", 20))
MMR_DIVERSITY = float(os.getenv("MMR_DIVERSITY", 0.25))

# Below this query-to-chunk cosine similarity the retrieved context is treated as
# off-topic, and the answer comes from general knowledge instead — clearly
# labelled as unsourced. Search always returns something, so without this gate a
# question with no good sources is either answered from noise or dead-ends on
# "the sources do not contain this" when a perfectly good general answer exists.
# Observed: "girl psychology why they like to eat momos" retrieved a Reddit
# potty-training thread and a Quora page about K-pop, then listed them as sources.
#
# Calibrated against the live corpus (cross-encoder best score over the selected
# context):
#     best mutual funds SIP india      +9.32   on topic
#     protein rich foods muscle gain   +6.87   on topic
#     who is the CEO of Mega We Care   +5.10   on topic
#     girl psychology / momos          -2.32   OFF topic
#     capital of Mongolia             -11.03   OFF topic
# Zero sits in a 7.4-point gap and is also the natural boundary for ms-marco
# logits (positive = relevant). Note the momos query scores -2.3 rather than -11
# because the corpus does hold food and eating material: related, but it does not
# answer the question. A threshold set from the obviously-unrelated cases alone
# would have let it through.
#
# The gate uses the CROSS-ENCODER score, not embedding cosine. Measured on real
# pairs from this corpus, cosine could not separate the classes at all —
# relevant min 0.548 vs irrelevant max 0.614, i.e. an irrelevant chunk scored
# HIGHER than a relevant one. The cross-encoder separated cleanly:
# relevant min -5.48, irrelevant max -10.50. -8.0 sits in that gap.
# Raise it toward -5 to demand stronger topical match (more general-knowledge
# answers); lower it toward -11 to almost always answer from sources.
CE_RELEVANCE_MIN = float(os.getenv("CE_RELEVANCE_MIN", 0.0))

# --- Live web pipeline ---
# Domains that rarely carry the structured facts these questions need, and that
# usually block automated fetching anyway — so they burn a fetch slot and return
# nothing. Penalised in ranking rather than blocked outright: a LinkedIn or
# Facebook company page did once supply a correct CEO answer, so they must stay
# reachable when nothing better exists.
LOW_VALUE_DOMAINS = {
    "instagram.com", "tiktok.com", "pinterest.com", "youtube.com", "youtu.be",
    "x.com", "twitter.com", "play.google.com", "apps.apple.com",
    "quora.com", "slideshare.net", "scribd.com",
}
# Softer penalty: sometimes genuinely useful, often not.
WEAK_DOMAINS = {"reddit.com", "facebook.com", "linkedin.com", "medium.com"}

# Primary, regulatory and established reference sources. Relevance scoring cannot
# infer authority — a content-farm page can out-match a regulator's own filing —
# so trust is stated explicitly and added as a ranking bonus. Extend this per
# deployment: it is the main lever for "answer from sources my client trusts".
TRUSTED_DOMAINS = {
    # India — markets & regulators
    "nseindia.com", "bseindia.com", "sebi.gov.in", "rbi.org.in", "amfiindia.com",
    "valueresearchonline.com", "moneycontrol.com", "morningstar.in",
    "economictimes.indiatimes.com", "livemint.com", "business-standard.com",
    # Global reference
    "reuters.com", "bloomberg.com", "ft.com", "wsj.com", "apnews.com", "bbc.com",
    "morningstar.com", "investopedia.com",
    # Health / science
    "who.int", "nih.gov", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
    "mayoclinic.org", "clevelandclinic.org", "cochrane.org", "nhs.uk",
}
# Weight of the trusted-source bonus in search ranking. Large enough to lift an
# authoritative page over a well-optimised content farm, small enough that an
# off-topic trusted page cannot beat a clearly relevant one.
TRUSTED_BOOST = float(os.getenv("TRUSTED_BOOST", 0.18))

WEB_SEARCH_RESULTS = int(os.getenv("WEB_SEARCH_RESULTS", 10))  # Google CSE caps at 10/call
# Region bias for search (Google CSE `gl`). Left blank so it is inferred per
# query from the wording; set it to pin every search to one market.
SEARCH_COUNTRY = os.getenv("SEARCH_COUNTRY", "").strip().lower()
# Freshness filter applied only to time-bound questions (Google CSE
# `dateRestrict`: d7 / m3 / y1). Google otherwise favours evergreen articles,
# which cannot contain last month's figures.
SEARCH_DATE_RESTRICT = os.getenv("SEARCH_DATE_RESTRICT", "m6")
# How many of the top-ranked search results to actually open and read.
# Answering from Google snippets alone (~160 chars each) was the single
# biggest source of vague/incorrect web answers.
WEB_FETCH_TOP_N = int(os.getenv("WEB_FETCH_TOP_N", 5))
# Readable pages below which _fetch_and_chunk fetches a second wave of search
# results. Data-rich finance/market sites block bots often enough that a single
# batch regularly returns too little to answer from.
WEB_MIN_PAGES = int(os.getenv("WEB_MIN_PAGES", 3))
WEB_FETCH_TIMEOUT = int(os.getenv("WEB_FETCH_TIMEOUT", 25))
WEB_MIN_PAGE_CHARS = int(os.getenv("WEB_MIN_PAGE_CHARS", 250))

# --- Regex ---
# This is only used for very specific attribute checks (like age)
NUMBER_REGEX = re.compile(r"\b(?:\d{1,3}(?:,\d{3})*|\d{4})\b")