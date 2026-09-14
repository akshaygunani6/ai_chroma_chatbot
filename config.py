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

# ---- Model fallback chain -------------------------------------------------
# Rate limits are PER MODEL: a 429 names the model it applies to, and the others
# are still usable. Chaining several therefore multiplies the daily allowance
# instead of sharing one — which is what makes a second question work after the
# first has exhausted the primary model.
#
# Ordered best-first. rag_core tries each in turn, skipping any currently in
# quota cooldown, and only reports failure when every one is unavailable.
#
# Measured on this workload (see the benchmark in the project history):
#   gpt-oss-120b   2.6s, 431 reasoning tokens  - strongest, the default
#   qwen3.8-27b    1.9s, 0 reasoning tokens    - fastest, no reasoning overhead
#   gpt-oss-20b    1.9s, 517 reasoning tokens  - smaller sibling
# qwen3.6-27b is deliberately excluded: it leaks its raw <think> block into the
# answer content.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

def _default_chain():
    chain = [
        {"provider": "groq", "model": os.getenv("LLM_MODEL", "openai/gpt-oss-120b")},
        {"provider": "groq", "model": "qwen/qwen3.8-27b"},
        {"provider": "groq", "model": "openai/gpt-oss-20b"},
    ]
    # OpenRouter has its own separate allowance, so it extends the pool rather
    # than competing with it. Only added when a key is configured.
    #
    # Chosen by benchmarking every free text model on this project's own
    # grounded-ranking task (correct descending order, no leaked reasoning,
    # non-empty output). Results:
    #     minimax/minimax-m3            4.8s   826ch  order ok   <- fastest good
    #     inclusionai/ling-3.0-flash-fin 6.3s  788ch  order ok
    #     minimax/minimax-m2.7          13.2s 1113ch  order ok
    #     nvidia/nemotron-3.5-lightning 49.4s 4086ch  LEAKS "Here's a thinking
    #                                                 process:" into the answer
    #     nvidia/nemotron-3-super-120b  65.4s  184ch  slow and truncated
    #     z-ai/glm-5.2, google/gemma-4-*        HTTP 429 (heavily contended)
    #     thinkingmachines/inkling              HTTP 403 (restricted)
    #     openrouter/free                       empty response
    # Re-run scratch benchmarks before changing this list: free-tier
    # availability and quality shift week to week.
    if OPENROUTER_API_KEY:
        for m in os.getenv(
            "OPENROUTER_MODELS",
            "minimax/minimax-m3:free,"
            "inclusionai/ling-3.0-flash-fin:free,"
            "minimax/minimax-m2.7:free",
        ).split(","):
            m = m.strip()
            if m:
                chain.append({"provider": "openrouter", "model": m})
    # Last in the chain: a small local model is a worse answerer than any of the
    # hosted ones, so it should only serve a live question when every metered
    # allowance is gone — which beats "daily limit reached". Offline jobs pin it
    # explicitly instead of relying on this position.
    if os.getenv("LOCAL_LLM_BASE_URL", "").strip():
        chain.append({"provider": "local",
                      "model": os.getenv("LOCAL_LLM_MODEL", "qwen3.6:8b").strip()})
    return chain

# An OpenAI-compatible endpoint on this machine — Ollama serves one at
# http://localhost:11434/v1, llama.cpp and vLLM the same. It has NO QUOTA, which
# is the whole point: the 200,000 token/day cap (invariant 32) is the binding
# production constraint, and corpus-side generation (FAQ extraction, page
# summaries) has no latency requirement, so it has no business competing with
# live questions for a metered allowance. Opt-in: unset, nothing changes.
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen3.6:8b").strip()

LLM_FALLBACK_CHAIN = _default_chain()

# How long to bench a model after a quota refusal that gives no explicit reset.
QUOTA_COOLDOWN_DEFAULT = float(os.getenv("QUOTA_COOLDOWN_DEFAULT", 120))
# A per-day refusal usually means hours, not minutes; do not keep probing it.
QUOTA_COOLDOWN_DAILY = float(os.getenv("QUOTA_COOLDOWN_DAILY", 60 * 60))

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

# --- Hybrid retrieval (dense + lexical, fused by RRF) ---
# A dense-only search is good at meaning and bad at names. Embeddings place
# "Zyntrix 400", "Zyntrix 200" and "Zyntrex" within a hair of each other because they
# ARE semantically near-identical — same brand, same category, same page
# template — so the exact token the user typed, the one thing that distinguishes
# them, is precisely what gets smoothed away. The lexical channel restores it.
# Set HYBRID_RETRIEVAL=0 to fall back to dense-only.
HYBRID_RETRIEVAL = os.getenv("HYBRID_RETRIEVAL", "1").lower() not in ("0", "false", "no")

# How many exact-match terms to scan for. Chroma's `$contains` is a linear scan,
# so this stays small; `retrieval.lexical_query_terms` picks the distinctive
# ones and drops catalogue-wide filler ("product", "health", "tablet").
LEXICAL_QUERY_TERMS = int(os.getenv("LEXICAL_QUERY_TERMS", 3))
LEXICAL_RETRIEVAL_K = int(os.getenv("LEXICAL_RETRIEVAL_K", 20))

# A term appearing in more than this fraction of the corpus is not a key — it
# cannot separate one chunk from another. Measured from the corpus at query
# time rather than declared in a word list, because "which words are too
# common" is a property of the DATA, not of English: "supplement" is filler in
# a pharmacy catalogue and a strong key in a news corpus. Whatever you index,
# this tunes itself. 0.40 is deliberately permissive — the aim is to reject
# words that are genuinely everywhere, not to second-guess the ranking.
LEXICAL_MAX_DF = float(os.getenv("LEXICAL_MAX_DF", 0.40))

# How far to re-scan when the cheap probe was INCONCLUSIVE. `$contains` is a
# raw substring filter, so a probe for "nat" fills up with "national" and
# "international"; the word-boundary re-check then discards all of them and the
# channel concludes the term is absent. Measured on a 2,899-chunk store: the
# first 60 substring hits for "nat" yielded ZERO real matches while the corpus
# held 423 — the precision channel was blind to the names it exists to find.
# Escalation fires only when the window was FULL and nothing survived, i.e.
# only when the cheap answer would have been wrong. Cost is bounded and small:
# 65ms to resolve "nat" completely, against a 20-40s query.
LEXICAL_PROBE_MAX = int(os.getenv("LEXICAL_PROBE_MAX", 2000))

# Tie-break weight towards CONCRETE passages in reranking. Relevance and
# substance are different properties: a cross-encoder rates "X can be a great
# way to earn money while travelling" as highly relevant to a question about
# earning money while travelling, and it carries no information. Feed eight
# such chunks to the model and it writes a listicle, because a listicle is all
# the evidence supports. Deliberately SMALL — this reorders passages that are
# already on topic; it must never promote an off-topic one over a relevant one,
# which remains the cross-encoder's decision (invariant 25). Set 0 to disable.
SUBSTANCE_WEIGHT = float(os.getenv("SUBSTANCE_WEIGHT", 0.12))

# Freshness, applied ONLY to time-sensitive questions.
# Every chunk has carried an `indexed_at` timestamp since the beginning and
# nothing ever read it: for "top gaining stocks today", a passage captured
# three weeks ago and one captured this morning scored identically. The corpus
# had what it needed to prefer the fresher one and discarded it.
# Deliberately conditional — for "what is the dosage of X" the older chunk is
# just as true, and preferring recency there would be noise. `is_time_sensitive`
# already makes exactly this distinction (invariant 20).
FRESHNESS_WEIGHT = float(os.getenv("FRESHNESS_WEIGHT", 0.15))
# Age at which a chunk scores half. 30 days suits a catalogue; drop it to 7 for
# a news or markets deployment.
FRESHNESS_HALF_LIFE_DAYS = float(os.getenv("FRESHNESS_HALF_LIFE_DAYS", 30))

# Build knowledge-graph triples while indexing. One LLM call PER PAGE, so a
# bulk run of 200 pages is 200 calls against a 200,000 token daily cap — enough
# to leave nothing for answering questions. Turn it off for the initial load of
# a large site, then back on for incremental indexing. Retrieval does not
# depend on the graph (invariant 7); it is a precision layer on top.
# `indexer.py --no-kg` sets this for a single run.
INDEX_BUILD_KG = os.getenv("INDEX_BUILD_KG", "1").lower() not in ("0", "false", "no")

# How old an indexed page may be before `indexer.py --refresh` re-checks it.
# A knowledge base is a cache of someone else's website, and nothing noticed
# when the original changed: a product page whose dosage, pack size or claims
# were updated kept answering from the old text indefinitely — confidently
# sourced and wrong, the hardest kind of error to spot. Refreshing is cheap
# because an UNCHANGED page costs one fetch and a metadata touch; only a
# changed page pays to re-embed.
INDEX_MAX_AGE_DAYS = int(os.getenv("INDEX_MAX_AGE_DAYS", 14))

# How many pages of a PDF to read. A 400-page regulatory filing would dominate
# the corpus and most of it answers nothing; the front matter carries the
# product facts. Raise it for reference manuals.
PDF_MAX_PAGES = int(os.getenv("PDF_MAX_PAGES", 60))

# RRF fusion weights. Dense is weighted higher because it is the channel that
# generalises: it answers paraphrased questions the lexical channel cannot see
# at all. Lexical is the corrective, not the primary. Both channels agreeing on
# a chunk still beats either one ranking it first, which is the discrimination
# the fusion exists to make.
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", 1.0))
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", 0.6))

# Web/site page chunking. Larger than the old hardcoded 1500/200 would suggest
# is safe because MAX_CONTEXT_CHARS, not chunk size, is what bounds the prompt —
# and a chunk that splits a dosage table across two pieces loses the row that
# made it worth retrieving.
WEB_CHUNK_SIZE = int(os.getenv("WEB_CHUNK_SIZE", 1500))
WEB_CHUNK_OVERLAP = int(os.getenv("WEB_CHUNK_OVERLAP", 200))

# --- Chunking is measured in TOKENS, not characters ---
# The embedding model truncates silently at its sequence limit. Measured on the
# live store with 2000-character chunks and bge-base (512 tokens): 278 of 1810
# chunks (15%) were over, the longest at 998 tokens — so half of that chunk's
# text never reached the vector, and nothing anywhere reported it. Characters
# cannot express this budget: tokens-per-character varies with prose, code,
# tables and CJK.
#
# EMBED_MAX_TOKENS must match the model in EMBEDDING_CONFIG:
#   BAAI/bge-base-en-v1.5   512
#   intfloat/e5-base-v2     512
#   nomic-ai/nomic-embed-text-v1.5  8192
#   BAAI/bge-m3             8192
EMBED_MAX_TOKENS = int(os.getenv("EMBED_MAX_TOKENS", 512))
# 85% of the limit, leaving room for the contextual header prepended at index
# time (invariant 44) without pushing the chunk over.
CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", 0)) or int(EMBED_MAX_TOKENS * 0.85)
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", 64))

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
#     who is the CEO of Vitalis Health   +5.10   on topic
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

# A LOWER bar for advisory questions ("what should we add", "how do we improve").
#
# The cross-encoder is trained to judge "does this passage ANSWER this
# question". Reference documentation does not: it supplies the facts an answer
# is built from, and scores low for exactly that reason. Measured on a Next.js
# question whose search had just returned the perfect source —
# `nextjs.org/docs/.../next-config-js`, ranked first, fetched cleanly:
#
#   the official Next.js config docs      -1.87   REJECTED at threshold 0.0
#   unrelated local corpus chunks         -5.90   correctly rejected
#
# So the gate discarded the vendor's own documentation and the answer fell
# through to model memory — which is where the deprecated-API advice comes from.
# -1.87 also sits ABOVE the worst measured off-topic score (-2.32, invariant
# 25), so it was never off-topic; the threshold was simply wrong for this class.
# -3.5 admits reference material while still rejecting the -5.9 case.
#
# This is invariant 36 generalised: content ABOUT the thing being asked about is
# the evidence, even when it does not read like a direct answer.
CE_RELEVANCE_MIN_ADVISORY = float(os.getenv("CE_RELEVANCE_MIN_ADVISORY", -3.5))

# The gate on what enters the CORPUS. It matters more than any query-time
# threshold: a page admitted here can be retrieved and cited for years, and
# nothing downstream re-examines whether it should have been indexed at all.
# It replaced `is_relevant_by_vector` at cosine 0.40, which invariant 25 showed
# cannot separate the classes.
#
# Calibrated on the real failure. Scoring the pages that query-driven indexing
# admitted for "psychology why women like momos" against that topic:
#     northernhealth.ca grief blog   -11.11  -10.91  -11.22
#     facebook.com posts             -11.40   -8.49  -11.02
# and legitimate pages against their own topic:
#     a DIFFERENT product's page      -3.01   -2.57   (correctly mild)
#     the product index page          +0.62   +3.30
# -5.0 sits in the gap: it rejects everything from -8.5 down while keeping the
# tangential-but-related chunks that make a real page useful. Deliberately more
# permissive than it could be — indexing nothing is a worse failure than
# indexing loosely, and a page kept out is invisible until someone asks for it.
CE_INDEX_RELEVANCE_MIN = float(os.getenv("CE_INDEX_RELEVANCE_MIN", -5.0))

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
# so trust is stated explicitly and added as a ranking bonus.
#
# These defaults are a domain-neutral STARTING SET: international news wires and
# public health/science bodies, which are reasonable for any deployment. They
# are not a recommendation for any particular sector. Set TRUSTED_DOMAINS in the
# environment to replace them entirely, or EXTRA_TRUSTED_DOMAINS to add to them:
#
#   TRUSTED_DOMAINS="sec.gov,federalreserve.gov"        # replace the defaults
#   EXTRA_TRUSTED_DOMAINS="nseindia.com,amfiindia.com"  # add sector sources
#
# This is the main lever for "answer from sources my client trusts".
_DEFAULT_TRUSTED = {
    # International news wires
    "reuters.com", "apnews.com", "bbc.com", "ft.com", "bloomberg.com", "wsj.com",
    # Public health and science bodies
    "who.int", "nih.gov", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
    "cochrane.org", "mayoclinic.org", "nhs.uk",
}


def _domain_set(raw: str) -> set:
    """Parse a comma/space separated domain list, tolerating scheme and www."""
    out = set()
    for part in re.split(r"[,\s]+", raw or ""):
        d = part.strip().lower()
        d = re.sub(r"^https?://", "", d).split("/")[0]
        d = d[4:] if d.startswith("www.") else d
        if d:
            out.add(d)
    return out


TRUSTED_DOMAINS = (_domain_set(os.getenv("TRUSTED_DOMAINS", ""))
                   or set(_DEFAULT_TRUSTED))
TRUSTED_DOMAINS |= _domain_set(os.getenv("EXTRA_TRUSTED_DOMAINS", ""))

# Domains YOU own. Searching the web for your own products returns resellers,
# marketplace listings and price-comparison pages, and those routinely outrank
# the manufacturer's own page — observed live, with marketplace listings cited
# as sources for a company's own product. Nobody is a better authority on a
# product than whoever makes it, so an owned domain gets the trusted bonus PLUS
# a further boost, and is never demoted by the domain-reliability learner.
#
#   OWN_DOMAINS="example.com,shop.example.com,example.co.ke"
#
# Empty by default: the product cannot know whose deployment it is.
OWN_DOMAINS = _domain_set(os.getenv("OWN_DOMAINS", ""))
TRUSTED_DOMAINS |= OWN_DOMAINS

# Extra ranking weight for a domain you own, on top of TRUSTED_BOOST. Enough to
# put the manufacturer's page above a marketplace listing that has better SEO.
OWN_DOMAIN_BOOST = float(os.getenv("OWN_DOMAIN_BOOST", 0.25))
# Weight of the trusted-source bonus in search ranking. Large enough to lift an
# authoritative page over a well-optimised content farm, small enough that an
# off-topic trusted page cannot beat a clearly relevant one.
TRUSTED_BOOST = float(os.getenv("TRUSTED_BOOST", 0.18))

# Weight of exact product-name matching. Sibling products share a name prefix —
# NOVA C / NOVA-C Ester / NOVA C 1000 / NOVA C Yummy Gummyz — so every similarity
# measure rates them equally and Google's own order decides, which put the Ester
# variant first and produced a campaign for the wrong product. Large enough to
# lift an exact match over a better-ranked sibling; not large enough to beat a
# clearly more relevant page.
NAME_EXACT_BOOST = float(os.getenv("NAME_EXACT_BOOST", 0.30))

WEB_SEARCH_RESULTS = int(os.getenv("WEB_SEARCH_RESULTS", 10))  # Google CSE caps at 10/call
# The market this deployment serves, as an ISO two-letter code ("in", "ke",
# "ph", "gb"...). Most questions name no country — "which stocks are doing
# well", "what is the price" — and with nothing set, search has no region bias
# and the model defaults to a US/UK reading. Observed: a user in India asked a
# question that named no country and got a UK answer.
#
# A country NAMED in the question always overrides this: someone in India
# asking about the US market means it. This is only the default for the
# (common) case where they did not say.
#
#   USER_COUNTRY=in
#
# Empty by default because the product cannot know where it is deployed.
USER_COUNTRY = os.getenv("USER_COUNTRY", "").strip().lower()

# Region bias for search (Google CSE `gl`). Falls back to USER_COUNTRY; set it
# separately only when search should be pinned to a different market from the
# one answers are written for.
SEARCH_COUNTRY = os.getenv("SEARCH_COUNTRY", "").strip().lower() or USER_COUNTRY
# Freshness filter applied only to time-bound questions (Google CSE
# `dateRestrict`: d7 / m3 / y1). Google otherwise favours evergreen articles,
# which cannot contain last month's figures.
SEARCH_DATE_RESTRICT = os.getenv("SEARCH_DATE_RESTRICT", "m6")

# Which web-search provider to use.
#   "auto"        Google first, DuckDuckGo when Google returns nothing. Default.
#   "google"      Google only.
#   "duckduckgo"  DuckDuckGo only — needs NO API key and has no daily quota.
#
# Google CSE allows 100 queries/day free, which is a SECOND ceiling alongside
# the 200,000 LLM tokens/day, and it is hit sooner because every web-routed
# question spends one. Its failure mode is silent: past the cap it returns
# nothing, and every downstream stage reports "nothing relevant found" as
# though the web had no answer. The fallback removes that cliff for free.
# Measured: DuckDuckGo returned nextjs.org's official docs first for a Next.js
# question, in 1.2s, where Google had returned blog posts.
SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "auto").strip().lower()
# How many of the top-ranked search results to actually open and read.
# Answering from Google snippets alone (~160 chars each) was the single
# biggest source of vague/incorrect web answers.
WEB_FETCH_TOP_N = int(os.getenv("WEB_FETCH_TOP_N", 5))
# Readable pages below which _fetch_and_chunk fetches a second wave of search
# results. Data-rich finance/market sites block bots often enough that a single
# batch regularly returns too little to answer from.
WEB_MIN_PAGES = int(os.getenv("WEB_MIN_PAGES", 3))

# A question that RANKS ACROSS PROVIDERS needs many sources; a lookup needs one
# good one. Measured on "which bank has the lowest car loan rate in India":
# Google returned 10 comparison results, the pipeline opened 5, four were
# readable — and since 4 >= WEB_MIN_PAGES the overflow wave never ran, so
# results 6-10 went unopened. No aggregator lists every bank, so the answer
# could only name the two banks that the two surviving pages happened to
# carry. Breadth is the answer here, not ranking: each comparison page covers a
# different subset of the market.
WEB_FETCH_TOP_N_BROAD = int(os.getenv("WEB_FETCH_TOP_N_BROAD", 8))
WEB_MIN_PAGES_BROAD = int(os.getenv("WEB_MIN_PAGES_BROAD", 5))
# ...and reading more pages is wasted if the context then quotes two of them.
# Relevance ranking concentrates: the top 8 chunks came from 2 of the 4 pages
# read. This caps how much any single source can occupy, which MMR cannot
# express — two chunks from one page can be lexically diverse and still leave
# five other pages unread.
BREADTH_MAX_CHUNKS_PER_SOURCE = int(os.getenv("BREADTH_MAX_CHUNKS_PER_SOURCE", 2))
WEB_FETCH_TIMEOUT = int(os.getenv("WEB_FETCH_TIMEOUT", 25))
WEB_MIN_PAGE_CHARS = int(os.getenv("WEB_MIN_PAGE_CHARS", 250))

# --- Reading a site named in the question ---
# A URL in the question is an instruction to read THAT site, not a search term.
# Observed: "how can we engage users on our website https://..." was sent to
# Google, returned nothing relevant, and was answered from general knowledge
# without ever visiting the site in question.
SITE_MODE_ENABLED = os.getenv("SITE_MODE_ENABLED", "true").lower() == "true"
# Pages to read when the question is about the site as a whole. The homepage
# alone cannot answer "what do we sell" or "how do we engage visitors".
SITE_CRAWL_PAGES = int(os.getenv("SITE_CRAWL_PAGES", 8))
# Candidates pulled from the sitemap before fetching; more than we read, so the
# unreachable ones can be skipped without a second discovery pass.
SITE_DISCOVER_LIMIT = int(os.getenv("SITE_DISCOVER_LIMIT", 14))

# --- Snippet-first shortcut ---
# Reading five pages costs 12-30s. For a narrow factual question the answer is
# usually already in the search snippet, and confirming what we can already see
# is latency the user feels on every question.
#
# Safe ONLY because it is verified: the strict extractor must quote its evidence
# VERBATIM from the snippet, otherwise the pipeline falls through to the full
# page read. Snippet-only SYNTHESIS remains banned (invariant 4) — 160
# characters cannot support a written answer. This shortcut extracts a single
# checked fact; it never writes prose from snippets.
SNIPPET_FIRST_ENABLED = os.getenv("SNIPPET_FIRST_ENABLED", "true").lower() == "true"
# Snippets shown to the extractor. Cheap: a handful of ~160-char strings.
SNIPPET_CANDIDATES = int(os.getenv("SNIPPET_CANDIDATES", 8))
# Longer questions carry more conditions than a snippet can satisfy.
SNIPPET_MAX_QUERY_WORDS = int(os.getenv("SNIPPET_MAX_QUERY_WORDS", 14))

# --- Groundedness check ---
# Every other safeguard runs BEFORE the answer exists; this one inspects what was
# actually written. Specific tokens — ingredients, figures, place names — are
# checked against the retrieved text by plain string matching: free, instant, and
# it catches exactly the failures that cost trust here ("silymarin" in a product
# that contains none, "United States" for a market the company does not sell in).
# It cannot catch a fluent lie built from real words, so it is advisory: it
# reports what could not be verified rather than deleting text.
GROUNDING_CHECK_ENABLED = os.getenv("GROUNDING_CHECK_ENABLED", "true").lower() == "true"
# Below this supported-claim ratio the answer carries a visible caution.
# Measured: a fabricated campaign scored 0.22, the same campaign grounded in the
# real product pages scored 0.93.
GROUNDING_MIN_RATIO = float(os.getenv("GROUNDING_MIN_RATIO", 0.75))

# --- Regex ---
# This is only used for very specific attribute checks (like age)
NUMBER_REGEX = re.compile(r"\b(?:\d{1,3}(?:,\d{3})*|\d{4})\b")