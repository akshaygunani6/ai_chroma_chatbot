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

# -----------------------------------------------------------------
# 1. CORE PROVIDER CONFIGURATION
# -----------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CUSTOM_GOOGLE_CX = os.getenv("CUSTOM_GOOGLE_CX")

# --- Detect hardware ---
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# -----------------------------------------------------------------
# 2. MODEL SELECTION (The "Control Panel")
# -----------------------------------------------------------------

EMBEDDING_CONFIG = {
    "provider": "huggingface",  # 'huggingface', 'openai'
    "model_name": os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"),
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

# -----------------------------------------------------------------
# 3. SYSTEM & PIPELINE CONFIGURATION
# -----------------------------------------------------------------

VECTOR_DB_CONFIG = {
    "path": os.getenv("CHROMA_DIR", "./chroma_db_prod"),
    "collection_name": "rag_corpus"
}

INDEXING_QUEUE_FILE = "indexing_queue.txt"

# --- Tunable Thresholds ---
HIGH_CONFIDENCE_THRESHOLD = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", 0.85))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", 0.40))
BEST_SCORE_WEAK = float(os.getenv("BEST_SCORE_WEAK", 0.30))
MAX_CONTEXT_CHUNKS = int(os.getenv("MAX_CONTEXT_CHUNKS", 5))
MAX_TOKENS_CONTEXT = int(os.getenv("MAX_TOKENS_CONTEXT", 1500))
DEDUPLICATION_THRESHOLD = float(os.getenv("DEDUPLICATION_THRESHOLD", 0.15))
LEXICAL_THRESHOLD = float(os.getenv("LEXICAL_THRESHOLD", 0.20))
TOP_LEXICAL_DOCS = int(os.getenv("TOP_LEXICAL_DOCS", 8))
TOP_SIM_TOPIC_THRESHOLD = float(os.getenv("TOP_SIM_TOPIC_THRESHOLD", 0.15))

# --- Regex ---
# This is only used for very specific attribute checks (like age)
NUMBER_REGEX = re.compile(r"\b(?:\d{1,3}(?:,\d{3})*|\d{4})\b")