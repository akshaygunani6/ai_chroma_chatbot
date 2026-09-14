# factory.py
"""
Model & Service Factory.
Reads from config.py and instantiates all the necessary
services (LLMs, Embedders, DBs) for the application.
"""
import logging
import config

# Chroma's telemetry hook is broken across common chromadb/posthog version pairs
# ("capture() takes 1 positional argument but 3 were given") and logs the failure
# at ERROR on every client call, which buries real errors. config.py disables
# telemetry by env var; this silences the logger too, for versions that ignore it.
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

# --- Model & Service Imports ---
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from groq import Groq
try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except Exception:
    CROSS_ENCODER_AVAILABLE = False
try:
    import spacy
    SPACY_AVAILABLE = True
    _spacy_nlp = None
except Exception:
    SPACY_AVAILABLE = False
    _spacy_nlp = None

# -------------------------
# FACTORY FUNCTIONS
# -------------------------

def get_embedding_model():
    """Builds the embedding model from config."""
    logging.info(f"Loading embedding model: provider={config.EMBEDDING_CONFIG['provider']}, model={config.EMBEDDING_CONFIG['model_name']}")
    
    provider = config.EMBEDDING_CONFIG["provider"]
    model_name = config.EMBEDDING_CONFIG["model_name"]
    
    if provider == "huggingface":
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': config.EMBEDDING_CONFIG["device"]},
            encode_kwargs={'normalize_embeddings': config.EMBEDDING_CONFIG["normalize_embeddings"]}
        )
    elif provider == "openai":
        return OpenAIEmbeddings(
            model=model_name,
            api_key=config.EMBEDDING_CONFIG.get("api_key")
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")

def get_text_splitter(chunk_tokens: int = None, overlap_tokens: int = None):
    """
    A splitter that counts TOKENS with the embedding model's own tokenizer.

    Splitting by characters silently truncates. Measured on the live store with
    `chunk_size=2000` characters and BAAI/bge-base-en-v1.5 (512-token limit):

        1810 chunks, median 411 tokens, MAX 998
        278 chunks (15%) over the limit — everything past token 512 discarded

    Nothing reports that. The chunk is stored whole, so it looks complete in
    Chroma and reads complete in the context block, but the VECTOR only ever saw
    the first half — so retrieval cannot find it by anything in the second half.
    A character budget cannot fix this in general, because tokens-per-character
    varies with the text: prose, code, tables and CJK all differ.

    Falls back to character splitting if the tokenizer is unavailable, since an
    approximate chunk is better than no indexing at all (invariant 7).
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    limit = getattr(config, "EMBED_MAX_TOKENS", 512)
    chunk_tokens = chunk_tokens or getattr(config, "CHUNK_TOKENS", 0) or int(limit * 0.85)
    overlap_tokens = (overlap_tokens if overlap_tokens is not None
                      else getattr(config, "CHUNK_OVERLAP_TOKENS", 64))

    try:
        st = getattr(embeddings, "client", None)
        tokenizer = getattr(st, "tokenizer", None)
        if tokenizer is None:
            raise AttributeError("no tokenizer on the embedding model")
        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer, chunk_size=chunk_tokens, chunk_overlap=overlap_tokens)
        logging.info(f"Text splitter: {chunk_tokens} tokens "
                     f"(model limit {limit}), overlap {overlap_tokens}")
        return splitter
    except Exception as e:
        logging.warning(f"Token-aware splitting unavailable ({e}); "
                        f"falling back to characters.")
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_tokens * 3, chunk_overlap=overlap_tokens * 3)


def get_vector_store(embeddings):
    """
    Builds the vector store from config.
    """
    logging.info(f"Loading vector store: path={config.VECTOR_DB_CONFIG['path']}, collection={config.VECTOR_DB_CONFIG['collection_name']}")
    
    # The embedding_function must be the LangChain embeddings object, not a
    # raw model, or Chroma will silently embed with its own default.
    db = Chroma(
        collection_name=config.VECTOR_DB_CONFIG["collection_name"],
        persist_directory=config.VECTOR_DB_CONFIG["path"],
        embedding_function=embeddings,
    )

    # A setting nobody knows about is a setting nobody sets. OWN_DOMAINS stayed
    # empty for weeks, and the cost was invisible until an answer arrived:
    # asked to plan a campaign for the operator's OWN product, the pipeline
    # cited unilever.com and a Cambodian regional homepage, then described the
    # product using a competitor's plant-based positioning. Nothing is wrong
    # with the ranking code — it was simply never told whose site is
    # authoritative. Warn loudly rather than wait for a bad answer.
    if not getattr(config, "OWN_DOMAINS", None):
        logging.warning(
            "OWN_DOMAINS is not set. Searches for your own products will rank "
            "competitors and marketplaces above your own pages. Set it in .env, "
            "e.g. OWN_DOMAINS=yourcompany.com")

    try:
        db.similarity_search_with_score("probe", k=1)
        logging.info("Vector DB probe successful.")
    except Exception as e:
        logging.warning(f"Vector DB probe failed: {e}. This might indicate a dimension mismatch if you changed models.")
        logging.warning("If you changed embedding models, delete the old CHROMA_DIR.")
    
    return db

def get_llm_client():
    """Builds the LLM client from config."""
    logging.info(f"Loading LLM client: provider={config.LLM_CONFIG['provider']}, model={config.LLM_CONFIG['model_name']}")
    
    provider = config.LLM_CONFIG["provider"]
    model_name = config.LLM_CONFIG["model_name"]
    api_key = config.LLM_CONFIG.get("api_key")
    
    if provider == "groq":
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in config/env.")
        return Groq(api_key=api_key)
    elif provider == "openai":
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in config/env.")
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")

def get_llm_clients() -> dict:
    """
    One client per provider named in config.LLM_FALLBACK_CHAIN.

    Both providers speak the OpenAI-compatible `chat.completions.create`
    surface, so rag_core can swap between them by changing only the client and
    the model string. A provider whose key is missing is simply absent from the
    pool rather than raising — the chain then skips its models.
    """
    clients = {}
    for entry in getattr(config, "LLM_FALLBACK_CHAIN", []):
        provider = entry.get("provider")
        if provider in clients:
            continue
        try:
            if provider == "groq":
                if config.GROQ_API_KEY:
                    clients["groq"] = Groq(api_key=config.GROQ_API_KEY)
            elif provider == "openrouter":
                if config.OPENROUTER_API_KEY:
                    from openai import OpenAI
                    clients["openrouter"] = OpenAI(
                        api_key=config.OPENROUTER_API_KEY,
                        base_url=config.OPENROUTER_BASE_URL,
                    )
            elif provider == "openai":
                if config.OPENAI_API_KEY:
                    from openai import OpenAI
                    clients["openai"] = OpenAI(api_key=config.OPENAI_API_KEY)
            elif provider == "local":
                # Ollama / llama.cpp / vLLM all expose the same surface. The
                # api_key is required by the SDK and ignored by the server.
                if config.LOCAL_LLM_BASE_URL:
                    from openai import OpenAI
                    clients["local"] = OpenAI(api_key="not-needed",
                                              base_url=config.LOCAL_LLM_BASE_URL)
        except Exception as e:
            logging.warning(f"Could not build {provider} client: {e}")

    usable = [e["model"] for e in getattr(config, "LLM_FALLBACK_CHAIN", [])
              if e.get("provider") in clients]
    logging.info(f"LLM pool: {len(clients)} provider(s), {len(usable)} model(s) — "
                 + ", ".join(usable))
    return clients


def get_reranker():
    """Builds the reranker from config."""
    if not config.RERANKER_CONFIG["use_cross_encoder"]:
        logging.info("Cross-encoder reranking is DISABLED.")
        return None, False

    if not CROSS_ENCODER_AVAILABLE:
        logging.warning("sentence_transformers package not found. Cross-encoder reranking is DISABLED.")
        return None, False
        
    try:
        logging.info(f"Loading cross-encoder reranker: {config.RERANKER_CONFIG['model_name']}")
        reranker = CrossEncoder(
            config.RERANKER_CONFIG['model_name'],
            device=config.RERANKER_CONFIG['device']
        )
        return reranker, True
    except Exception as e:
        logging.error(f"Failed to load cross-encoder: {e}. Reranking will be disabled.")
        return None, False

def get_spacy_model(model_name: str = "en_core_web_sm"):
    """Lazy-loads the spaCy model."""
    global _spacy_nlp
    if _spacy_nlp:
        return _spacy_nlp
    if not SPACY_AVAILABLE:
        return None
    try:
        _spacy_nlp = spacy.load(model_name)
        return _spacy_nlp
    except Exception:
        try:
            logging.info(f"Downloading spaCy model: {model_name}")
            from spacy.cli import download
            download(model_name)
            _spacy_nlp = spacy.load(model_name)
            return _spacy_nlp
        except Exception:
            logging.warning("spaCy model load failed; spaCy will be unavailable.")
            _spacy_nlp = None
            return None

# -------------------------
# SINGLETONS
# -------------------------

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")

# 1. Embedder
embeddings = get_embedding_model()
EMBEDDING_DIM = len(embeddings.embed_query("test"))

# 2. Vector DB
chroma = get_vector_store(embeddings)

# 3. LLM clients — one per provider in the fallback chain, plus the single
#    primary client kept for backwards compatibility.
llm_client = get_llm_client()
LLM_MODEL_NAME = config.LLM_CONFIG['model_name']
llm_clients = get_llm_clients()

# The chain, filtered to entries we actually have a client for.
LLM_CHAIN = [e for e in config.LLM_FALLBACK_CHAIN if e.get("provider") in llm_clients]
if not LLM_CHAIN:
    # Nothing configured beyond the primary; fall back to it alone so the
    # pipeline behaves exactly as before.
    LLM_CHAIN = [{"provider": config.LLM_CONFIG["provider"], "model": LLM_MODEL_NAME}]
    llm_clients.setdefault(config.LLM_CONFIG["provider"], llm_client)

# 4. Reranker
reranker, USE_CROSS_ENCODER = get_reranker()