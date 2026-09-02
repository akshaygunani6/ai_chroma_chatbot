# scoring.py
"""
Pure scoring / normalization helpers.

Deliberately dependency-light: numpy only. Everything here must stay importable
WITHOUT pulling in torch, chromadb, spacy or factory.py, so the retrieval maths
can be unit-tested in milliseconds instead of requiring the whole model stack.
Do not import config, factory or utils from this module.
"""

import logging
import re
from datetime import datetime
from typing import Optional

import numpy as np


# -------------------------
# Chroma score conversion
# -------------------------
def distance_to_similarity(distance) -> float:
    """
    Convert a Chroma score into a cosine similarity in [0, 1] (higher = better).

    langchain_community's `similarity_search_by_vector_with_relevance_scores`
    returns Chroma's RAW distance, not a normalized relevance score, and
    Chroma's default "l2" space returns the SQUARED euclidean distance. Because
    EMBEDDING_CONFIG sets normalize_embeddings=True, stored vectors are unit
    length, so:

        d = ||a - b||^2 = 2 - 2*cos(a, b)   =>   cos = 1 - d/2

    Comparing the raw distance against a similarity threshold inverts the test.
    That bug made "local knowledge is weak -> search the web" fire on the *best*
    local matches while unrelated chunks were treated as strong hits.

    Non-numeric or NaN input yields 0.0 (treated as "no match") rather than
    raising, so a malformed score degrades routing instead of failing a query.
    """
    try:
        d = float(distance)
    except (TypeError, ValueError):
        return 0.0
    if d != d:  # NaN
        return 0.0
    return max(0.0, min(1.0, 1.0 - (d / 2.0)))


def normalize_scores(arr) -> np.ndarray:
    """
    Min-max normalize to [0, 1].

    Caller beware: after this the worst element is always 0.0 and the best is
    always 1.0, regardless of absolute quality. Never apply an absolute
    threshold to the output — use it only for ranking or for blending two score
    families onto a common scale.
    """
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return arr
    mn, mx = float(np.min(arr)), float(np.max(arr))
    if mx - mn < 1e-9:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn + 1e-12)


# -------------------------
# Intent taxonomy
# -------------------------
# The router in rag_core.py dispatches on these exact strings, so any label
# outside this set silently degrades to "open_question".
INTENT_TYPES = (
    "attribute_lookup",   # one specific fact about one entity ("X's CEO", "how old is X")
    "fact_lookup",        # a short standalone fact, not tied to one named entity
    "definition",         # "what is X", "explain X"
    "comparison",         # "X vs Y", "which is better"
    "recommendation",     # "best X", "which X should I pick"
    "news_query",         # recent events, "latest", "today"
    "how_to",             # procedural / instructions for the user to follow
    "task_request",       # "write/draft/plan/create X for me" — produce a deliverable
    "open_question",      # everything else / broad discussion
)

# Labels the LLM commonly emits, mapped onto the canonical set.
_INTENT_ALIASES = {
    "attribute": "attribute_lookup",
    "attribute_query": "attribute_lookup",
    "entity_attribute": "attribute_lookup",
    "factoid": "fact_lookup",
    "fact": "fact_lookup",
    "define": "definition",
    "explanation": "definition",
    "explain": "definition",
    "compare": "comparison",
    "comparative": "comparison",
    "recommend": "recommendation",
    "suggestion": "recommendation",
    "advice": "recommendation",
    "news": "news_query",
    "latest_news": "news_query",
    "realtime": "news_query",
    "procedure": "how_to",
    "howto": "how_to",
    "instruction": "how_to",
    "task": "task_request",
    "creative": "task_request",
    "creation": "task_request",
    "generation": "task_request",
    "draft": "task_request",
    "write": "task_request",
    "plan": "task_request",
    "planning": "task_request",
    "advisory": "task_request",
    "consulting": "task_request",
    "open": "open_question",
    "general": "open_question",
    "other": "open_question",
}


# Words a model sometimes returns as an "attribute" that are not properties of
# anything. `attribute='which'` on "which fund is best..." made the router treat
# an open recommendation as a one-fact lookup, capping the answer at two
# sentences and skipping the web.
_NON_ATTRIBUTES = {
    "which", "what", "who", "where", "when", "why", "how", "best", "top",
    "good", "better", "more", "most", "list", "any", "some", "the", "a", "an",
    "it", "them", "thing", "things", "info", "information", "details", "data",
    "return", "returns",  # too generic to extract as a single value on their own
}

# Stripped only from the FRONT of a multi-word attribute. Deliberately narrower
# than _NON_ATTRIBUTES: "return" alone is not an attribute, but "return rate" is,
# so stripping every rejected word greedily turned it into "rate".
_LEADING_STOPWORDS = {
    "which", "what", "who", "where", "when", "why", "how", "the", "a", "an",
    "best", "top", "good", "better", "most", "any", "some",
}


def clean_attribute(attribute: Optional[str]) -> Optional[str]:
    """
    Return a usable attribute name, or None.

    An attribute must name a property that can hold one value ("CEO", "date of
    birth", "market cap"). Question words and superlatives are not attributes;
    treating them as one sends an open-ended question down the single-fact path.
    """
    if not attribute or not isinstance(attribute, str):
        return None
    cleaned = attribute.strip().strip("?.,:;").lower()
    if not cleaned or cleaned in _NON_ATTRIBUTES:
        return None
    # "which fund", "what price" -> strip the leading question word
    parts = cleaned.split()
    while parts and parts[0] in _LEADING_STOPWORDS:
        parts.pop(0)
    if not parts:
        return None
    if len(parts) > 6:          # a sentence, not an attribute
        return None
    return " ".join(parts)


# Explicit time references. A question naming a month, a recent year, or a
# relative period cannot be answered from a static corpus, however well the
# local index happens to match it.
_MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
           r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_RELATIVE = (r"today|tonight|yesterday|now|currently|current|latest|newest|recent(?:ly)?|"
             r"live|breaking|upcoming|so far|right now|as of|this (?:week|month|year|quarter)|"
             r"last (?:week|month|year|quarter)|past (?:week|month|year|quarter)|"
             r"ytd|q[1-4]\b")

_TEMPORAL_RE = re.compile(rf"\b(?:{_MONTHS}|{_RELATIVE})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


# "help me create a campaign", "write me an email", "draft a strategy" — the user
# wants a DELIVERABLE produced, not a fact retrieved. Without this the request
# lands in attribute_lookup, whose shape caps the answer at two sentences: a
# request for a marketing campaign came back as two lines of generic advice.
_TASK_VERBS = r"create|make|write|draft|build|design|plan|prepare|generate|compose|outline|develop"
_DELIVERABLES = (r"campaign|strategy|plan|proposal|roadmap|outline|template|script|"
                 r"copy|email|post|caption|itinerary|curriculum|agenda|brief|pitch|"
                 r"blog|article|newsletter|ad|advertisement|content calendar")

_TASK_RE = re.compile(
    rf"\b(?:help\s+me\s+(?:with\s+|to\s+)?(?:{_TASK_VERBS})"
    rf"|(?:can|could|would)\s+you\s+(?:please\s+)?(?:{_TASK_VERBS})"
    # Up to three modifiers between the article and the noun:
    # "draft a social media strategy", "write me a short launch email".
    rf"|(?:{_TASK_VERBS})\s+(?:me\s+)?(?:an?|the|some|my)\s+(?:\w+\s+){{0,3}}(?:{_DELIVERABLES})"
    rf"|give\s+me\s+(?:an?|the|some)\s+(?:{_DELIVERABLES})"
    rf"|\b(?:{_DELIVERABLES})\s+for\b)",
    re.IGNORECASE,
)


def looks_like_task_request(query: str) -> bool:
    """True when the user asks for something to be PRODUCED, not looked up."""
    if not query or not isinstance(query, str):
        return False
    return bool(_TASK_RE.search(query))


def is_time_sensitive(query: str, current_year: Optional[int] = None) -> bool:
    """
    True when the question is bound to a point in time.

    Deterministic, because the LLM's own `requires_realtime` flag is unreliable:
    it returned false for "best mutual funds ... in July Month 2026", so a query
    about a specific recent month was answered from a static knowledge base.

    A year only counts as time-sensitive when it is recent — "the 2011 World
    Cup" is a settled historical fact, "returns in 2026" is not.
    """
    if not query or not isinstance(query, str):
        return False
    if _TEMPORAL_RE.search(query):
        return True
    year_now = current_year or datetime.now().year
    for match in _YEAR_RE.findall(query):
        if int(match) >= year_now - 1:
            return True
    return False


# Country hints in a question, mapped to Google CSE's `gl` code. Without this a
# query about Indian mutual funds returned Vanguard and Forbes — US pages that
# match the words but cannot answer the question.
_COUNTRY_HINTS = {
    "in": ("india", "indian", "nse", "bse", "sensex", "nifty", "rupee", "rbi",
           "sebi", "amfi", "mumbai", "delhi", "bengaluru", "inr"),
    "us": ("usa", "u.s.", "united states", "america", "american", "nasdaq",
           "s&p 500", "dow jones", "sec filing"),
    "gb": ("uk", "u.k.", "britain", "british", "england", "ftse", "hmrc"),
    "au": ("australia", "australian", "asx"),
    "ca": ("canada", "canadian", "tsx"),
    "sg": ("singapore", "sgx"),
    "ae": ("uae", "dubai", "abu dhabi"),
}


def detect_country(query: str) -> Optional[str]:
    """
    Two-letter region code implied by the question, or None.

    Used to set Google CSE's `gl` parameter so a question about one market is
    not answered from another country's pages.
    """
    if not query or not isinstance(query, str):
        return None
    low = f" {query.lower()} "
    for code, hints in _COUNTRY_HINTS.items():
        for h in hints:
            if f" {h} " in low or f" {h}." in low or f" {h}," in low:
                return code
    return None


def normalize_intent(raw: Optional[str]) -> str:
    """Coerce whatever the LLM returned into exactly one of INTENT_TYPES."""
    if not raw or not isinstance(raw, str):
        return "open_question"
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if not key:
        return "open_question"
    if key in INTENT_TYPES:
        return key
    if key in _INTENT_ALIASES:
        return _INTENT_ALIASES[key]
    # Substring fallback for near-miss labels ("definition_query", "comparison2").
    # Requires a reasonably long key: an empty or 1-2 character string is a
    # substring of almost every canonical label and would match spuriously.
    if len(key) >= 4:
        for canonical in INTENT_TYPES:
            if canonical in key or key in canonical:
                return canonical
    logging.debug(f"Unknown intent_type {raw!r} -> open_question")
    return "open_question"
