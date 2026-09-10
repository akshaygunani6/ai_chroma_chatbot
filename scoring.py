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
import datetime as _dt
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
    "advice_request",     # "what should we add / how can we improve X" — recommend changes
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
# Asking what to CHANGE about something is not asking what it IS. The detector
# only knew how to spot artifact production ("write a campaign"), so
# "what UI/UX features can we add to this page so users engage and give us
# first-party data" classified as a lookup — and the answer became "the provided
# sources do not contain information on UI/UX principles". The question was
# clear, the page was retrieved, and the reply answered nothing.
#
# Two halves, both needed: an advisory VERB (add, improve, increase...) and an
# advisory FRAME ("what can we...", "how do we...", "suggest...", "ideas for").
# The verb alone is too loose — "what does this product improve" is a lookup.
_ADVICE_VERBS = (r"add|improve|increase|boost|drive|grow|raise|enhance|optimi[sz]e|"
                 r"change|fix|refine|redesign|revamp|rework|strengthen|expand|"
                 r"introduce|implement|include|incorporate|capture|collect|convert|"
                 r"engage|retain|attract|encourage|reduce|streamline|simplify")

_ADVICE_RE = re.compile(
    r"\b(?:"
    # "what/which ... can/should/could we add", "how can we improve"
    rf"(?:what|which|how|where)\b[^?]{{0,80}}?\b(?:can|could|should|shall|might|do|"
    rf"would)\s+(?:i|we|you|they|one)\b[^?]{{0,40}}?\b(?:{_ADVICE_VERBS})\b"
    # "how to improve engagement", "ways to increase signups"
    rf"|(?:how\s+to|ways?\s+to|steps?\s+to|tips?\s+(?:to|for)|ideas?\s+(?:to|for)|"
    rf"options?\s+(?:to|for))\s+(?:\w+\s+){{0,3}}?(?:{_ADVICE_VERBS})\b"
    # "suggest / recommend / advise ..."
    r"|(?:suggest|recommend|advise|propose)\b"
    # "what features/functionality/changes should ..." — the noun carries it
    r"|what\s+(?:\w+\s+){0,2}(?:features?|functionalit(?:y|ies)|improvements?|"
    r"changes?|enhancements?|additions?|ideas?|suggestions?|recommendations?|"
    r"options?|opportunities)\b"
    # "we can add X", "we should include Y" — declarative advisory framing
    rf"|\b(?:we|i)\s+(?:can|could|should|might)\s+(?:{_ADVICE_VERBS})\b"
    r")",
    re.IGNORECASE,
)


def looks_like_advice_request(query: str) -> bool:
    """
    Is this asking what to CHANGE, rather than what something IS?

    The distinction decides the grounding contract, which is why it cannot be
    left to the model: for a lookup the sources ARE the answer and refusing when
    they lack it is correct; for advice the sources are the situation and
    refusing on those grounds answers nothing. Getting this backwards produced
    "the provided sources do not contain information on UI/UX principles" for a
    question that supplied the exact page to advise on.

    Deterministic, so it cannot drift under quota or model changes.
    """
    q = (query or "").strip()
    if not q:
        return False
    return bool(_ADVICE_RE.search(q))


# Distinct from _YEAR_RE above, which is 20xx-only WITH a capturing group that
# is_time_sensitive depends on. Reusing that name here shadowed it and made
# findall return "20" instead of "2026", silently breaking time-sensitivity
# detection — the check that decides whether a question needs fresh data at all.
_ANY_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def fix_query_year(search_query: str, original_query: str,
                   current_year: Optional[int] = None) -> str:
    """
    Strip a year the model invented, so a search is not sent into the past.

    Models date-stamp queries from their training data. Measured on this
    pipeline with today at 2026: "why are startups not raising funding anymore"
    produced `startup funding decline reasons 2024`, and "why did nobody buy
    electric scooters this year" produced `... 2024`. Neither question named a
    year. The search then returns pages that cannot answer a question about
    now, and the relevance gate discards them — the same dead end as no search
    at all, reached more expensively.

    A year the USER supplied is always kept, however old: "the 2011 World Cup"
    is a legitimate historical query. Only an unrequested, stale year is
    removed, and it is removed rather than corrected because "this year" may
    not have been implied at all.
    """
    sq = (search_query or "").strip()
    if not sq:
        return sq
    year_now = current_year or _dt.date.today().year
    asked = set(_ANY_YEAR_RE.findall(original_query or ""))

    def _keep(match: "re.Match") -> str:
        y = match.group(0)
        if y in asked:
            return y                      # the user asked for this year
        if abs(int(y) - year_now) <= 1:
            return y                      # current-ish; harmless
        return ""                         # invented and stale

    out = _ANY_YEAR_RE.sub(_keep, sq)
    return re.sub(r"\s{2,}", " ", out).strip()


def clarifying_question(query: str, intent_type: Optional[str],
                        entity: Optional[str], has_context: bool) -> Optional[str]:
    """
    The ONE question worth asking before answering, or None to just answer.

    Asking is expensive: it costs the user a round trip and reads as evasion if
    the question was answerable. So this is deliberately rare and fires only
    where guessing is genuinely worse than asking — when the request is to
    produce or recommend something, and we cannot tell WHAT it is about.

    It never fires when there is context to work from: with the subject in hand,
    stating an assumption and delivering beats interrogating the user. That is
    the common case, and it is why this stays quiet on "what can we add to
    <this specific page>" — the page was given, so answer it.

    Returns the question text, which the caller presents INSTEAD of an answer.
    """
    q = (query or "").strip()
    if not q or has_context:
        return None
    if intent_type not in ("task_request", "advice_request"):
        return None
    if entity and entity.strip():
        return None
    # A URL or a capitalised name in the query is a subject even when intent
    # detection missed it — never interrogate a user who already told us.
    if extract_urls(q):
        return None
    if re.search(r"(?<!^)\b[A-Z][a-zA-Z0-9-]{2,}", q):
        return None

    return (
        "Before I answer, one thing: **what should this be about?**\n\n"
        "You have asked me to recommend changes, but I cannot tell which product, "
        "page, brand or audience you mean, and the useful answer is completely "
        "different for each. Give me the name or paste the URL and I will work "
        "from what is actually there rather than guessing."
    )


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


# A URL written in the question is an instruction to READ THAT SITE, not a
# search term. Observed: "how can we engage users on our website
# https://www.megaewcare.com" was sent to Google, which returned nothing
# relevant, and the assistant answered from general knowledge — having never
# visited the site it was asked about.
_TLDS = (r"com|org|net|io|co|in|ai|dev|app|shop|store|info|biz|me|us|uk|edu|gov")
_URL_IN_TEXT_RE = re.compile(
    # Explicit scheme, or a bare domain with any number of subdomain labels.
    # The label group must be repeatable: a single-label pattern matched
    # "example.in" inside "shop.example.in" and silently dropped the subdomain.
    r"\b(?:https?://|www\.)[^\s<>\"'\)\],]+"
    rf"|\b(?:[a-z0-9][a-z0-9-]{{0,61}}\.)+(?:{_TLDS})(?:\.[a-z]{{2}})?"
    r"(?:/[^\s<>\"'\)\],]*)?",
    re.IGNORECASE,
)

# Domains that appear in questions as references rather than as "go read this".
# example.com is deliberately NOT here: it is a documentation placeholder, but a
# user pasting it means it, and excluding it only surprises.
_NOT_A_TARGET = {"google.com", "gmail.com", "youtube.com"}


def extract_urls(text: str, limit: int = 4) -> list:
    """
    URLs named in the text, normalised to absolute form.

    Bare domains ("vitalishealth.com") count: users write them without a scheme far
    more often than not.
    """
    if not text or not isinstance(text, str):
        return []
    out = []
    for raw in _URL_IN_TEXT_RE.findall(text):
        url = raw.rstrip(".,;:!?)")
        if not url:
            continue
        host = re.sub(r"^https?://", "", url, flags=re.I).split("/")[0].lower()
        host = host[4:] if host.startswith("www.") else host
        if host in _NOT_A_TARGET:
            continue
        if "." not in host:
            continue
        if not url.lower().startswith(("http://", "https://")):
            url = "https://" + url
        if url not in out:
            out.append(url)
        if len(out) >= limit:
            break
    return out


# "our website", "this site", "audit my page" — the question is about the site
# as a whole, so one page is not enough; crawl a sample of it.
_SITE_SCOPE_RE = re.compile(
    r"\b(?:our|my|this|the)\s+(?:web\s*site|website|site|homepage|landing\s*page|web\s*page)"
    r"|\bwhole\s+(?:web\s*site|website|site)"
    r"|\b(?:audit|analyse|analyze|review|improve|redesign|optimi[sz]e)\s+"
    r"(?:our|my|this|the)?\s*(?:web\s*site|website|site)",
    re.IGNORECASE,
)


def asks_about_whole_site(text: str) -> bool:
    """True when the question concerns a whole site rather than one page."""
    if not text or not isinstance(text, str):
        return False
    return bool(_SITE_SCOPE_RE.search(text))


# Task language to strip when working out what a task request is ABOUT.
# "plan a digital marketing campaign for Zyntrix 400 of Vitalis Health" is a request
# to research Zyntrix 400 and then write a plan — searching the whole sentence
# returns marketing advice and consultant profiles, never the product.
_TASK_NOISE = re.compile(
    r"\b(?:can|could|would|will)\s+you\b|\bplease\b|\bhelp\s+me\b|\bhelp\b"
    r"|\b(?:i\s+)?(?:want|need|would\s+like)\b|\bfor\s+me\b"
    r"|\b(?:can|could)\s+you\s+see\b|\bsee\b|\blook\s+at\b|\bcheck\b"
    r"|\b(?:create|make|write|draft|build|design|plan|prepare|generate|compose"
    r"|outline|develop|suggest|give)\b"
    r"|\b(?:online|digital|social\s+media|email|content|paid)\b"
    r"|\b(?:marketing|advertising|promotion(?:al)?)\b"
    r"|\b(?:campaign|strategy|plan|proposal|roadmap|outline|template|script|copy"
    r"|brief|pitch|idea[s]?|blueprint)\b"
    r"|\bfor\s+(?:that|this|the)\s+(?:product|brand|company|service)\b"
    r"|\b(?:and|to|the|a|an|of|for|on|about|my|our)\b",
    re.IGNORECASE,
)


def subject_of_task(query: str, entity: Optional[str] = None) -> str:
    """
    What a task request is ABOUT, for use as a research query.

    The deliverable must be grounded in facts about the subject, so the search
    has to look the subject up. Searching the task wording instead returned
    LinkedIn profiles and academic papers for "digital marketing campaign plan
    for Zyntrix 400", while "Zyntrix 400 Vitalis Health" returned the manufacturer's
    own product page as the first hit.

    Returns the surviving subject words, or the entity, or the original query —
    never an empty string.
    """
    if not query or not isinstance(query, str):
        return entity or ""

    stripped = _TASK_NOISE.sub(" ", query)
    # Keep meaningful tokens; drop debris left behind by the substitutions, and
    # de-duplicate so "NAT B" plus a stray "NAT" does not skew the search.
    # "we" is deliberately NOT dropped: it is a pronoun, but it is also part of
    # the brand name "Vitalis Health", and mangling a brand into "mega care"
    # costs more than the occasional stray pronoun in a search query.
    drop = {"me", "us", "you", "it", "them", "they", "is", "are", "be"}
    words, seen = [], set()
    for w in re.split(r"\s+", stripped):
        w = w.strip(" ?.,:;-")
        key = w.lower()
        if len(w) < 2 or key in drop or key in seen:
            continue
        seen.add(key)
        words.append(w)
    subject = " ".join(words).strip()

    if entity:
        # Put the entity first, without repeating words it already contains.
        entity_words = {w.lower() for w in entity.split()}
        rest = " ".join(w for w in words if w.lower() not in entity_words)
        subject = f"{entity} {rest}".strip()
    if len(subject) < 3:
        return entity or query
    return subject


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

# Display names and currencies for the codes above, so an answer can be told
# which market it is written for rather than defaulting to a US/UK reading.
# Extend alongside _COUNTRY_HINTS; an unknown code degrades to the bare code.
_COUNTRY_NAMES = {
    "in": ("India", "INR (₹)"),
    "us": ("the United States", "USD ($)"),
    "gb": ("the United Kingdom", "GBP (£)"),
    "au": ("Australia", "AUD ($)"),
    "ca": ("Canada", "CAD ($)"),
    "sg": ("Singapore", "SGD ($)"),
    "ae": ("the United Arab Emirates", "AED (د.إ)"),
    "ph": ("the Philippines", "PHP (₱)"),
    "ng": ("Nigeria", "NGN (₦)"),
    "ke": ("Kenya", "KES (KSh)"),
    "za": ("South Africa", "ZAR (R)"),
    "vn": ("Vietnam", "VND (₫)"),
    "th": ("Thailand", "THB (฿)"),
    "id": ("Indonesia", "IDR (Rp)"),
    "my": ("Malaysia", "MYR (RM)"),
    "pk": ("Pakistan", "PKR (₨)"),
    "bd": ("Bangladesh", "BDT (৳)"),
    "de": ("Germany", "EUR (€)"),
    "fr": ("France", "EUR (€)"),
}


def region_for(query: str, default: Optional[str] = None) -> Optional[str]:
    """
    The market this question should be answered for.

    A country NAMED in the question always wins — someone in one country asking
    about another means it, and overriding that would be worse than having no
    default at all. Otherwise the deployment's own market (`USER_COUNTRY`)
    applies, because most people ask about where they are without saying so.

    Observed: a user in India asking a question that named no country got a UK
    answer, because search had no region bias and the model defaulted to a
    Western reading.
    """
    return detect_country(query) or (default or None) or None


def region_description(code: Optional[str]) -> str:
    """
    "India (currency: INR (₹))" — the phrasing handed to the model.

    Returns "" for an unknown or missing code, so the caller can omit the line
    entirely rather than asserting a market it cannot name.
    """
    if not code:
        return ""
    name, currency = _COUNTRY_NAMES.get(code.lower(), (None, None))
    if not name:
        return ""
    return f"{name} (currency: {currency})"


_SLUG_SPLIT_RE = re.compile(r"[^a-z0-9]+")
# Words that appear in every product URL and say nothing about which product.
_PATH_NOISE = {
    "products", "product", "en", "www", "com", "index", "html", "php",
    "care", "kidz", "kiddz", "vitamins", "general", "wellbeing", "gastro",
    "pain", "liver", "shop", "store", "item", "itm", "p",
}


def _name_tokens(text: str) -> list:
    """Significant lowercase tokens from a slug, title or product name."""
    return [t for t in _SLUG_SPLIT_RE.split((text or "").lower())
            if t and t not in _PATH_NOISE]


def name_specificity(entity: str, url: str = "", title: str = "") -> float:
    """
    How exactly does this result name the entity that was asked about?

    Returns roughly:
        +1.0  the product name IS the entity ("nova-c" for "Nova C")
        ~0.3  the entity plus one qualifier ("nova-c-ester", "nova-c-1000")
        ~0.0  the entity plus several, or no match at all

    Vitalis Health sells NOVA C, NOVA-C Ester, NOVA C 1000 and NOVA C Yummy Gummyz.
    Every one of those CONTAINS "nova c", so similarity scoring cannot separate
    them and Google ranked the Ester variant above the exact match — a campaign
    was planned for the wrong product. Extra qualifier words in the candidate
    are the signal that it is a different product, not a better match.
    """
    ent = _name_tokens(entity)
    if not ent:
        return 0.0

    best = 0.0
    for candidate in (url.rstrip("/").split("/")[-1] if url else "", title):
        cand = _name_tokens(candidate)
        if not cand:
            continue
        if not all(t in cand for t in ent):
            continue                      # does not name the entity at all
        extra = [t for t in cand if t not in ent]
        # Each additional qualifier makes it more likely to be a sibling product.
        best = max(best, 1.0 / (1.0 + 1.6 * len(extra)))
    return best


# A sibling product adds a qualifier or two — "Ester", "1000", "Chewable
# Orange". Beyond that the shared token is a coincidence, not a family: asked
# about "UI design principles", a slug like `ui-ux-design-principles-powered-
# by-ai-in-2026` contains "ui" and was duly announced to the reader as a
# sibling product of a brand that does not exist. Observed live.
MAX_VARIANT_QUALIFIERS = 3

# A family name has to be substantial enough to anchor one. A single short
# token matches far too much: "ui" appears inside a great many slugs, and none
# of those are variants of each other.
MIN_VARIANT_ENTITY_CHARS = 4


def looks_like_product_family(entity: str) -> bool:
    """
    Is `entity` specific enough that "other products in this family" is a
    meaningful thing to say about it?

    Generic terms the user happened to ask about are not brands. The test is
    structural, not a word list: enough characters to be distinctive, and
    either more than one token ("Nova C") or an embedded digit ("Zyntrix400"),
    both of which are how product names are actually shaped.
    """
    ent = _name_tokens(entity)
    if not ent:
        return False
    if sum(len(t) for t in ent) < MIN_VARIANT_ENTITY_CHARS:
        return False
    return len(ent) > 1 or any(ch.isdigit() for ch in entity or "")


def variant_names(entity: str, candidates: list) -> list:
    """
    Distinct sibling products among the candidates: same entity, extra qualifier.

    Used to tell the reader which variants exist rather than silently choosing
    one. `candidates` is a list of (url, title) pairs.

    Deliberately conservative in BOTH directions. Missing a sibling costs the
    reader a redirect; inventing one tells them a brand has products it does
    not have, in a confident aside, which is worse. So the entity must look
    like a family name and a candidate may only add a couple of qualifiers.
    """
    ent = _name_tokens(entity)
    if not ent or not looks_like_product_family(entity):
        return []
    seen, out = set(), []
    for url, title in candidates:
        slug = url.rstrip("/").split("/")[-1] if url else ""
        cand = _name_tokens(slug)
        if not cand or not all(t in cand for t in ent):
            continue
        extra = [t for t in cand if t not in ent]
        if not extra:
            continue                      # the exact product, not a variant
        if len(extra) > MAX_VARIANT_QUALIFIERS:
            continue                      # a coincidental token match, not a sibling
        key = " ".join(cand)
        if key in seen:
            continue
        seen.add(key)
        # Prefer the page title, but strip the trailing marketing clause a CMS
        # appends ("NOVA-C Ester: High-Strength Vitamin C Drink by Vitalis Health").
        # With no title, render the slug readably rather than showing raw URL
        # text to a user: "nova-c-chewable-orange" is not a product name.
        label = (title or "").split(":")[0].split("|")[0].strip()
        if not label:
            label = " ".join(w.upper() if len(w) <= 2 else w.capitalize()
                             for w in _SLUG_SPLIT_RE.split(slug) if w)
        out.append(label)
    return out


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
