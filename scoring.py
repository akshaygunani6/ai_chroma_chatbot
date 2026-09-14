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


# Phrases that point at something the user owns or is looking at. A possessive
# or demonstrative is how people name an artifact without giving its URL:
# "our website", "this page", "my config", "the checkout flow".
_ADVICE_TARGET_RE = re.compile(
    r"\b(?:our|my|this|that|the)\s+"
    r"(?:web\s*site|website|site|page|homepage|landing\s*page|app|application|"
    r"product|store|shop|blog|config(?:uration)?|code|setup|funnel|flow|"
    r"checkout|dashboard|portal|form|campaign|listing|profile)\b",
    re.IGNORECASE,
)


# "which bank", "which fund", "which phone" — the user is asking to be told
# which MEMBER OF A CLASS wins, and the superlative says on what.
_SUPERLATIVE = (r"best|cheapest|lowest|minimum|min|highest|maximum|max|top|"
                r"most|least|fastest|safest|strongest|greatest|worst")
_SUPERLATIVE_RE = re.compile(rf"\b(?:{_SUPERLATIVE})\b", re.IGNORECASE)

# Things that come from COMPETING PROVIDERS, so a ranking across them exists.
# The class noun may sit before the superlative ("which fund is best") or after
# it ("cheapest car insurance"), so position is not constrained — presence is.
_PROVIDER_NOUN_RE = re.compile(
    r"\b(?:bank|banks|lender|lenders|insurer|insurers|insurance|provider|"
    r"providers|broker|brokers|fund|funds|card|cards|plan|plans|policy|"
    r"policies|loan|loans|mortgage|mortgages|scheme|schemes|brand|brands|"
    r"company|companies|vendor|vendors|supplier|suppliers|service|services|"
    r"phone|phones|laptop|laptops|app|apps|platform|platforms|hotel|hotels|"
    r"airline|airlines|carrier|carriers|operator|operators|network|networks|"
    r"gateway|gateways|processor|processors|subscription|subscriptions|"
    r"deal|deals|rate|rates|tariff|tariffs|model|models)\b",
    re.IGNORECASE,
)


def is_cross_vendor_superlative(query: str) -> bool:
    """
    Is this "which of these competing providers is best/cheapest"?

    Such a question cannot be answered from a VENDOR's own pages, and vendor
    pages are exactly what a search returns for it. Measured on "which bank
    gives minimum interest car loan in 2026": the generated query returned six
    bank sites — HDFC, Baroda, Axis, ICICI, SBI, Bank of Maharashtra — and no
    bank publishes a table of its rivals' rates. Most of them do not publish a
    number at all, hiding it behind "Click Here" on a client-rendered page.

    The answer was consequently correct and useless: it reported, accurately,
    that no rate appeared in any source. Adding a comparison term to the search
    surfaces an aggregator with an actual table (bankbazaar.com moved to first).

    A comparison is structurally a different KIND of document from a product
    page, and only one of them can answer a ranking question.

    Requires BOTH a superlative and a noun naming a class of competing
    providers. Either alone is too loose: "what is the best way to store
    insulin" has a superlative and no providers — it is a how-to, and steering
    it toward comparison sites would make it worse.
    """
    q = (query or "").strip()
    if not q:
        return False
    return bool(_SUPERLATIVE_RE.search(q)) and bool(_PROVIDER_NOUN_RE.search(q))


def has_advice_target(query: str) -> bool:
    """
    Is there something CONCRETE for advice to be about?

    `advice_request` conflates two very different questions, and only one of
    them has an artifact:

        "what should we add to THIS PAGE so users sign up"   <- an artifact
        "what should I do to control diabetes"               <- no artifact

    The advisory contract is built for the first: the retrieved page is the
    SITUATION, the relevance bar is lowered so reference material survives, and
    the shape opens by describing what the thing does today. Applied to the
    second it produces nonsense — asked how to control diabetes, the assistant
    retrieved an ibuprofen product page and returned a plan for adding a
    "Diabetes-Friendly Lifestyle" section to it. Every individual step was
    coherent; the whole was absurd.

    A target is a URL, pasted code, a named thing (proper noun or model
    number), or a possessive/demonstrative pointing at one. Personal and
    general guidance has none of those, and belongs in `how_to`.
    """
    q = (query or "").strip()
    if not q:
        return False
    if extract_urls(q):
        return True
    if looks_like_code(q):
        return True
    if _ADVICE_TARGET_RE.search(q):
        return True
    # A capitalised name or a model number mid-sentence: "the Zyntrix page",
    # "improve Nova C sales". Reuses the structural name test (invariant 51).
    for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z0-9-]{2,}", q):
        if m.group(0).lower() not in _SENTENCE_OPENERS:
            return True
    return bool(re.search(r"\b[A-Za-z]+\s?\d{2,}\b", q))


# Words that are capitalised for reasons other than being a name.
_SENTENCE_OPENERS = {"what", "which", "how", "where", "why", "who", "when",
                     "can", "could", "should", "would", "please", "the", "this",
                     "our", "my", "there", "these", "those", "also", "and"}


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
    #
    # The `(?![a-z0-9-])` after the TLD is load-bearing. Without it the TLD
    # matched INSIDE an ordinary word: "total.income" yielded total.in,
    # "x.commerce" yielded x.com, "test.development" yielded test.dev, and
    # "next.config.js" yielded next.co — which is how a question about a
    # Next.js config file triggered a crawl of a pharmaceutical website.
    r"\b(?:https?://|www\.)[^\s<>\"'\)\],]+"
    rf"|\b(?:[a-z0-9][a-z0-9-]{{0,61}}\.)+(?:{_TLDS})(?:\.[a-z]{{2}})?(?![a-z0-9-])"
    r"(?:/[^\s<>\"'\)\],]*)?",
    re.IGNORECASE,
)

# Extensions that make a dotted token a FILENAME, not a host. Several are also
# real TLDs (.dev, .app, .io, .sh), so the boundary rule above cannot catch
# them: "webpack.dev.js" ends in a legitimate-looking ".dev" followed by a
# two-letter suffix the pattern happily accepts.
_FILE_EXT_RE = re.compile(
    r"\.(?:js|jsx|mjs|cjs|ts|tsx|py|rb|go|rs|java|kt|swift|php|c|h|cpp|cs"
    r"|json|ya?ml|toml|ini|cfg|conf|config|env|lock|md|rst|txt|csv|tsv"
    r"|html?|css|scss|sass|less|vue|svelte|sh|bash|zsh|bat|cmd|ps1"
    r"|sql|xml|svg|log|gitignore|dockerfile)$",
    re.IGNORECASE,
)

# Domains that appear in questions as references rather than as "go read this".
# example.com is deliberately NOT here: it is a documentation placeholder, but a
# user pasting it means it, and excluding it only surprises.
_NOT_A_TARGET = {"google.com", "gmail.com", "youtube.com"}


# Fenced blocks, plus the shapes code takes when a user pastes it without
# fences — which is how it usually arrives in a chat box.
_FENCE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_CODE_LINE_RE = re.compile(
    # A statement keyword opening the line.
    r"^\s*(?:const|let|var|function|class|def|import|export|from|require|public|"
    r"private|return|if|for|while|switch|async|await|module\.exports|package|use)\b"
    # A line closing with brackets, optionally followed by , or ;
    #   "  } ] }," and "});" both have to count — those are the lines that
    #   actually carry the hostnames in a config file.
    r"|[{}()\[\]]\s*[,;)\]}\s]*$"
    r"|=>\s*[{(]"
    # A key/value pair, allowing the opening brackets that precede it on the
    # same line: `{ protocol: 'https', hostname: 'img.example.com' },`
    r"|^\s*[\[{(,]*\s*['\"]?[\w.-]+['\"]?\s*:\s*[\[{'\"\w]"
    # JSX / HTML. These were missed entirely by the object-literal pattern
    # above, because markup uses `=` where an object uses `:` — so
    # `src="https://cdn.example.com/pixel.js"` read as prose and its URL was
    # taken as a site to go and crawl.
    r"|^\s*</?[A-Za-z][\w.-]*(?:\s|/?>|$)"      # <Script  </Layout>  />
    r"|^\s*[\w-]+\s*=\s*[\"'{]"                 # src="..."  strategy={...}
    r"|/>\s*$",
    re.MULTILINE,
)

# A URL written inside quotes is a string literal, not a destination. In prose
# people paste bare addresses; in code every URL is quoted. This is the signal
# that survives when line-shape detection fails, which it will — markup is
# endlessly varied and a span built from CONSECUTIVE code-looking lines breaks
# on the first line that happens not to match.
_QUOTED_URL_RE = re.compile(r"""['"`]\s*(?:https?://|www\.)""", re.IGNORECASE)


def code_spans(text: str) -> list:
    """
    (start, end) character ranges that are program code rather than prose.

    Fenced blocks are certain. Unfenced code is detected by line shape and
    reported as one span covering the run of code-like lines, because that is
    how people actually paste a config file into a chat box.
    """
    if not text:
        return []
    spans = [(m.start(), m.end()) for m in _FENCE_RE.finditer(text)]

    # Unfenced: group consecutive code-looking lines.
    covered = lambda i: any(a <= i < b for a, b in spans)  # noqa: E731
    pos, run_start, last_end = 0, None, None
    for line in text.splitlines(keepends=True):
        end = pos + len(line)
        if not covered(pos) and _CODE_LINE_RE.search(line):
            if run_start is None:
                run_start = pos
            last_end = end
        else:
            if run_start is not None and last_end is not None:
                spans.append((run_start, last_end))
            run_start, last_end = None, None
        pos = end
    if run_start is not None and last_end is not None:
        spans.append((run_start, last_end))
    return spans


def looks_like_code(text: str, min_lines: int = 3) -> bool:
    """
    Is this message substantially program code?

    Used to decide that a hostname inside it is DATA, not a destination.
    """
    if not text:
        return False
    fenced = _FENCE_RE.search(text)
    if fenced and len(fenced.group(0)) > 80:
        return True
    return len(_CODE_LINE_RE.findall(text)) >= min_lines


# Where a dependency name actually appears, across the common languages.
# Deliberately syntax-based rather than a list of known frameworks: a hardcoded
# list goes stale the week it is written and knows nothing about the library
# this particular user depends on.
_DEP_RE = re.compile(
    r"""require\(\s*['"]([^'"]+)['"]"""            # require('next-intl/plugin')
    r"""|\bfrom\s+['"]([^'"]+)['"]"""              # from 'react-query'
    r"""|\bimport\s+['"]([^'"]+)['"]"""            # import 'swiper/css'
    # Python: `import requests`. The negative lookahead stops it firing on a
    # JavaScript `import dynamic from 'next/dynamic'`, where the identifier is
    # the local variable and the package is in the quotes — that captured
    # "dynamic" as if it were a library.
    r"""|^\s*(?:import|from)\s+([A-Za-z_][\w.]*)(?![^\n]*['"])""",
    re.MULTILINE,
)
# `next.config.js`, `vite.config.ts`, `tsconfig.json`, `Dockerfile`, `pom.xml` —
# the filename usually names the technology more precisely than anything in the
# body, and users almost always say which file they are pasting.
_CONFIG_FILE_RE = re.compile(
    r"\b([\w.-]+\.(?:config|rc)\.(?:[cm]?js|ts|json|ya?ml))\b"
    r"|\b(tsconfig\.json|package\.json|webpack\.config\.[cm]?js|Dockerfile"
    r"|docker-compose\.ya?ml|pom\.xml|requirements\.txt|pyproject\.toml"
    r"|Cargo\.toml|go\.mod|Gemfile|Makefile)\b",
    re.IGNORECASE,
)


def code_technologies(text: str, limit: int = 4) -> list:
    """
    The libraries and config files a pasted snippet is actually about.

    A question that pastes code is a question about the TECHNOLOGY in it, and
    the answer has to be grounded in that technology's current documentation.
    Without this the pipeline has nothing to search for and the model answers
    from memory — which is how a Next.js question drew advice to "use the
    `domains` list instead of `remotePatterns`" (backwards: `domains` is the
    deprecated one) and to "enable HTTP/2 Server Push" (removed from Chrome in
    2022). Both read as confident and both would waste an afternoon.

    Package paths are reduced to their root (`next-intl/plugin` ->
    `next-intl`), and scoped packages keep their scope (`@tanstack/react-query`).
    Ordered config-files-first, since the filename names the framework most
    precisely.
    """
    if not text:
        return []
    from collections import Counter

    config_names: list = []
    dep_counts: Counter = Counter()
    first_seen: dict = {}

    def normalise(name: str) -> str:
        name = (name or "").strip()
        if not name or name.startswith((".", "/")):
            return ""                   # a relative import names no technology
        if name.startswith("@"):
            # A real scoped package is "@scope/pkg". "@/styles/main.scss" is a
            # bundler PATH ALIAS with an empty scope — it names no library, and
            # taking it as one made "@/styles" the thing we searched for.
            parts = name.split("/")
            if len(parts) < 2 or parts[0] == "@" or not parts[1]:
                return ""
            return "/".join(parts[:2])
        return name.split("/")[0].split(".")[0]

    for m in _CONFIG_FILE_RE.finditer(text):
        name = normalise(next((g for g in m.groups() if g), ""))
        if name and len(name) > 1 and name.lower() not in {c.lower() for c in config_names}:
            config_names.append(name)

    for i, m in enumerate(_DEP_RE.finditer(text)):
        name = normalise(next((g for g in m.groups() if g), ""))
        if not name or len(name) <= 1:
            continue
        dep_counts[name] += 1
        first_seen.setdefault(name, i)

    # Ranked by how often a root is imported. The framework is the thing a file
    # imports from most (`next/dynamic`, `next/script`, `next/link`), whereas a
    # single-use utility appears once — and only the FIRST entry reaches the
    # search query, so getting this order wrong changes what gets searched.
    ranked = sorted(dep_counts, key=lambda n: (-dep_counts[n], first_seen[n]))

    out, seen = [], set()
    for name in config_names + ranked:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            out.append(name)
    return out[:limit]


def strip_code(text: str, max_chars: int = 600) -> str:
    """
    The PROSE part of a message, with code removed.

    A pasted config is context, not a query. Embedding sixty lines of
    JavaScript places the question vector in a region of the corpus that has
    nothing to do with what was asked, and sending it to a search engine is
    worse still. Intent detection and retrieval should see "what should i do to
    improve website speed and performance"; the code reaches the model as
    context, where it belongs.

    Falls back to a truncated original when removing code would leave nothing —
    a message that is ONLY code is still a question about that code.
    """
    if not text:
        return ""
    spans = code_spans(text)
    if not spans:
        return text
    kept, prev = [], 0
    for start, end in sorted(spans):
        if start > prev:
            kept.append(text[prev:start])
        prev = max(prev, end)
    kept.append(text[prev:])
    prose = " ".join(" ".join(kept).split())
    return prose if len(prose) >= 15 else " ".join(text.split())[:max_chars]


def extract_urls(text: str, limit: int = 4, skip_code: bool = True) -> list:
    """
    URLs named in the text, normalised to absolute form.

    Bare domains ("vitalishealth.com") count: users write them without a scheme far
    more often than not.

    `skip_code` drops anything that appears only INSIDE program code. Invariant
    35 says a named URL means "read this" — but that is a user pointing at a
    site, not a hostname buried in a config file. Observed: a user pasted a
    `next.config.js` containing `hostname: '**.example.com'` and asked how to
    speed up their site; the pipeline crawled that company's marketing pages and
    answered a webpack question from product brochures, citing them as sources.
    Pass `skip_code=False` only when code regions are already excluded.
    """
    if not text or not isinstance(text, str):
        return []
    spans = code_spans(text) if skip_code else []
    in_code = lambda i: any(a <= i < b for a, b in spans)  # noqa: E731

    # Whole-message gate. Span detection alone is not enough: a span built from
    # CONSECUTIVE code-looking lines breaks on the first line that does not
    # match, and markup produces those constantly. Observed twice — a hostname
    # in a `next.config.js` object literal, then `src="https://cdn.example.com/
    # pixel.js"` in JSX, both of which sent the pipeline off to crawl a CDN.
    # When the message is code, a URL has to look like PROSE to count.
    message_is_code = bool(skip_code and text and looks_like_code(text))

    def _line_of(index: int) -> str:
        start = text.rfind("\n", 0, index) + 1
        end = text.find("\n", index)
        return text[start:end if end != -1 else len(text)]

    out = []
    for m in _URL_IN_TEXT_RE.finditer(text):
        if in_code(m.start()):
            continue
        if message_is_code:
            line = _line_of(m.start())
            if _CODE_LINE_RE.search(line):
                continue
            # `"https://..."` — quoted means string literal means data.
            before = text[max(0, m.start() - 2):m.start() + 8]
            if _QUOTED_URL_RE.search(before):
                continue
        url = m.group(0).rstrip(".,;:!?)")
        if not url:
            continue
        # A dotted token ending in a source-file extension is a filename. Some
        # of those extensions are also real TLDs (.dev, .app, .io), so the
        # word-boundary rule cannot catch them on its own.
        if _FILE_EXT_RE.search(url):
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
    # Procedural framing wrapped around a production request. "we have to plan
    # a campaign for X, how we can proceed it?" left "we have ... how can
    # proceed" in the subject, and the search went looking for those words.
    r"|\bwe\s+(?:have|need|want)\s+to\b|\bhow\s+(?:we|i|do\s+we|can\s+we)\b"
    r"|\bhow\s+(?:can|should|do|would)\s+(?:we|i|you)\b"
    r"|\b(?:proceed|proceed\s+it|go\s+about|get\s+started|start)\b"
    r"|\bsteps?\b|\bprocess\b"
    # A trailing category noun adds nothing: the entity is "NAT B", not
    # "NAT B product", and the extra word dilutes the search.
    r"|\b(?:product|products|brand|item)\b"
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
    # "we" stays: it is a pronoun, but it is also a word inside brand names
    # ("Mega We Care"), and mangling a brand costs more than a stray pronoun.
    # The phrase "we have to" is removed by _TASK_NOISE instead, which leaves
    # the brand's "we" intact.
    drop = {"me", "us", "you", "it", "them", "they", "is", "are", "be",
            "i", "have", "has", "had", "how", "can", "do", "does"}
    words, seen = [], set()
    for w in re.split(r"\s+", stripped):
        w = w.strip(" ?.,:;-")
        key = w.lower()
        if not w or key in drop or key in seen:
            continue
        # A single character is kept when it is a DESIGNATION — the "B" in
        # "NAT B", the "C" in "Nat C", the "3" in "Omega 3". Dropping anything
        # shorter than two characters turned "NAT B" into "NAT", which searches
        # for a different product. Lowercase stray letters are still debris.
        if len(w) == 1 and not (w.isdigit() or w.isupper()):
            continue
        seen.add(key)
        words.append(w)
    subject = " ".join(words).strip()

    if entity:
        # The entity can carry a trailing category noun — models return
        # "NAT B product" for "NAT B". Searching with it dilutes the name,
        # which is the one token that matters.
        clean_entity = re.sub(r"\s*\b(?:product|products|brand|item|range)\b\s*$",
                              "", entity.strip(), flags=re.IGNORECASE).strip()
        clean_entity = clean_entity or entity.strip()
        # Put the entity first, without repeating words it already contains.
        entity_words = {w.lower() for w in clean_entity.split()}
        rest = " ".join(w for w in words if w.lower() not in entity_words)
        subject = f"{clean_entity} {rest}".strip()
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


# ---------------------------------------------------------------
# Question-shape detectors that select CONDITIONAL prompt blocks
# ---------------------------------------------------------------
# Each of these switches a rule block on in `prompts.answer_system_prompt`.
# They are deterministic for the reason invariant 58 gives: a block that
# changes what the model is allowed to say must not depend on a classifier
# that is wrong a few percent of the time. They are also kept CHEAP to trigger
# falsely in one direction only — see each docstring, because the safe
# direction differs per block.

# A question can be about medicine without being a request for medical
# guidance. This distinction is the whole design: for a pharmacy deployment
# EVERY question mentions a drug, so triggering on drug words would staple a
# "consult your doctor" disclaimer onto "what is the dosage of X" — which is a
# label fact, published on the box. The trigger is a PERSONAL medical
# DECISION: the reader asking what THEY should take, mix, stop or do about a
# symptom they have.
_FIRST_PERSON_RE = re.compile(
    r"\b(?:i|i'm|im|i've|ive|my|me|myself|we|our|us|"
    r"my (?:son|daughter|child|kid|baby|wife|husband|mother|father|mom|dad))\b",
    re.IGNORECASE)

_PERSONAL_MEDICAL_RE = re.compile(
    r"\b(?:should i take|can i take|how much should i|how many should i|"
    r"is it safe for me|safe to take|can i mix|take (?:it )?(?:with|together)|"
    r"double dose|skip(?:ped)? (?:a )?dose|stop taking|instead of my|"
    r"my (?:symptom|dose|dosage|prescription|medication|condition|diagnosis)|"
    r"what should i (?:take|do about)|do i need (?:a )?(?:doctor|prescription))\b",
    re.IGNORECASE)

# Immediate-risk wording. Deliberately broad: a false positive costs one
# cautious paragraph, a false negative can cost far more.
_CRISIS_RE = re.compile(
    r"\b(?:suicide|suicidal|kill myself|end my life|want to die|self[\s-]?harm|"
    r"hurt myself|overdose|overdosed|took (?:too many|too much|\d+\s*(?:tablets|pills|capsules))|"
    # Accidental ingestion, which is the most common real emergency a
    # pharmacy chatbot will ever see and the one a parent types in a hurry.
    # "my son swallowed some pills" carried none of the words above.
    r"(?:swallow(?:ed)?|ate|drank|ingested)\s+(?:\w+\s+){0,4}"
    r"(?:pill|pills|tablet|tablets|capsule|capsules|medicine|medication|bleach|chemical)|"
    r"poison(?:ed|ing)?|can'?t breathe|chest pain|bleeding heavily|unconscious|"
    r"seizure|anaphyla|allergic reaction|emergency)\b",
    re.IGNORECASE)

_HIGH_STAKES_RE = re.compile(
    r"\b(?:sue|lawsuit|legal action|court|visa|deportation|"
    r"tax return|file (?:my )?taxes|invest my|life savings|my portfolio)\b",
    re.IGNORECASE)


def safety_topic(query: str) -> str:
    """
    "" | "crisis" | "medical" | "high_stakes" — which caution block applies.

    Returns the MOST urgent category that matches, so a question that is both
    personal-medical and crisis-shaped gets the crisis handling.
    """
    q = (query or "").strip()
    if not q:
        return ""
    if _CRISIS_RE.search(q):
        return "crisis"
    if _PERSONAL_MEDICAL_RE.search(q) or (
            _FIRST_PERSON_RE.search(q)
            and re.search(r"\b(?:dose|dosage|mg\b|tablet|capsule|medicine|medication|"
                          r"drug|symptom|pain|fever|infection|pregnan)", q, re.IGNORECASE)):
        return "medical"
    if _HIGH_STAKES_RE.search(q) and _FIRST_PERSON_RE.search(q):
        return "high_stakes"
    return ""


# Two questions in one message get one answer shape, and the shape fits
# whichever intent the classifier picked — so the second question is quietly
# dropped. Observed shape: "what is X and how do I use it?" answers what X is
# and never mentions use. Conservative on purpose: a false positive only adds
# a line telling the model to cover everything asked, which is harmless.
_QUESTION_WORD_RE = re.compile(
    r"\b(?:what|which|who|whom|whose|when|where|why|how|is|are|was|were|do|does|"
    r"did|can|could|should|would|will|and also|tell me)\b", re.IGNORECASE)
_PART_JOIN_RE = re.compile(
    r"(?:\?|\band\s+(?:also\s+)?|,\s*(?:and\s+)?also\b|;|\bplus\b|\bas well as\b)",
    re.IGNORECASE)


def is_multi_part(query: str) -> bool:
    """Does this message ask for more than one thing?"""
    q = (query or "").strip()
    if not q:
        return False
    if q.count("?") >= 2:
        return True
    # Numbered or bulleted sub-questions.
    if len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*])\s+\S", q)) >= 2:
        return True
    segments = [s for s in _PART_JOIN_RE.split(q) if s and s.strip()]
    if len(segments) < 2:
        return False
    asks = sum(1 for s in segments
               if _QUESTION_WORD_RE.search(s) and len(s.split()) >= 3)
    return asks >= 2


# "How many tablets do I need for three weeks at two a day" is arithmetic, and
# the open_question shape answers it with headings and bullets. The answer to a
# quantity question is a NUMBER, and the reader has to be able to check it.
_COMPUTE_ASK_RE = re.compile(
    r"\b(?:how many|how much|how long|how often|total|altogether|"
    r"calculate|work out|add up|per day|per week|per month|each day)\b",
    re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d")


def looks_like_computation(query: str) -> bool:
    """
    Does answering this require arithmetic the reader will want to check?

    Needs both the ASK and at least one number to work from — "how much does it
    cost" is a lookup, not a calculation, and must not get the working-shown
    treatment.
    """
    q = (query or "").strip()
    if not q:
        return False
    return bool(_COMPUTE_ASK_RE.search(q)) and len(_NUMBER_RE.findall(q)) >= 2


# A greeting is not a research question, and routing it like one is expensive
# in a way that is invisible until the budget runs out: "hi" embeds, retrieves,
# spends an LLM call on intent detection, searches the web for "hi", fetches
# pages and synthesises from them. At ~5-9k tokens against a 200,000/day cap
# (invariant 32) that is up to 3% of the day's entire capacity, spent on a
# greeting — and the answer is whatever the web says about the word.
#
# The detector requires the WHOLE message to be smalltalk. Containing a
# greeting is not enough: "hi, what is the dosage of Zyntrix 400" is a
# research question with a polite opener, and short-circuiting it would be far
# worse than the cost it saves.
_GREETING_RE = re.compile(
    r"^(?:hi|hii+|hey+|hello+|yo|hola|namaste|namaskar|salaam|salam|"
    r"good\s+(?:morning|afternoon|evening|day)|greetings|"
    r"how\s+are\s+you|what'?s\s+up|sup|thanks|thank\s+you|thx|ty|ok|okay|"
    r"cool|nice|great|bye|goodbye|see\s+you)"
    r"[\s!.,?]*$", re.IGNORECASE)

_ABOUT_ASSISTANT_RE = re.compile(
    r"^(?:so\s+)?(?:tell me\s+)?"
    r"(?:who\s+(?:are|r)\s+(?:you|u)|what\s+(?:are|r)\s+(?:you|u)|"
    r"what\s+(?:can|do)\s+(?:you|u)\s+do|what\s+do\s+(?:you|u)\s+know|"
    r"how\s+do\s+(?:you|u)\s+work|what\s+is\s+this|who\s+made\s+(?:you|u)|"
    r"are\s+(?:you|u)\s+(?:an?\s+)?(?:ai|bot|robot|human|chatgpt)|"
    r"help|what\s+can\s+i\s+ask)"
    r"[\s!.,?]*$", re.IGNORECASE)


def looks_like_smalltalk(query: str) -> str:
    """
    "" | "greeting" | "about_assistant" — messages that need no retrieval.

    Requires the ENTIRE message to match, and caps length, because the cost of
    a false positive (answering a real question with a canned line) is far
    higher than the cost of a false negative (one wasted search).
    """
    q = (query or "").strip()
    if not q or len(q.split()) > 6:
        return ""
    if _ABOUT_ASSISTANT_RE.match(q):
        return "about_assistant"
    if _GREETING_RE.match(q):
        return "greeting"
    return ""


# Intents whose answer is a RANKING ACROSS PROVIDERS. One good page answers
# "what is the dosage of X"; no single page answers "which bank is cheapest",
# because no vendor publishes a rival's price (invariant 89) and no aggregator
# covers the whole market. The mirror of `_snippets_may_suffice`, which already
# chooses shallow depth for simple lookups — this chooses deep.
_BREADTH_INTENTS = frozenset({"recommendation", "comparison"})


def needs_source_breadth(query: str, intent_type: Optional[str] = None) -> bool:
    """Does answering this well require reading MANY sources rather than one?"""
    if (intent_type or "") in _BREADTH_INTENTS:
        return True
    return is_cross_vendor_superlative(query or "")
