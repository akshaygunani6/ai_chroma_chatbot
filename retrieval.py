# retrieval.py
"""
Hybrid retrieval: the lexical half of the recall problem.

Everything retrieved in this project so far came from ONE channel — a dense
vector search over BGE embeddings. That channel is good at meaning and bad at
names. Embeddings place "Zyntrix 400", "Zyntrix 200" and "Zyntrex" within a hair of
each other because they *are* semantically near-identical: same brand, same
category, same page template. The distinction the user cares about — the exact
token they typed — is the one an embedding is designed to smooth away.

That is the Nova C failure in general form. Ranking search results by exact name
(`scoring.name_specificity`) fixed it for the WEB path. The LOCAL path had the
same hole and no equivalent fix: a chunk from the middle of the Zyntrex page and a
chunk from the middle of the Zyntrix 400 page are near-indistinguishable vectors.

Two standard, well-measured techniques close it, and neither costs an LLM call:

  1. BM25 over the same corpus, fused with the dense results by Reciprocal Rank
     Fusion. Sparse retrieval scores exact term overlap, so a rare token like
     "zyntrix" dominates; dense retrieval catches paraphrase. Published lift for
     hybrid+RRF over either channel alone is ~7% NDCG on retrieval benchmarks,
     and it is larger on corpora like this one where the discriminating tokens
     are product names rather than concepts.

  2. Contextual chunk headers. A chunk carries no document identity once split,
     so "Take one capsule three times daily" is an orphan sentence that matches
     every product page equally. Prepending "NOVA C — vitalishealth.com" before
     embedding restores it. Anthropic measured a 35% drop in retrieval failures
     from this alone, 67% combined with reranking.

RRF is used rather than weighted score averaging because BM25 scores are
unbounded and cosine similarities are in [0,1]; there is no stable way to
normalize one onto the other, and every attempt drifts as the corpus grows.
RRF only reads rank positions, so the two channels never need a shared scale.

Stdlib + numpy only, and NO project imports — same rule as `scoring.py`, so the
retrieval maths stays unit-testable without loading BGE-large and a
cross-encoder. Never import config, factory, utils or rag_core here.
"""

import datetime as _dt
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# --- Tokenization ---------------------------------------------------------
# Kept deliberately simple and shared by BM25 and the term extractor so that a
# query token and a document token are produced by the same rule. A mismatch
# here is invisible: retrieval just quietly gets worse.

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Stopwords hurt BM25 twice over: they inflate document length (the `b`
# normalization penalises long documents) and they match everything, so they
# contribute rank noise at high IDF cost. This is the standard short list plus
# the question words that open most queries in this product.
_STOPWORDS = frozenset("""
a an the and or but if then than that this these those of in on at to for from
by with without about into over under again further is are was were be been
being am do does did doing have has had having i me my we our you your he she
it its they them their what which who whom whose when where why how all any
both each few more most other some such no nor not only own same so too very
can will just should now as also please tell give show me
""".split())


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens, stopwords removed."""
    return [t for t in _TOKEN_RE.findall((text or "").lower())
            if t not in _STOPWORDS and len(t) > 1]


# --- BM25 -----------------------------------------------------------------
# Okapi BM25 with the standard parameters. k1 controls how fast term-frequency
# saturates (1.5 means the 5th occurrence of a word adds far less than the 2nd);
# b controls length normalization (0.75 partially penalises long documents).
# These are the values the original TREC work settled on and there is no reason
# to tune them before there is an eval set large enough to measure the change.

BM25_K1 = 1.5
BM25_B = 0.75


class BM25:
    """
    Sparse lexical scorer over a fixed set of documents.

    Built per-query over a retrieved candidate pool rather than maintained as a
    standing index over all of Chroma. That is a deliberate trade: a standing
    index would add recall (it could surface a document dense retrieval never
    returned) but has to be rebuilt on every write and kept in memory in both
    the online and offline process, which is exactly the kind of shared mutable
    state that is already a known problem here (`_indexed_urls`). Instead the
    lexical CHANNEL is served by Chroma's own `$contains` filter — see
    `lexical_query_terms` — and BM25 does the scoring once both pools are in
    hand. Corpus statistics therefore describe the pool, not the collection,
    which is the correct reference set for ranking within it.
    """

    def __init__(self, documents: Sequence[str]):
        self.docs: List[List[str]] = [tokenize(d) for d in documents]
        self.n = len(self.docs)
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.freqs: List[Counter] = [Counter(d) for d in self.docs]

        df: Counter = Counter()
        for tokens in self.docs:
            df.update(set(tokens))
        # Robertson/Sparck-Jones IDF with the +0.5 smoothing, floored at a small
        # positive value. Without the floor a term appearing in more than half
        # the pool scores NEGATIVE, so a document containing the query term
        # ranks BELOW one that does not — the opposite of the intent.
        self.idf: Dict[str, float] = {
            term: max(1e-6, math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)))
            for term, freq in df.items()
        }

    def score(self, query: str) -> List[float]:
        """BM25 score of every document against `query`; same order as input."""
        terms = tokenize(query)
        if not terms or not self.n:
            return [0.0] * self.n

        out: List[float] = []
        for i in range(self.n):
            freqs, length = self.freqs[i], self.doc_len[i]
            norm = BM25_K1 * (1 - BM25_B + BM25_B * length / (self.avg_len or 1))
            total = 0.0
            for term in terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                total += self.idf.get(term, 0.0) * (tf * (BM25_K1 + 1)) / (tf + norm)
            out.append(total)
        return out

    def top_n(self, query: str, n: int) -> List[int]:
        """Indices of the n best-scoring documents, best first, zeros dropped."""
        scored = [(s, i) for i, s in enumerate(self.score(query)) if s > 0]
        scored.sort(key=lambda p: (-p[0], p[1]))
        return [i for _, i in scored[:n]]


# --- Reciprocal Rank Fusion ----------------------------------------------

RRF_K = 60  # the constant from the original Cormack et al. paper


def reciprocal_rank_fusion(rankings: Sequence[Sequence], k: int = RRF_K,
                           weights: Optional[Sequence[float]] = None) -> List[Tuple[object, float]]:
    """
    Merge several ranked lists into one, by rank position alone.

    Each list contributes `weight / (k + rank)` to every key it contains, so a
    document ranked well by BOTH channels beats one ranked first by a single
    channel — which is precisely the discrimination this exists to make. A chunk
    that is both semantically close and contains the exact product name is the
    one that should win.

    `k` damps the influence of the very top positions; at k=60 the gap between
    rank 1 and rank 2 is small, so a single channel cannot dictate the result.
    Keys may be any hashable (document id, url, chunk hash).

    Returns [(key, fused_score), ...] best first.
    """
    if weights is None:
        weights = [1.0] * len(rankings)

    scores: Dict[object, float] = {}
    first_seen: Dict[object, int] = {}
    for list_i, (ranking, weight) in enumerate(zip(rankings, weights)):
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank + 1)
            first_seen.setdefault(key, list_i * 10_000 + rank)

    # Ties broken by earliest appearance so the order is deterministic; an
    # unstable sort here makes eval runs irreproducible for no reason.
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


# --- The lexical channel --------------------------------------------------

# Navigational and comparative filler that is weak in ANY corpus: it describes
# the shape of a request, not its subject. Deliberately domain-NEUTRAL — an
# earlier version listed "supplement", "tablet", "mg", "india", "africa", which
# silently tuned the retriever to one company's catalogue and one company's
# markets. What counts as a common word is a property of the corpus, not
# something to guess in advance, and the caller already measures it: the
# `$contains` hit count per term IS document frequency, and the rarest term is
# chosen as the key from that. Let the data decide; keep this list to words
# that carry no subject anywhere.
_WEAK_TERMS = frozenset("""
page home about contact click here more info information details
best top good new latest cheap free online site website
""".split())


# A designation is one or two characters and is the ENTIRE difference between
# two members of a product family: the B in "NAT B", the C in "Nova C", the 3
# in "Omega 3". Every length filter in this module was written to discard short
# tokens as noise, which is right for prose and catastrophic for a catalogue.
# The signal is uppercase-or-numeric IN THE ORIGINAL TEXT — a lowercase "a" in
# running prose is not a designation, and a token this short has no other way
# to earn its place. Bounded on both sides so it cannot fire inside a word.
_DESIGNATION_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z0-9][A-Z0-9]?)(?![A-Za-z0-9])")

# The name a designation qualifies, plus the designation: "Nat C", "Omega 3",
# "Plan B". Anchored on the designation's casing, so lowercase prose cannot
# produce one.
_DESIGNATED_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9]+)[\s\-]+([A-Z0-9][A-Z0-9]?)(?![A-Za-z0-9])")


def designations(text: str) -> set:
    """
    The one- and two-character DESIGNATIONS in `text`, lowercased.

    See `_DESIGNATION_RE`. Stopwords are excluded so a sentence-leading "I" or
    an article "A" is not mistaken for a product suffix.
    """
    return {m.group(1).lower() for m in _DESIGNATION_RE.finditer(text or "")
            if m.group(1).lower() not in _STOPWORDS}


def designated_names(text: str) -> List[str]:
    """
    Name-plus-designation PHRASES in `text`, lowercased: "nat c", "omega 3".

    A designation is only discriminating while attached to what it qualifies.
    On its own, "c" matches *vitamin C* on a protein blog and "b" matches
    *Plan B* on Reddit — measured, both arrived in the pool and were exactly
    the off-topic noise invariant 46 exists to keep out. "nat c" as a substring
    is one of the most selective keys the corpus can be asked for.
    """
    out, seen = [], set()
    for m in _DESIGNATED_NAME_RE.finditer(text or ""):
        head, mark = m.group(1).lower(), m.group(2).lower()
        if head in _STOPWORDS or mark in _STOPWORDS:
            continue
        phrase = f"{head} {mark}"
        if phrase not in seen:
            seen.add(phrase)
            out.append(phrase)
    return out


def lexical_query_terms(query: str, entity: Optional[str] = None,
                        limit: int = 3,
                        extra_weak: Optional[Iterable[str]] = None) -> List[str]:
    """
    The few tokens worth running an exact-match scan for.

    A `$contains` filter over the whole collection is a linear scan, so this
    must stay short and must only contain terms that genuinely discriminate.
    The entity is preferred when present: it is the thing the user named, and
    it is exactly what the dense channel blurs.

    Numbers are kept even though they are short — the "400" in a product name
    like "Zyntrix 400" is the entire difference between two products, and
    dropping it recreates the bug this module exists to fix.

    This is only a cheap pre-filter to avoid spending a corpus scan on a word
    that carries no subject in any language. The real judgement of "too common
    to be a key" is made from the corpus itself — see `LEXICAL_MAX_DF` — since
    that is a property of the indexed data, not of English. `extra_weak` is an
    escape hatch and should normally stay empty.
    """
    weak = _WEAK_TERMS | {w.lower() for w in (extra_weak or ())}
    terms: List[str] = []
    seen = set()

    for source in (entity or "", query or ""):
        # `tokenize` drops everything under two characters and lowercases, so a
        # designation never reaches the loop below. It is recovered from the
        # ORIGINAL text, where its casing is still visible, and emitted as a
        # PHRASE — the whole name, not the letter — then the bare head token is
        # suppressed as redundant: "nat c" is strictly more selective than
        # "nat", and the term budget is only three slots wide.
        phrases = designated_names(source)
        heads = {p.split()[0] for p in phrases}
        for tok in phrases + [t for t in tokenize(source) if t not in heads]:
            if tok in seen or tok in weak:
                continue
            # Single letters are noise; two-char tokens are kept only if numeric
            # (a "60" in a pack size), since short words are rarely distinctive.
            if len(tok) < 3 and not tok.isdigit():
                continue
            seen.add(tok)
            terms.append(tok)
        if terms and source == (entity or "") and entity:
            break  # the entity alone was enough; do not dilute it with the query

    # Ordered by how name-like each token is, THEN truncated. Query order would
    # be wrong: the subject often arrives last ("what is the best supplement
    # for X"), and taking the first `limit` tokens would keep the question's
    # framing and throw away the thing being asked about.
    terms.sort(key=lambda t: -_name_prior(t, query))
    return terms[:limit]


def _name_prior(token: str, query: str) -> float:
    """
    How likely is this token to be a NAME rather than ordinary vocabulary?

    Three signals, all language-general and corpus-independent — this only has
    to order the candidates well enough that the real key survives truncation;
    the corpus itself makes the final judgement (see `LEXICAL_MAX_DF`).

      * Capitalised in the query but not sentence-initial. The user typed a
        proper noun. Strongest available signal, and free.
      * Contains a digit. Model numbers, dosages, years and versions are almost
        always the discriminating part of a name.
      * Length, as a weak tie-break: longer words are rarer words.
    """
    score = 0.0
    if any(ch.isdigit() for ch in token):
        score += 2.0

    # Capitalised somewhere other than the very start of the query.
    for m in re.finditer(rf"(?<![a-z0-9])({re.escape(token)})(?![a-z0-9])",
                         (query or "").lower()):
        original = (query or "")[m.start(1):m.end(1)]
        if original[:1].isupper() and m.start(1) > 0:
            score += 3.0
            break

    return score + min(len(token), 12) / 100.0


_FIGURE_RE = re.compile(r"(?:[$€£₹]\s?\d|\b\d[\d,.]*\s?(?:%|k\b|hr|hour|day|week|month|"
                        r"year|mg|ml|kg|km|mi\b|usd|eur|gbp|inr))", re.IGNORECASE)
_PROPER_RE = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z0-9]{2,}")
_VAGUE_MARKERS = (
    "there are many", "a variety of", "in today's world", "the possibilities are",
    "can be a great way", "is a great way", "one of the best ways", "and much more",
    "the sky is the limit", "endless opportunities", "read on to", "in this article",
    "we will explore", "let's dive", "keep reading",
)


def substance_score(text: str) -> float:
    """
    How CONCRETE is this passage? 0.0 (pure filler) to 1.0 (dense with specifics).

    Relevance and substance are different things, and only the first is scored
    anywhere else. A cross-encoder happily ranks "Freelancing can be a great
    way to earn money while you travel" as highly relevant to "how to make
    money while travelling" — it is on topic, and it says nothing. Feed eight
    chunks like that to a model and it writes a listicle, because a listicle is
    all the evidence supports.

    Three signals, all language-general and corpus-independent:

      * FIGURES — a rate, a price, a duration, a percentage. The single
        strongest marker that a passage carries information rather than
        atmosphere, and the thing a reader is actually scanning for.
      * PROPER NOUNS mid-sentence — named platforms, tools, places, orgs.
        Specific enough to act on or verify.
      * SEO/filler phrasing, which counts AGAINST. Content farms open with
        "there are many ways to..." and the phrase reliably precedes nothing.

    Used as a small additive term in reranking: it must never outrank
    relevance, only break ties between passages that are equally on topic.
    """
    body = (text or "").strip()
    if len(body) < 40:
        return 0.0

    words = max(len(body.split()), 1)
    figures = len(_FIGURE_RE.findall(body))
    propers = len(set(_PROPER_RE.findall(body)))

    # Per-100-words densities, each saturating so one figure-stuffed table
    # cannot dominate a genuinely informative paragraph.
    fig_density = min(figures / (words / 100.0), 6.0) / 6.0
    prop_density = min(propers / (words / 100.0), 8.0) / 8.0

    low = body.lower()
    filler = sum(1 for m in _VAGUE_MARKERS if m in low)
    penalty = min(filler * 0.15, 0.45)

    return max(0.0, min(1.0, 0.6 * fig_density + 0.4 * prop_density - penalty))


def freshness_score(indexed_at: Optional[str], half_life_days: float = 30.0,
                    now: Optional[float] = None) -> float:
    """
    How recent is this chunk? 1.0 today, 0.5 at one half-life, approaching 0.

    Every chunk has carried an `indexed_at` timestamp since the beginning and
    NOTHING has ever read it. For a question like "top gaining stocks today" a
    passage captured three weeks ago and one captured this morning were scored
    identically — the corpus had the information needed to prefer the fresher
    one and simply threw it away.

    Smooth exponential decay rather than a cutoff. A cliff makes a chunk
    worthless the day after some threshold, which is wrong: a month-old product
    page is still largely true, just less certainly so.

    Returns a NEUTRAL 1.0 when the timestamp is missing or unparseable, so a
    chunk is never punished for metadata the indexer failed to write.
    """
    if not indexed_at:
        return 1.0
    try:
        when = _dt.datetime.fromisoformat(str(indexed_at))
        if when.tzinfo is None:
            when = when.replace(tzinfo=_dt.timezone.utc)
    except Exception:
        return 1.0

    current = now if now is not None else _dt.datetime.now(_dt.timezone.utc).timestamp()
    age_days = max(0.0, (current - when.timestamp()) / 86400.0)
    if half_life_days <= 0:
        return 1.0
    return float(2.0 ** (-age_days / half_life_days))


def casing_variants(term: str) -> List[str]:
    """
    The spellings a case-SENSITIVE substring filter has to be asked about.

    Chroma's `$contains` matches bytes, not words, and does not fold case.
    Query tokens arrive lowercased from `tokenize`, while the text they need to
    match is usually capitalised — a contextual header reads "[Zyntrix —
    vitalishealth.com]". Measured: searching "zyntrix" returned nothing at all from
    a corpus that contained "Zyntrix" on two chunks, so the whole lexical channel
    silently did nothing for exactly the product-name queries it exists to
    serve.
    """
    t = (term or "").strip()
    if not t:
        return []
    # A multi-word term is written both ways in the wild — "NAT C" in body text
    # and "nat-c" in a URL slug or a contextual header — and `$contains` matches
    # bytes, so both separators have to be asked about explicitly. `.title()`
    # matters here too: "nat c".capitalize() is "Nat c", which never matches the
    # "Nat C" that is actually on the page.
    forms = [t.lower(), t.capitalize(), t.title(), t.upper(), t]
    if " " in t:
        forms += [f.replace(" ", "-") for f in forms]
    seen, out = set(), []
    for v in forms:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


_URL_HOST_RE = re.compile(r"https?://([^/\s]+)", re.IGNORECASE)


def name_tokens(text: str) -> set:
    """
    The tokens in `text` that name a specific THING, rather than describe it.

    Three language-general signals, no vocabulary list and no domain knowledge:

      * capitalised somewhere other than the start of the text — the writer
        typed a proper noun;
      * contains a digit — model numbers, dosages, versions, years;
      * the host of any URL — a question naming a site is about that site.

    Used to decide whether two questions are about the same subject.
    "plan a digital campaign for X" and "help me plan an online campaign for X"
    are the same question; the same sentence with a different X is not. Ordinary
    words differ freely between paraphrases, so comparing every distinctive
    token rejects honest rephrasings; comparing only names does not.
    """
    out = set()
    body = text or ""

    for host in _URL_HOST_RE.findall(body):
        host = host.lower().removeprefix("www.")
        out.update(t for t in _TOKEN_RE.findall(host)
                   if len(t) > 1 and t not in ("com", "org", "net", "www",
                                               "http", "https", "co", "io"))

    # Strip URLs before scanning prose, so path segments are not read as words.
    prose = re.sub(r"https?://\S+", " ", body)
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9-]*|\d[\w-]*", prose):
        word, start = m.group(0), m.start()
        low = word.lower()
        if low in _STOPWORDS:
            continue
        if any(ch.isdigit() for ch in word):
            out.update(t for t in _TOKEN_RE.findall(low) if len(t) > 1 or t.isdigit())
        elif word[0].isupper() and start > 0:
            # A one-character name is still a name: the C in "Nat C" is the only
            # thing distinguishing it from "Nat B". Uppercase mid-text is the
            # signal, and the stopword check above has already removed "I"/"A".
            out.add(low)
    return out


def same_subject(a: str, b: str, min_overlap: float = 0.7) -> bool:
    """
    Are two questions about the same thing?

    When either question names something, the named things must match exactly:
    "campaign for X 400" and "campaign for X 200" are different questions, and
    so are "campaign for X" and "campaign for X 400".

    When NEITHER names anything — an all-lowercase question, or a general one —
    there is nothing to compare, so it falls back to term overlap. The bar there
    is high (0.7) because the swap this must still catch is a single word:
    "plan a campaign for <a>" vs "plan a campaign for <b>" shares two thirds of
    its terms while asking about entirely different things. Stopwords are
    already removed, so a genuine rephrasing of a question with no name in it
    usually overlaps far more than that.

    Nothing here knows about any brand, product or site; the names are whatever
    the questions themselves contain.
    """
    na, nb = name_tokens(a), name_tokens(b)
    if na and nb:
        return na == nb
    if na or nb:
        # Exactly one side names something. That is the ordinary case for a
        # CURATED lookup: the stored question was written properly ("What is
        # NAT B used for?") and the incoming one is typed all in lowercase
        # ("what is nat b good for"), which yields no name tokens at all —
        # there are no capitals left to detect. Requiring both sides to detect
        # the same names rejected that pair outright, and it fell through to a
        # 59.7s local answer for a question already sitting in memory.
        #
        # Containment is the safe test here, and it is asymmetric on purpose:
        # the side that HAS names is the one making a claim, and the other must
        # carry every one of those words. "what is nat c good for" holds "nat"
        # but not "b", so the siblings still separate — which is the swap
        # invariant 50 exists to catch.
        named, other = (na, b) if na else (nb, a)
        return all(contains_term(other, t) for t in named)

    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta and not tb:
        return True
    union = ta | tb
    return bool(union) and len(ta & tb) / len(union) >= min_overlap


def contains_term(text: str, term: str) -> bool:
    """
    Does `text` contain `term` as a WHOLE WORD?

    Chroma's `$contains` is a raw substring filter, and that is not what a
    lexical channel wants. Measured live on this corpus: "nat" matched
    *natural*, *nature* and *alternative*; "liver" matched *delivers*; "400"
    matched *1400 calories*. The channel returned 20 chunks for "Nova C
    vitamin", every one of them from a protein-foods blog, and RRF duly
    promoted them — hybrid retrieval made the answer WORSE than dense alone.

    So every `$contains` hit is re-checked here on a word boundary before it is
    allowed into the pool.
    """
    if not text or not term:
        return False
    # A phrase term ("nat c") must match however the page separates it — a
    # space, a hyphen in a slug, or a line break in a table cell.
    pattern = r"[\s\-]+".join(re.escape(p) for p in term.lower().split())
    if not pattern:
        return False
    return re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])",
                     text.lower()) is not None


# --- Contextual chunk headers --------------------------------------------

_SLUG_SPLIT_RE = re.compile(r"[-_]+")

# Title-case particles: lowercase unless they open the name.
_PARTICLES = frozenset("of the and or for in on at to a an with by from".split())


def title_from_url(url: str) -> str:
    """
    A human-readable name from a URL slug, for pages whose title we never got.

    Product pages are the case that matters: `/products/general-wellbeing/nova-c`
    yields "Nova C". The category segments are dropped because they are shared by
    every sibling product and so carry no discriminating signal — which is the
    whole point of the header.
    """
    if not url:
        return ""
    slug = url.rstrip("/").split("?")[0].split("#")[0].split("/")[-1]
    slug = re.sub(r"\.(html?|php|aspx?)$", "", slug, flags=re.IGNORECASE)
    words = [w for w in _SLUG_SPLIT_RE.split(slug) if w]
    if not words:
        return ""

    out = []
    for i, w in enumerate(words):
        if len(w) == 1 and w.isalpha():
            # The "C" in "nova-c" is a product designation, not a word.
            out.append(w.upper())
        elif i and w.lower() in _PARTICLES:
            # "board-of-executives" is "Board of Executives", not "Board OF
            # Executives". Never applies to the first word, which is a name.
            out.append(w.lower())
        else:
            out.append(w.capitalize())
    return " ".join(out)


# A document identity is a short NOUN PHRASE — a product name, an article
# title. A user's question is long and verb-led, and stamping one onto a page
# is corpus poisoning: the header is embedded AND lexically searchable, so
# every page fetched while researching a question starts matching that
# question. Measured on the live store: 421 chunks — uschamber.com business
# ideas, LinkedIn, a protein blog — carried the header "[help me to create a
# online digital campaign for nat b product for megawecare — linkedin.com]".
# "nat b" then looked corpus-wide, which disabled the precision channel for
# the one product name it most needed to find.
_MAX_TOPIC_WORDS = 5
_QUERY_SHAPED_RE = re.compile(
    r"^\s*(?:what|which|who|whom|whose|when|where|why|how|is|are|was|were|do|does|"
    r"did|can|could|should|would|will|help|tell|give|show|find|make|create|plan|"
    r"write|build|suggest|explain|compare|list|i\b|we\b|my\b|our\b)\b",
    re.IGNORECASE)


def _usable_topic(topic: str) -> str:
    """
    `topic` if it reads as a document descriptor, "" if it reads as a query.

    See `_MAX_TOPIC_WORDS`. Deliberately strict: a missing header costs a
    little retrieval quality, while a wrong one actively poisons the corpus
    and cannot be detected from the outside.
    """
    t = (topic or "").strip().strip("?.!")
    if not t or len(t.split()) > _MAX_TOPIC_WORDS or _QUERY_SHAPED_RE.match(t):
        return ""
    return t


def chunk_header(url: str = "", title: str = "", topic: str = "") -> str:
    """
    The one-line document identity prepended to every chunk before embedding.

    Kept SHORT and free — no LLM call. Anthropic's version asks a model to write
    a sentence situating the chunk in its document, which is better but costs a
    call per chunk. This project has a 200,000 token/day ceiling (invariant 32),
    so a per-chunk LLM pass would consume the entire daily budget on indexing
    and leave nothing to answer questions with. Title plus domain recovers most
    of the benefit for a product catalogue, where the document identity IS the
    product name.

    Returns "" when there is nothing identifying to say, so a chunk is never
    padded with noise.
    """
    name = (title or "").strip() or title_from_url(url)
    domain = ""
    if url:
        m = re.match(r"https?://([^/]+)", url)
        if m:
            domain = m.group(1).lower().removeprefix("www.")

    bits = [b for b in (name, _usable_topic(topic), domain) if b]
    # Drop a topic that merely repeats the title; duplicated tokens skew BM25
    # term frequency and make the header look like the most important sentence
    # in the chunk.
    seen, unique = set(), []
    for b in bits:
        key = b.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(b)
    return " — ".join(unique)


def contextualize(chunk: str, url: str = "", title: str = "",
                  topic: str = "") -> str:
    """
    `chunk` with its document identity prepended, ready to embed and to index.

    Applied at INDEX time, before embedding, so the stored vector carries the
    identity. Applying it only at query time would change nothing: the vectors
    already in Chroma would still be context-free.
    """
    header = chunk_header(url=url, title=title, topic=topic)
    if not header:
        return chunk
    # Idempotent: re-indexing a page must not stack headers.
    if (chunk or "").lstrip().startswith(f"[{header}]"):
        return chunk
    return f"[{header}]\n{chunk}"


_HEADER_RE = re.compile(r"^\s*\[[^\]\n]{1,160}\]\n")


def strip_header(chunk: str) -> str:
    """
    Remove the header again before the chunk is shown to a user or a model.

    The header helps retrieval and hurts synthesis: the model treats a bracketed
    line as a citation or a heading and sometimes copies it into the answer.
    """
    return _HEADER_RE.sub("", chunk or "", count=1)


# --- Conversational query resolution -------------------------------------

_PRONOUN_START_RE = re.compile(
    r"^\s*(?:and\s+|but\s+|so\s+|also\s+)?"
    r"(?:what|which|how|when|where|why|who|is|are|does|do|can|could|should|tell|give)?"
    r"\s*(?:about\s+)?"
    r"\b(it|its|it's|that|this|they|them|their|these|those|the same|there)\b",
    re.IGNORECASE,
)

# A follow-up rarely exceeds a handful of words: "and the dosage?", "in Kenya?"
_MAX_FOLLOWUP_TOKENS = 8


def looks_like_followup(query: str) -> bool:
    """
    Does this question depend on the previous turn to make sense?

    Two independent signals, either sufficient: it opens with a pronoun
    referring to something unnamed ("what about its dosage"), or it is a bare
    fragment with no subject of its own ("and in Kenya?", "side effects?").

    Deliberately conservative. Rewriting a self-contained question by pasting a
    stale entity in front of it is far worse than leaving a follow-up
    unresolved: the first silently answers the wrong question, the second
    merely retrieves poorly.
    """
    q = (query or "").strip()
    if not q:
        return False
    if _PRONOUN_START_RE.match(q):
        return True

    tokens = tokenize(q)
    if len(tokens) > _MAX_FOLLOWUP_TOKENS:
        return False
    # A fragment that names nothing capitalised and no digits has no subject of
    # its own. "side effects?" qualifies; "Zyntrix 400 dosage" does not.
    body = re.sub(r"^(and|but|so|also|what|how|about|ok|okay)\b\s*", "", q,
                  flags=re.IGNORECASE)
    has_own_subject = bool(re.search(r"[A-Z][a-z]|\d", body))
    return not has_own_subject and len(tokens) <= 5


def resolve_followup(query: str, history: Optional[Iterable[str]] = None,
                     last_entity: Optional[str] = None) -> str:
    """
    Rewrite a follow-up into a standalone question, or return it unchanged.

    Retrieval embeds the query text. "what about its dosage?" embeds to nothing
    useful — there is no subject in it — so the vector lands in an unrelated
    region and the answer is drawn from whatever happened to be nearby. The
    conversation history is already passed to intent detection; it was never
    used to fix the RETRIEVAL query, which is where it matters most.

    Deterministic and free: no LLM call, because a rewrite that needs a model
    would be skipped under quota exactly when the user is deep in a
    conversation and follow-ups are most likely.
    """
    q = (query or "").strip()
    if not q or not looks_like_followup(q):
        return q

    subject = (last_entity or "").strip() or _last_subject(history)
    if not subject:
        return q
    if subject.lower() in q.lower():
        return q

    return f"{q.rstrip('?').strip()} — {subject}"


_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z]*(?:[-\s][A-Z0-9][A-Za-z0-9]*){0,3})\b")


def _last_subject(history: Optional[Iterable[str]]) -> str:
    """
    The most recent proper noun in the conversation, newest turn first.

    A crude heuristic on purpose. `detect_intent_full` already returns a proper
    entity and should be preferred by the caller via `last_entity`; this is the
    fallback for when intent detection returned nothing, which happens whenever
    the model is in quota cooldown.
    """
    for turn in reversed(list(history or [])):
        text = str(turn or "")
        # Strip a leading role label ("User: ...", "Assistant: ...").
        text = re.sub(r"^\s*(user|assistant|you|bot)\s*:\s*", "", text,
                      flags=re.IGNORECASE)
        for cand in _ENTITY_RE.findall(text):
            cleaned = cand.strip()
            if len(cleaned) < 3:
                continue
            if cleaned.lower() in _STOPWORDS:
                continue
            # Sentence-initial capitals are not proper nouns. Require either a
            # second capitalised word or an internal digit ("Nova C", "Zyntrix 400").
            if not re.search(r"[-\s][A-Z0-9]|\d", cleaned):
                continue
            return cleaned
    return ""


# --- Retrieval quality metrics -------------------------------------------

def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str],
                k: int) -> float:
    """
    Fraction of the known-relevant items that appear in the top k.

    Separating this from end-to-end answer quality is the single most useful
    diagnostic a RAG system can have: it says whether a bad answer was caused
    by retrieval failing to find the evidence, or by generation failing to use
    it. Those have completely different fixes, and without this number the
    choice is guesswork — which is how weeks get spent tuning a reranker when
    the document was never retrieved at all.
    """
    if not relevant:
        return 1.0
    top = {_key(r) for r in retrieved[:k]}
    hits = sum(1 for r in relevant if _key(r) in top)
    return hits / len(relevant)


def mean_reciprocal_rank(retrieved: Sequence[str],
                         relevant: Sequence[str]) -> float:
    """
    1/rank of the first relevant item, 0.0 if none. Rewards ranking it FIRST.

    Recall@k says the evidence was somewhere in the pool; MRR says whether it
    survived the context budget. With ~8 chunks fitting under the TPM cap
    (invariant 16), rank 1 and rank 20 are the difference between an answer and
    a shrug.
    """
    keys = [_key(r) for r in relevant]
    for i, item in enumerate(retrieved):
        if _key(item) in keys:
            return 1.0 / (i + 1)
    return 0.0


def _key(item: object) -> str:
    """URLs compare without scheme, trailing slash or query string."""
    s = str(item or "").strip().lower()
    s = re.sub(r"^https?://(www\.)?", "", s)
    return s.split("?")[0].rstrip("/")


def spread_across_sources(items: List, keys: List[str], k: int,
                          max_per_key: int) -> List:
    """
    Up to `k` items in their existing (relevance) order, taking at most
    `max_per_key` from any one source.

    Relevance ranking alone concentrates: measured on "which bank has the
    lowest car loan interest rate", four comparison pages were read and the
    top eight chunks came from just TWO of them, so the answer could only name
    the banks those two pages happened to list. For a question that ranks
    across providers this is the difference between a two-item answer and a
    real comparison — each aggregator carries a different subset of the market,
    so coverage of SOURCES is coverage of the answer.

    Deliberately not a replacement for MMR, which suppresses near-duplicate
    passages within a source. This caps how much any single source can
    dominate, which MMR cannot express: two chunks from one page can be
    lexically diverse and still leave five other pages unread.

    If the cap leaves fewer than `k`, the best remaining items backfill
    regardless of source — a thin result set must never be made thinner.
    """
    if k <= 0 or not items:
        return []
    if max_per_key <= 0:
        return list(items[:k])

    counts: dict = {}
    chosen, held_back = [], []
    for item, key in zip(items, keys):
        bucket = key or ""
        if counts.get(bucket, 0) < max_per_key:
            counts[bucket] = counts.get(bucket, 0) + 1
            chosen.append(item)
            if len(chosen) == k:
                return chosen
        else:
            held_back.append(item)

    for item in held_back:
        if len(chosen) == k:
            break
        chosen.append(item)
    return chosen
