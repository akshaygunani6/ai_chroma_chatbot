# grounding.py
"""
Post-generation groundedness check.

Every safeguard in this project so far acts BEFORE the answer exists: prompt
rules, the relevance gate, citation validation, subject research. None of them
inspect what the model actually wrote. The failures that cost the most trust all
slipped through that gap:

    "silymarin, vitamin E, and B-complex"   - Hepalin Forte contains none of that
    "4-hour immunity lift"                  - Zyntrix 400 is an analgesic
    "United States, United Kingdom"         - markets the company does not sell in

Each of those is a concrete token that simply does not appear in the retrieved
context. Checking that is free: no model call, no latency, no tokens. It cannot
catch a fluent lie built entirely from real words, but it catches invented
figures, ingredients, brand names and places — which is what actually happened.

Deliberately advisory, not a gate. It reports what could not be verified; it does
not silently delete text, because a false positive that removes a correct
sentence is worse than a flagged one the reader can check.

Stdlib + no project imports, so it is unit-testable without the model stack.
"""

import re
from typing import Dict, List, Tuple

# A figure worth checking: a currency amount, or a number carrying a unit, a
# scale word or a dosage form. Bare integers are excluded — list numbering and
# "3 times daily" would produce nothing but noise.
#
# Alphabetic units need a trailing \b so "300 mg" does not match inside
# "300 mgx"; SYMBOL units must not have one. `%` is a non-word character, so
# `%\b` cannot match "47% reduction" — the boundary would have to fall between
# `%` and a space, which are both non-word. The whole unit list once sat inside
# a single `(?:...)\b` group, which meant NO PERCENTAGE WAS EVER CHECKED. A
# fabricated "clinically proven 40% improvement" is the single most damaging
# claim this module exists to catch, and it passed silently.
_ALPHA_UNITS = (r"mg|ml|kg|mcg|IU|KES|USD|INR|EUR|GBP|million|billion|thousand|"
                r"capsules?|tablets?|sachets?|years?|months?|weeks?|days?|g")
_SYMBOL_UNITS = r"%|₫"
_NUMERIC_CLAIM_RE = re.compile(
    rf"(?:[₹$€£]\s?\d[\d,.]*"
    rf"|\b\d[\d,.]*\s?(?:{_SYMBOL_UNITS})"
    rf"|\b\d[\d,.]*\s?(?:{_ALPHA_UNITS})\b)",
    re.IGNORECASE,
)

# Specifics that carry factual weight: ingredient names, brands, places,
# technical terms. Matched CASE-INSENSITIVELY — the fabrication that mattered
# most, "silymarin", is lowercase, and a capitals-only rule missed it entirely.
_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z-]{5,}\b")

# Generic vocabulary that would flood the report without carrying any claim.
# Business/marketing filler plus common long English words.
_GENERIC_TERMS = {
    # structure and marketing scaffolding
    "objective", "audience", "channel", "channels", "message", "messages",
    "messaging", "timeline", "budget", "metrics", "sources", "overall",
    "assumption", "assumptions", "actions", "campaign", "campaigns", "digital",
    "online", "marketing", "advertising", "content", "creative", "creatives",
    "strategy", "platform", "platforms", "targeting", "segment", "segments",
    "engagement", "impressions", "conversion", "conversions", "clicks",
    "awareness", "consideration", "retargeting", "influencer", "influencers",
    "newsletter", "landing", "carousel", "banner", "stories", "reminder",
    "instagram", "facebook", "youtube", "tiktok", "google", "linkedin",
    "analytics", "manager", "business", "account", "accounts", "tracking",
    "product", "products", "brand", "company", "customer", "customers",
    "adults", "urban", "areas", "residing", "interest", "interests",
    # common long English words
    "because", "between", "through", "however", "therefore", "включая",
    "available", "including", "important", "different", "following",
    "supports", "support", "provides", "provide", "contains", "contain",
    "increase", "improve", "improved", "reduce", "quality", "clinically",
    "formulated", "recommended", "suitable", "designed", "developed",
    "features", "benefits", "specific", "general", "national", "regional",
    "healthy", "health", "wellness", "lifestyle", "professional",
    # common verbs and connectives that carry no factual weight
    "supplies", "supply", "delivers", "deliver", "requires", "require",
    "ensures", "ensure", "enables", "enable", "highlights", "highlight",
    "includes", "include", "consider", "position", "positioning",
    "guidance", "approach", "focused", "focusing", "leverage", "utilise",
    "utilize", "promote", "promotes", "promoting", "showcase", "showcasing",
    "additional", "existing", "further", "already", "current", "currently",
    "example", "examples", "template", "templates", "response", "responses",
    # Ordinary English of six letters or more. Listed once rather than added
    # reactively: every one of these that slips through is a false alarm, and a
    # check that cries wolf gets ignored, which defeats the point.
    "across", "against", "almost", "always", "amount", "another", "around",
    "before", "behind", "better", "beyond", "cannot", "change", "common",
    "during", "either", "enough", "especially", "expect", "expected", "family",
    "figure", "figures", "follow", "friend", "gender", "getting", "growth",
    "helping", "higher", "himself", "impact", "inside", "instead", "itself",
    "larger", "leading", "listed", "little", "living", "longer", "making",
    "matter", "middle", "moment", "myself", "nearly", "notice", "number",
    "offers", "option", "options", "others", "outside", "people", "period",
    "person", "please", "points", "possible", "prefer", "public", "rather",
    "really", "reason", "recent", "relate", "remain", "result", "results",
    "return", "returns", "second", "series", "should", "similar", "simple",
    "single", "social", "source", "special", "spread", "starting", "status",
    "strong", "system", "taking", "themselves", "things", "though", "toward",
    # NOTE: "united" is deliberately absent — "United States" was one of the
    # invented markets this check exists to catch.
    # Words for talking ABOUT sources and documents. Every one of these was
    # flagged live on a single answer ("provided, reference, article, discuss,
    # detailing"), none of them a fabrication — exactly the noise that teaches
    # a reader to ignore the warning.
    "provided", "provide", "reference", "references", "referenced", "article",
    "articles", "discuss", "discusses", "discussed", "detail", "details",
    "detailing", "detailed", "listed", "listing", "mention", "mentions",
    "mentioned", "describe", "describes", "described", "outline", "outlines",
    "outlined", "states", "stated", "explains", "explained", "summary",
    "summarise", "summarize", "document", "documents", "content", "contents",
    "guidelines", "guideline", "principles", "principle", "practices",
    "specific", "specifically", "generally", "typically", "various", "several",
    "section", "sections", "chapter", "page", "pages", "website", "websites",
    "trying", "unless", "useful", "values", "versus",
    "waiting", "whether", "within", "without", "working", "worthy", "yourself",
}


def _looks_like_heading(line: str) -> bool:
    """Section headings are structure, not claims."""
    s = line.strip()
    if s.startswith("#"):
        return True
    if s.endswith(":") and len(s.split()) <= 5:
        return True
    # "**Target Audience**" alone on a line
    if re.fullmatch(r"\*{1,3}[^*]{1,40}\*{1,3}:?", s):
        return True
    return False

# Lines the answer itself marks as proposed rather than reported. Numbers here
# are the model's own suggestions and are supposed to be absent from sources.
_ASSUMPTION_HINTS = (
    "assum", "estimate", "target", "budget", "kpi", "allocation", "proposed",
    "suggest", "goal", "benchmark", "split", "spend", "timeline", "week ",
    "month ", "day ", "phase", "cadence", "roi", "roas", "ctr", "cpa", "cpc",
    "reach ", "impressions", "conversion",
)

# Lowercased for the same reason as _GENERIC_TERMS: the check is case-blind.
_NAME_STOPWORDS = {
    "objective", "audience", "channels", "message", "timeline", "budget",
    "metrics", "sources", "overall", "assumption", "actions", "first",
    "email", "search", "display", "suite", "launch", "phase", "action",
    "weekly", "monthly", "primary", "secondary", "tertiary",
}


def _normalise(text: str) -> str:
    """Lowercase, strip thousands separators and collapse whitespace."""
    t = (text or "").lower().replace(",", "").replace(" ", " ")
    t = t.replace(" ", " ").replace("‑", "-")
    return re.sub(r"\s+", " ", t)


def _is_assumption_line(line: str) -> bool:
    low = line.lower()
    return any(h in low for h in _ASSUMPTION_HINTS)


def extract_claims(answer: str) -> List[Tuple[str, str]]:
    """
    [(claim, kind), ...] worth verifying against the sources.

    Skips lines the answer marks as assumptions: a proposed budget is supposed
    to be absent from the context, and flagging it would drown the real signal.
    """
    claims: List[Tuple[str, str]] = []
    seen = set()
    body = (answer or "").split("**Sources:**")[0]

    for line in body.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith(("http", "|---", "---")):
            continue
        if _looks_like_heading(stripped):
            continue
        # A sentence about the sources asserts nothing that could be grounded
        # IN them. Checking it flags the words used to describe them and makes
        # a careful answer look unreliable.
        if is_meta_statement(stripped):
            continue
        assumed = _is_assumption_line(stripped)

        if not assumed:
            for m in _NUMERIC_CLAIM_RE.findall(stripped):
                key = _normalise(m)
                if key and key not in seen:
                    seen.add(key)
                    claims.append((m.strip(), "figure"))

        for m in _TERM_RE.findall(stripped):
            low = m.lower()
            if low in _GENERIC_TERMS or low in _NAME_STOPWORDS:
                continue
            if low in seen:
                continue
            seen.add(low)
            claims.append((m.strip(), "term"))

    return claims


# Wording that makes the sentence ABOUT the sources rather than a claim drawn
# from them. "No specific principles are listed in the provided sources" states
# an absence — there is nothing in it to verify, and checking it anyway flags
# the very words used to describe the sources ("provided", "reference",
# "article"), which is the purest form of crying wolf: the check contradicts an
# answer that was being appropriately careful.
_META_STATEMENT_HINTS = (
    "the sources", "the provided", "the retrieved", "the context",
    "not listed in", "do not contain", "does not contain", "not found in",
    "no specific", "not detailed", "without detailing", "were not available",
    "i could not find", "i could not read", "not mentioned in",
)


def is_meta_statement(line: str) -> bool:
    """Does this line describe the sources rather than assert something from them?"""
    low = (line or "").lower()
    return any(h in low for h in _META_STATEMENT_HINTS)


def check_grounding(answer: str, context: str, advisory: bool = False) -> Dict:
    """
    Which claims in the answer can be found in the retrieved context?

    `advisory=True` for a question that asked what to ADD or CHANGE. There the
    check must only look at FIGURES, never at terms. A recommendation is
    supposed to introduce words the sources never used — "quiz", "reminder",
    "carousel" are the answer, not fabrications — so checking terms scored a
    genuinely good page-improvement answer at 33% and flagged `dosage`,
    `instructions` and `interactive` as unverified. A badge that punishes an
    answer for doing what was asked is worse than no badge.

    Figures still matter under advisory: an invented "clinically proven 40%
    reduction" attached to a real product is a regulatory problem whatever the
    question was, and invariant 39 does not relax.

    Returns supported/unsupported lists and a ratio. A claim counts as supported
    when its normalised form appears in the normalised context — substring
    matching, so "26.7 g" is found inside "26.7 grams of protein".
    """
    claims = extract_claims(answer)
    if advisory:
        claims = [(c, kind) for c, kind in claims if kind == "figure"]
    if not claims:
        return {"total": 0, "supported": [], "unsupported": [], "ratio": 1.0}

    haystack = _normalise(context)
    supported, unsupported = [], []
    for claim, kind in claims:
        needle = _normalise(claim)
        # Figures are also matched without their unit: sources write "26.7 g",
        # "26.7g" and "26.7 grams" interchangeably.
        bare = re.sub(r"[^\d.]", "", needle) if kind == "figure" else needle
        if needle in haystack or (kind == "figure" and bare and bare in haystack):
            supported.append(claim)
        else:
            unsupported.append(claim)

    total = len(claims)
    return {
        "total": total,
        "supported": supported,
        "unsupported": unsupported,
        "ratio": len(supported) / total if total else 1.0,
    }


def grounding_note(report: Dict, limit: int = 6) -> str:
    """
    A short advisory appended to the answer, or "" when everything checks out.

    Names the specific unverified items rather than giving a vague warning: the
    reader can then check exactly those, which is the difference between a
    useful caution and noise.
    """
    unsupported = report.get("unsupported") or []
    if not unsupported or report.get("total", 0) == 0:
        return ""
    shown = ", ".join(f"`{u}`" for u in unsupported[:limit])
    more = f" and {len(unsupported) - limit} more" if len(unsupported) > limit else ""
    return (
        f"\n\n> **Not verified against the sources:** {shown}{more}. "
        "These may be correct, but they were not found in the pages retrieved — "
        "confirm before relying on them."
    )
