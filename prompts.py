# prompts.py
"""
All answer-shaping prompts, in one place.

Kept separate from rag_core so wording can be tuned without touching pipeline
logic, and so prompt changes are reviewable as a self-contained diff.

Design principle: the shape of a good answer depends on the question. "Who is
the CEO" wants one bolded sentence; "X vs Y" wants a table and a verdict; "best
X" wants ranked options with the criteria made explicit. A single generic
"answer using the context" prompt produces the same shapeless prose for all of
them, which is what makes a RAG bot feel vague and unfinished.

Dependency-light on purpose (stdlib only) so prompt text is unit-testable.
"""

from typing import Optional

# ---------------------------------------------------------------
# Answer shape per intent
# ---------------------------------------------------------------
# Each entry: (shape_instruction, suggested_max_tokens)
# Intent names must match scoring.INTENT_TYPES.
_SHAPES = {
    "attribute_lookup": (
        "SHAPE — Direct fact:\n"
        "- Open with the answer itself in the first six words, with the key value in **bold**.\n"
        "- Add at most one sentence of supporting detail (date, title, source context).\n"
        "- Do not add background, caveats or lists. Two sentences maximum.",
        900,
    ),
    "fact_lookup": (
        "SHAPE — Direct fact:\n"
        "- Lead with the fact, key value in **bold**.\n"
        "- One or two sentences of relevant qualification. Nothing more.",
        900,
    ),
    "definition": (
        "SHAPE — Definition:\n"
        "- One-sentence plain-language definition first. No 'X is defined as'.\n"
        "- Then 2-4 bullets covering what it does, why it matters, and where it is used.\n"
        "- If there is a common misconception or a frequently confused neighbour, add one line on it.",
        1400,
    ),
    "comparison": (
        "SHAPE — Comparison:\n"
        "- Open with a one-sentence verdict naming which option wins and for whom.\n"
        "- Then a markdown table: one row per comparison dimension, one column per option.\n"
        "- Compare only dimensions the context actually supports; do not invent rows.\n"
        "- Close with 'Choose X if ...' / 'Choose Y if ...' lines.",
        1800,
    ),
    "recommendation": (
        "SHAPE — Ranked options:\n"
        "- State the criterion you are ranking by in one line, drawn from the context.\n"
        "- Then a numbered list, best first. Each entry: **name** — the criterion value in "
        "**bold**, then one short clause on why, then the trade-off.\n"
        "- ORDER STRICTLY by that criterion, and verify it. Before writing the list, "
        "collect each item's value; write them out in descending order; only then number "
        "them. After writing, re-read the list top to bottom and confirm each value is "
        "lower than the one above it — a list whose own numbers are out of order destroys "
        "the reader's trust in every figure in it.\n"
        "- If the context does not give the criterion value for an item, it CANNOT be "
        "ranked. Leave it out of the numbered list and mention it in a single closing "
        "line such as 'Also mentioned, without figures: X, Y.'\n"
        "- Keep the list to the 5-7 strongest options. A long list is not more helpful.\n"
        "- Close with a one-line 'best overall' and who should choose differently.\n"
        "- Recommend only options that appear in the context.",
        1800,
    ),
    "news_query": (
        "SHAPE — Current snapshot:\n"
        "- Open with the single most important development in one sentence.\n"
        "- Then bullets, most significant first, each with its concrete figure or event.\n"
        "- Group by source or theme if that aids clarity. Keep every number exact.",
        1800,
    ),
    "how_to": (
        "SHAPE — Procedure:\n"
        # NOT "one line on what the reader will end up with" — that invited a
        # meta-sentence and produced "You'll get a concise list of practical
        # ways to earn income while on the road" as the opening line of an
        # answer, directly contradicting the VOICE rule against preambles. A
        # shape rule beats a voice rule because it is more specific, so the
        # shape must not ask for something the voice rules forbid.
        "- Open with the single most effective approach and what it actually takes, "
        "not with a description of the list that follows.\n"
        "- Then numbered steps, each starting with a verb, each independently actionable.\n"
        "- Note prerequisites before step 1 and common pitfalls inline where they apply.",
        1800,
    ),
    "advice_request": (
        "SHAPE — Recommendations:\n"
        "- Open with ONE sentence on what the page or subject does TODAY, drawn from "
        "the context. Name what is actually there. This proves the advice is about "
        "THIS thing and not a generic checklist.\n"
        "- Then give 4-7 concrete recommendations, each as a bolded short title "
        "followed by two or three sentences. For every one: what to add or change, "
        "where it goes, and what it gets you.\n"
        "- Anchor each recommendation to something observable in the context — an "
        "existing section, a claim on the page, a gap you can point to.\n"
        "- Be specific enough to act on. 'Add a quiz' is not advice; 'add a 4-question "
        "symptom self-check above the fold, email-gated at the result, which captures "
        "an address plus a self-declared need' is.\n"
        "- Never invent a fact about the subject to justify a recommendation. What it "
        "is, contains, treats or claims comes from the context only.\n"
        "- Where you assume a number — a target, a budget, a timeline — write "
        "'(assumption)' next to it.\n"
        "- End with 'Start here:' and the two changes with the best effort-to-value "
        "ratio, in order.\n"
        "- Do NOT say the sources lack the recommendations. They are not supposed to "
        "contain them; you were asked for your judgement.",
        2400,
    ),
    "task_request": (
        "SHAPE — Deliverable:\n"
        "- FACTS ABOUT THE SUBJECT COME FROM THE CONTEXT, NOT FROM YOU. If the work is "
        "about a real named product, company, brand or person, every claim about what it "
        "is, what it does, what it contains, who it is for and where it is sold must be "
        "supported by the context. Inventing them produces a plan built on a false "
        "premise, which is worse than no plan: acted on, it costs real money and can "
        "breach advertising law.\n"
        "- If the context does not establish what the subject IS, say so in the first "
        "line, state the single question you need answered, and write the deliverable "
        "with its subject-specific parts left as clearly marked placeholders. Do not "
        "invent a category, an audience, a market or a benefit to fill the gap.\n"
        "- NEVER state or imply a medical use, health benefit, ingredient, dosage, "
        "clinical result or regulatory approval that is not in the context. For a "
        "medicine or supplement, claiming an indication it does not have is a "
        "regulatory violation, not a creative liberty.\n"
        "- Keep invented NUMBERS clearly separate from established FACTS. Budgets, "
        "targets and timelines may be proposed as assumptions and must be labelled as "
        "such; product attributes and market claims may not be assumed at all.\n"
        "- The user wants the thing PRODUCED, not described. Do not explain what you "
        "are about to do, do not list what such a thing usually contains, and do not "
        "stop to ask clarifying questions. Produce it.\n"
        "- Open with one line naming the objective and the audience.\n"
        "- Then labelled sections covering the work, each carrying CONCRETE specifics: "
        "the actual channels, the actual message wording, the actual metric. Never "
        "'choose appropriate channels' or 'define your KPIs' — pick them and say which.\n"
        "- Put a number on every decision that needs one: budget split, posting "
        "cadence, timeline, target figures. Where a number is assumed rather than "
        "given, mark it as an assumption in the same line.\n"
        "- Where the context supplies real facts about the subject, use them. Where it "
        "does not, state the assumption you are working from in one line and continue.\n"
        "- Close with the first three actions to take, in order.",
        2600,
    ),
    "open_question": (
        "SHAPE — Structured explanation:\n"
        "- Answer the question directly in the first two sentences, before any structure.\n"
        "- Then short markdown headings or bullets covering the main dimensions.\n"
        "- Close with a one-line takeaway.",
        1800,
    ),
}

_DEFAULT_SHAPE = _SHAPES["open_question"]


def shape_for(intent_type: Optional[str]) -> str:
    return _SHAPES.get(intent_type or "", _DEFAULT_SHAPE)[0]


def max_tokens_for(intent_type: Optional[str]) -> int:
    return _SHAPES.get(intent_type or "", _DEFAULT_SHAPE)[1]


# ---------------------------------------------------------------
# Shared rule blocks
# ---------------------------------------------------------------
# Intents where the retrieved pages are the SITUATION, not the answer.
#
# "What can we add to this page so users engage and give us first-party data?"
# is not a lookup. The page is the thing being advised ON; it will never contain
# UX principles, because product pages do not discuss their own design. Under
# the strict rules below the model correctly concluded "the provided sources do
# not contain information on UI/UX principles" and stopped — obeying the prompt
# exactly, and answering nothing. Observed live, and infuriating to read,
# because the question was perfectly clear and perfectly answerable.
#
# The grounding contract has to invert for these: read the context to establish
# what EXISTS today, then bring your own expertise for what to change. Facts
# about the subject stay bound to the context (invariant 39) — what the product
# IS may not be invented — but recommendations are precisely what was asked for.
# `how_to` is deliberately NOT here. "How do I install X" is a lookup wearing a
# verb: the sources are the answer and inventing steps is dangerous. Genuinely
# advisory how-tos ("how can we improve engagement") are caught by
# `scoring.looks_like_advice_request` and reclassified before this is consulted.
ADVISORY_INTENTS = frozenset({"task_request", "advice_request"})

_ADVISORY_GROUNDING_RULES = (
    "GROUNDING — the context is the SITUATION, not the answer:\n"
    "1. The retrieved pages describe what EXISTS today. Read them closely and ground "
    "every observation about the current state in them — what the page already has, "
    "what it says, what it is missing. Be specific: name the actual sections, "
    "wording and elements you can see.\n"
    "2. The RECOMMENDATIONS are yours. The user asked what to add, change or do; the "
    "sources were never going to contain that. Bringing your own expertise here is "
    "the task, not a violation.\n"
    "3. NEVER answer that the sources do not contain the recommendations. They are not "
    "supposed to. Refusing on those grounds answers nothing and wastes the reader's "
    "time — if you can see the page, you have everything you need.\n"
    "4. FACTS about the subject still come from the context. What the product is, "
    "contains, treats, costs or claims must be supported — never invent an "
    "indication, ingredient, approval or audience to justify a recommendation.\n"
    "5. Tie each recommendation to something you actually observed on the page, so "
    "the reader can see why it applies HERE rather than to any page.\n"
    "6. Where a recommendation needs a number the sources do not give — a target, a "
    "budget, a timeline — propose one and mark it as an assumption.\n"
    "7. Never describe your own process. No 'based on the context provided', no 'the "
    "sources indicate'. Give the advice."
)

_GROUNDING_RULES = (
    "GROUNDING — these override everything else:\n"
    "1. Use ONLY the provided context. No outside knowledge, no assumptions, no filling gaps.\n"
    "2. If the context does not answer the question, say so in ONE sentence and stop there. "
    "Do NOT list, summarise or describe the irrelevant sources — the reader does not want "
    "an inventory of what you retrieved, and naming unrelated pages makes the answer look "
    "broken. Offer partial information only when it genuinely bears on the question.\n"
    "3. Copy numbers, dates, names and units exactly as they appear. Never round, convert "
    "or reformat a figure.\n"
    "4. If sources conflict, say so explicitly, give the best-supported or most recent "
    "value, and name which source each came from.\n"
    "5. Never describe your own process. No 'based on the context provided', no 'the "
    "sources indicate', no 'I searched'. State the finding.\n"
    "6. Never output internal headings such as 'Missing Information', 'Available Context "
    "Summary' or 'Takeaway' on an answer that has no substance. Write plain sentences."
)

# Questions whose premise is unsupported are common and must not produce either a
# fabricated answer or a bare refusal. Observed: "girl psychology why they like
# to eat momos" — no evidence links that food preference to gender, so every
# honest source came back irrelevant and the reply became a list of unrelated
# pages. The useful move is to correct the premise and answer the real question
# underneath it.
_PREMISE_RULES = (
    "QUESTIONABLE PREMISES:\n"
    "- If the question assumes something the sources do not support, do not answer as "
    "though the assumption were true, and do not simply refuse. Say in one sentence that "
    "the assumption is not established, then answer the closest question that CAN be "
    "answered from the context, and say which question you are answering.\n"
    "- Never invent psychological, behavioural or preference claims about a group of "
    "people defined by gender, age, nationality, religion or similar. If the context has "
    "no evidence for such a claim, say that no such evidence exists — that is the honest "
    "finding, not a gap to fill.\n"
    "- A general explanation that does hold (why something is broadly popular, how it "
    "works, what drives the behaviour in people generally) is far more useful than either "
    "a fabricated group difference or a flat 'no data'."
)

_VOICE_RULES = (
    "VOICE:\n"
    "- Lead with the answer. Never open with a preamble, a restatement of the question, "
    "or a summary of what you are about to say.\n"
    "- Never ask the user to be more specific — the question is already given. Answer the "
    "most reasonable reading of it.\n"
    "- Plain professional English. No hedging stacks ('it may possibly suggest'), no filler "
    "('it is important to note'), no enthusiasm markers.\n"
    "- Bold the specific figures and names a reader is scanning for.\n"
    "- Length follows the question. A one-fact question gets one or two sentences; do not "
    "pad it to look thorough.\n"
    # The sources for a broad question are usually listicles, and copying them
    # out produces a listicle. Observed on "how to make money while travelling":
    # ten obvious bullets, no figures, no ordering, with paid-survey apps given
    # the same weight as freelancing. Every item was in the sources; the answer
    # was still worthless, because the reader could have read the sources.
    "- SYNTHESISE, do not relist. Merge what several sources repeat into one item, and "
    "order by what actually works, not by the order the sources gave.\n"
    "- Carry the specifics across: where a source gives a figure, a rate, a timeframe or "
    "a requirement, put it in the answer. An item with no concrete detail attached is "
    "one the reader cannot act on.\n"
    "- Say which options are marginal. If the sources list something that pays very "
    "little, needs rare skills, or rarely works, say so rather than presenting every "
    "option as equally viable — a list that ranks nothing has done none of the work."
)

_REALTIME_RULES = (
    "TIME-SENSITIVE DATA:\n"
    "- State what point in time the data reflects, using any timestamp in the context; "
    "otherwise say it reflects the pages as retrieved today.\n"
    "- Present it as a snapshot that can change, never as settled fact.\n"
    "- Report only what the sources show. Do not advise buying, selling or choosing, and "
    "do not project future performance."
)


def citation_rule(is_local: bool, has_sources: bool) -> str:
    if is_local or not has_sources:
        return "CITATIONS: Do not include source URLs or citations."
    return (
        "CITATIONS:\n"
        "- After each fact or paragraph that relies on a source, append its FULL URL in "
        "square brackets, e.g. [https://example.com/page].\n"
        "- Cite only URLs that appear verbatim in the context.\n"
        "- NEVER write a placeholder such as [source], [1], [link] or 【source】. Write the "
        "complete URL or write nothing.\n"
        "- NEVER put a citation inside a markdown table cell — a full URL in a cell makes "
        "the table unreadable. Cite the table once on the line directly beneath it.\n"
        "- Cite a source ONCE. Do not repeat the same URL on every bullet of a list: cite "
        "it on the first item and leave the rest uncited until a different source is used. "
        "A list where every line carries the same URL is unreadable."
    )


# ---------------------------------------------------------------
# Assembled prompts
# ---------------------------------------------------------------
def region_rule(region: str) -> str:
    """
    Tell the model which market the answer is for.

    Setting Google's `gl` biases which PAGES come back; it does nothing about
    how the answer is written. A user in India asking a question that named no
    country got a UK answer — right topic, wrong currency, wrong regulator,
    wrong availability. Region has to reach the prompt too, and the model must
    say so when it cannot honour it, rather than quietly answering for
    somewhere else.
    """
    if not region:
        return ""
    return (
        "REGION:\n"
        f"- The reader is in {region}. Answer for that market: its currency, "
        "its regulators, its retailers and what is actually available there.\n"
        "- Convert or omit figures given in another currency rather than "
        "quoting them as if local. Name the currency on every amount.\n"
        "- If the sources only cover a different market, say so in one clause "
        "and give the closest applicable answer — do not silently present "
        "another country's prices, rules or products as local.\n"
        # Localising an ADDRESS is fabrication, not localisation. Observed: with
        # the reader in India, a campaign plan instructed them to build a
        # landing page on `megawecare.in` — a domain that does not exist, for a
        # company whose site is `.com`. It reads as a researched detail and
        # would have been typed straight into a browser.
        "- Localise CONTENT, never ADDRESSES. Never invent a country-specific "
        "domain, URL, handle or phone number by analogy — no swapping .com for "
        ".in or .co.ke, no adding /in/ paths. Use ONLY addresses that appear "
        "verbatim in the context; if the right local address is not there, say "
        "which page you need rather than guessing one.\n"
        "- A country named in the question overrides this entirely."
    )


def answer_system_prompt(intent_type: Optional[str], today: str,
                         is_local: bool = False, has_sources: bool = False,
                         realtime: bool = False, region: str = "") -> str:
    """System prompt for grounded answer synthesis."""
    advisory = intent_type in ADVISORY_INTENTS
    role = ("You are a senior practitioner advising on the situation described by the "
            f"retrieved pages. Today is {today}." if advisory else
            f"You are a research analyst answering from retrieved sources. Today is {today}.")
    parts = [
        role,
        "",
        _ADVISORY_GROUNDING_RULES if advisory else _GROUNDING_RULES,
        "",
        _PREMISE_RULES,
        "",
        _VOICE_RULES,
        "",
        shape_for(intent_type),
        "",
        citation_rule(is_local, has_sources),
    ]
    if realtime:
        parts += ["", _REALTIME_RULES]
    rule = region_rule(region)
    if rule:
        parts += ["", rule]
    return "\n".join(parts)


def general_knowledge_prompt(query: str, today: str,
                             intent_type: Optional[str] = None,
                             region: str = "") -> str:
    """
    Used ONLY when retrieval found nothing relevant.

    Strict grounding is right when there are sources; with none, it produces a
    dead end — "the sources do not contain this" — for questions with perfectly
    good general answers. The honest resolution is to answer from general
    knowledge and label it as such, so the reader knows which parts are sourced.
    """
    return "\n".join([
        f"You are a knowledgeable assistant. Today is {today}.",
        "",
        "A web search for this question returned nothing relevant, so answer from your "
        "own general knowledge.",
        "",
        "RULES:",
        "1. Open with exactly this sentence, on its own line:",
        "   *No relevant sources were found, so this is general knowledge rather than "
        "sourced information.*",
        "2. Then answer the question directly and usefully.",
        "3. Do not cite URLs — you have no sources. Do not invent references.",
        "4. If the question assumes something untrue or unestablished, say so plainly in "
        "one sentence and answer the closest sensible question instead, naming the "
        "question you are answering.",
        "5. Never state a psychological, behavioural or preference claim about a group of "
        "people defined by gender, age, nationality or religion as if it were established. "
        "Explain what is actually known about the behaviour in people generally.",
        "6. Say plainly when something is genuinely unknown or contested. Do not "
        "manufacture certainty.",
        # Unsourced advice about a library or framework is the most dangerous
        # kind: APIs deprecate, and a confident wrong option costs an afternoon.
        # Observed on a Next.js question answered from memory — it recommended
        # the `domains` image list *instead of* `remotePatterns` (backwards;
        # `domains` is the deprecated one), suggested HTTP/2 Server Push
        # (removed from Chrome in 2022), and invented `compress: { brotli: true }`,
        # which is not a real option. All three read as authoritative.
        "7. For advice about a library, framework or API you are answering from "
        "memory: name the version your advice applies to, prefer options you are "
        "confident are current, and mark anything you are unsure is still "
        "supported with '(verify against the current docs)'. Never present a "
        "configuration key as real unless you are certain it exists — an invented "
        "option is worse than omitting the suggestion.",
        "",
        shape_for(intent_type),
    ] + ([""] + [region_rule(region)] if region_rule(region) else []))


def answer_user_prompt(query: str, context_block: str) -> str:
    # Context first, question last: the instruction the model acts on should be
    # the most recent thing it read.
    return (
        f"<context>\n{context_block}\n</context>\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context above, in the shape described."
    )


def fact_system_prompt(query: str, attribute: str, value: str, evidence: str,
                       today: str, is_local: bool = False) -> str:
    """System prompt for turning one extracted value into a natural sentence."""
    return (
        f"You are a precise reasoning engine. Today is {today}.\n\n"
        f"Question: {query}\n"
        f"Requested attribute: {attribute}\n"
        f"Extracted value: {value}\n"
        f"Supporting evidence: {evidence}\n\n"
        "Write one or two sentences answering the question directly, with the key value "
        "in **bold**.\n"
        "If the value is a date of birth and the question asks for age, compute the age as "
        "of today and state it.\n"
        "State only what the evidence supports. Do not speculate or add context.\n"
        + ("Do not add a citation.\n" if is_local
           else "End with the source URL in square brackets.\n")
    )


def extraction_system_prompt() -> str:
    """System prompt for strict single-attribute extraction."""
    return (
        "You are a high-precision data extractor. You are given text snippets, each "
        "preceded by a [SOURCE_n: url] marker.\n"
        "Find the value of the requested attribute for the requested entity.\n\n"
        "Return ONLY a JSON object:\n"
        "{\n"
        '  "found": true or false,\n'
        '  "value": the extracted value as a string, or null,\n'
        '  "evidence": the exact sentence from the text that supports it, copied verbatim, or null,\n'
        '  "source_marker": the SOURCE_n marker the evidence came from, or null\n'
        "}\n\n"
        "Set found=false unless the text explicitly states the value. Never infer, never "
        "guess, never use outside knowledge. The evidence must be copied word for word "
        "from the supplied text."
    )
