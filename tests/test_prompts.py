"""
Tests for the prompt layer.

prompts.py is stdlib-only by design, so these run without torch/chromadb.
They guard the properties that actually change answer quality: that each
question type gets its own answer shape, that grounding rules are always
present, and that citation rules match the retrieval situation.
"""
import pytest

import prompts
from scoring import INTENT_TYPES

TODAY = "August 24, 2026"


# ---------------------------------------------------------------
# Shape selection
# ---------------------------------------------------------------
def test_every_intent_has_a_shape():
    """A missing shape silently degrades that intent to generic prose."""
    for intent in INTENT_TYPES:
        assert intent in prompts._SHAPES, f"no answer shape defined for {intent}"


def test_unknown_intent_falls_back_without_raising():
    assert prompts.shape_for("nonsense") == prompts.shape_for("open_question")
    assert prompts.shape_for(None) == prompts.shape_for("open_question")
    assert prompts.max_tokens_for("nonsense") > 0


@pytest.mark.parametrize("intent,marker", [
    ("attribute_lookup", "Two sentences maximum"),
    ("comparison", "markdown table"),
    ("recommendation", "numbered list"),
    ("how_to", "numbered steps"),
    ("definition", "misconception"),
    ("news_query", "most important development"),
])
def test_shapes_are_actually_distinct(intent, marker):
    """Each shape must carry its own concrete instruction, not boilerplate."""
    assert marker in prompts.shape_for(intent)


def test_terse_intents_get_smaller_budgets_than_structured_ones():
    assert prompts.max_tokens_for("attribute_lookup") < prompts.max_tokens_for("comparison")
    assert prompts.max_tokens_for("fact_lookup") < prompts.max_tokens_for("how_to")


# ---------------------------------------------------------------
# Grounding and voice always present
# ---------------------------------------------------------------
LOOKUP_INTENTS = [i for i in INTENT_TYPES if i not in prompts.ADVISORY_INTENTS]


@pytest.mark.parametrize("intent", LOOKUP_INTENTS)
def test_strict_grounding_for_lookup_intents(intent):
    """For a question about what IS, the sources are the answer."""
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "ONLY the provided context" in p
    assert "Never infer" in p or "no assumptions" in p
    # Admitting ignorance must always be licensed, or the model guesses.
    assert "does not answer the question" in p


@pytest.mark.parametrize("intent", sorted(prompts.ADVISORY_INTENTS))
def test_advisory_intents_may_use_their_own_expertise(intent):
    """
    For a question about what SHOULD BE, the sources are the situation.

    Live failure: "what UI/UX features can we add to this page so users engage
    and give us first-party data" was answered "the provided sources do not
    contain information on UI/UX principles". The page was retrieved and the
    question was clear; the strict contract simply did not fit it. A product
    page never discusses its own design.
    """
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "ONLY the provided context" not in p
    assert "SITUATION, not the answer" in p
    assert "RECOMMENDATIONS are yours" in p
    # The exact refusal that made this necessary must be forbidden by name.
    assert "NEVER answer that the sources do not contain the recommendations" in p


@pytest.mark.parametrize("intent", sorted(prompts.ADVISORY_INTENTS))
def test_advisory_intents_still_cannot_invent_product_facts(intent):
    """
    Invariant 39 survives the relaxation: recommendations are free, claims
    about what the subject IS are not.
    """
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "FACTS about the subject still come from the context" in p


def test_how_to_stays_strict():
    """
    "How do I install X" is a lookup wearing a verb — the sources are the
    answer and invented steps are dangerous. Advisory how-tos are reclassified
    to advice_request before the prompt is built.
    """
    assert "how_to" not in prompts.ADVISORY_INTENTS
    p = prompts.answer_system_prompt("how_to", TODAY, has_sources=True)
    assert "ONLY the provided context" in p


@pytest.mark.parametrize("intent", INTENT_TYPES)
def test_no_process_narration_rule_present(intent):
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "based on the context provided" in p  # the banned phrase is named


def test_todays_date_is_injected():
    assert TODAY in prompts.answer_system_prompt("fact_lookup", TODAY)


# ---------------------------------------------------------------
# Citations
# ---------------------------------------------------------------
def test_web_answers_require_full_urls_and_ban_placeholders():
    rule = prompts.citation_rule(is_local=False, has_sources=True)
    assert "FULL URL" in rule
    assert "[source]" in rule and "【source】" in rule


def test_citations_are_kept_out_of_table_cells():
    """A full URL inside a table cell makes the table unreadable."""
    rule = prompts.citation_rule(is_local=False, has_sources=True)
    assert "table cell" in rule
    assert "beneath it" in rule


@pytest.mark.parametrize("is_local,has_sources", [(True, True), (True, False), (False, False)])
def test_citations_suppressed_when_there_is_nothing_to_cite(is_local, has_sources):
    rule = prompts.citation_rule(is_local=is_local, has_sources=has_sources)
    assert "Do not include source URLs" in rule


def test_local_answers_do_not_request_citations():
    p = prompts.answer_system_prompt("fact_lookup", TODAY, is_local=True, has_sources=True)
    assert "Do not include source URLs" in p


# ---------------------------------------------------------------
# Realtime
# ---------------------------------------------------------------
def test_realtime_adds_snapshot_and_no_advice_rules():
    p = prompts.answer_system_prompt("news_query", TODAY, has_sources=True, realtime=True)
    assert "snapshot" in p
    assert "Do not advise buying, selling" in p


def test_realtime_rules_absent_when_not_realtime():
    p = prompts.answer_system_prompt("definition", TODAY, has_sources=True, realtime=False)
    assert "Do not advise buying, selling" not in p


# ---------------------------------------------------------------
# User prompt
# ---------------------------------------------------------------
def test_user_prompt_puts_question_after_context():
    """The instruction acted on should be the most recent thing read."""
    p = prompts.answer_user_prompt("What is X?", "some retrieved text")
    assert p.index("some retrieved text") < p.index("What is X?")
    assert "<context>" in p and "</context>" in p


def test_extraction_prompt_demands_verbatim_evidence_and_json():
    p = prompts.extraction_system_prompt()
    assert "word for word" in p
    assert '"found"' in p and '"source_marker"' in p


def test_fact_prompt_carries_the_extracted_value_and_dob_rule():
    p = prompts.fact_system_prompt(
        query="How old is X?", attribute="age", value="1961-01-15",
        evidence="X was born on January 15, 1961.", today=TODAY,
    )
    assert "1961-01-15" in p
    assert "compute the age" in p


# ---------------------------------------------------------------
# Unanswerable questions and unsupported premises
# ---------------------------------------------------------------
@pytest.mark.parametrize("intent", LOOKUP_INTENTS)
def test_irrelevant_sources_are_not_summarised(intent):
    """
    Regression: asked "girl psychology why they like to eat momos", the answer
    listed the unrelated pages it had retrieved — a Reddit potty-training thread
    among them — under headings like "Available Context Summary". That is
    internal retrieval debris, not an answer.
    """
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "ONE sentence" in p
    assert "Do NOT list, summarise or describe the irrelevant sources" in p
    assert "Available Context Summary" in p      # named as forbidden output
    assert "Missing Information" in p


@pytest.mark.parametrize("intent", INTENT_TYPES)
def test_unsupported_premises_are_corrected_not_answered(intent):
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "not established" in p
    assert "closest question that CAN be answered" in p


@pytest.mark.parametrize("intent", INTENT_TYPES)
def test_group_stereotypes_are_never_invented(intent):
    """
    The failure mode to avoid is inventing gender/nationality psychology to
    satisfy a question. Absence of evidence is the finding, not a gap to fill.
    """
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "Never invent psychological, behavioural or preference claims" in p
    assert "gender" in p


def test_premise_rules_do_not_encourage_refusal():
    """A bare refusal is also a failure: answer the answerable part."""
    p = prompts.answer_system_prompt("open_question", TODAY, has_sources=True)
    assert "do not simply refuse" in p
    assert "broadly popular" in p


# ---------------------------------------------------------------
# task_request shape
# ---------------------------------------------------------------
def test_task_request_shape_demands_a_produced_artifact():
    """
    Regression: a campaign request produced two sentences of "start with a clear
    value proposition, then build a multi-channel plan" — a description of a
    campaign rather than a campaign.
    """
    shape = prompts.shape_for("task_request")
    assert "PRODUCED" in shape
    assert "do not stop to ask clarifying questions" in shape.lower()
    assert "choose appropriate channels" in shape       # named as forbidden vagueness


def test_task_request_gets_a_large_budget():
    """A deliverable needs room; the two-sentence cap is what broke this."""
    assert prompts.max_tokens_for("task_request") >= 2000
    assert prompts.max_tokens_for("task_request") > prompts.max_tokens_for("attribute_lookup")


def test_task_request_requires_concrete_numbers():
    shape = prompts.shape_for("task_request")
    assert "number on every decision" in shape
    assert "assumption" in shape


# ---------------------------------------------------------------
# Fabrication guards on deliverables
# ---------------------------------------------------------------
def test_task_shape_forbids_inventing_product_facts():
    """
    Regression: asked to plan a campaign for "Zyntrix 400 of Vitalis Health", the
    assistant never looked the product up and described an ibuprofen analgesic
    as an "immune support supplement" with a "4-hour immunity lift", aimed at a
    US market the company does not sell in. A plan built on invented facts is
    worse than no plan.
    """
    shape = prompts.shape_for("task_request")
    assert "FACTS ABOUT THE SUBJECT COME FROM THE CONTEXT" in shape
    assert "Do not invent a category, an audience, a market or a benefit" in shape


def test_task_shape_bans_unsupported_medical_claims():
    """Claiming an indication a medicine does not have is a regulatory matter."""
    shape = prompts.shape_for("task_request")
    assert "medical use" in shape
    assert "regulatory violation" in shape


def test_task_shape_separates_assumed_numbers_from_asserted_facts():
    """Budgets may be proposed; product attributes may not."""
    shape = prompts.shape_for("task_request")
    assert "invented NUMBERS clearly separate from established FACTS" in shape
    assert "product attributes and market claims may not be assumed" in shape


def test_task_shape_asks_rather_than_guesses_when_the_subject_is_unknown():
    shape = prompts.shape_for("task_request")
    assert "state the single question you need answered" in shape


# ---------------------------------------------------------------
# Shapes must not contradict the voice rules
# ---------------------------------------------------------------
def test_how_to_shape_does_not_invite_a_preamble():
    """
    Live failure: the how_to shape said "One line on what the reader will end
    up with", so the answer opened "You'll get a concise list of practical ways
    to earn income while on the road" — exactly what VOICE forbids. A shape
    rule beats a voice rule because it is more specific, so a shape must never
    ask for something the voice rules ban.
    """
    shape = prompts.shape_for("how_to")
    assert "what the reader will end up with" not in shape
    assert "not with a description of the list" in shape


@pytest.mark.parametrize("intent", INTENT_TYPES)
def test_no_shape_asks_for_a_summary_of_the_answer(intent):
    shape = prompts.shape_for(intent).lower()
    for banned in ("what the reader will end up with",
                   "summarise what follows", "describe what you will"):
        assert banned not in shape


@pytest.mark.parametrize("intent", INTENT_TYPES)
def test_synthesis_is_required_everywhere(intent):
    """
    Copying the sources out produces a listicle. Observed: ten obvious bullets,
    no figures, no ordering, paid-survey apps weighted equally with freelancing.
    Every item was in the sources; the answer was still worthless.
    """
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    assert "SYNTHESISE, do not relist" in p
    assert "where a source gives a figure" in p.lower()
    assert "which options are marginal" in p.lower()


# ---------------------------------------------------------------
# Prompt budget: rules are not free
# ---------------------------------------------------------------
# The binding constraint is TPM, not the context window (invariant 8). Every
# rule added to a prompt is subtracted from the evidence the model gets to read.
# This session added grounding contracts, synthesis rules and shape rules; the
# task_request prompt is now ~1,559 tokens BEFORE any context. Without a guard
# the next well-meaning rule silently starves retrieval.

@pytest.mark.parametrize("intent", INTENT_TYPES)
def test_prompt_plus_answer_plus_context_fits_under_tpm(intent):
    import config
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    prompt_tokens = len(p) / config.CHARS_PER_TOKEN
    context_tokens = config.MAX_CONTEXT_CHARS / config.CHARS_PER_TOKEN
    total = prompt_tokens + context_tokens + prompts.max_tokens_for(intent)
    assert total <= config.LLM_TPM_LIMIT, (
        f"{intent}: {total:.0f} tokens exceeds the {config.LLM_TPM_LIMIT} TPM cap "
        f"(prompt {prompt_tokens:.0f} + context {context_tokens:.0f} + "
        f"answer {prompts.max_tokens_for(intent)}). Groq rejects this with HTTP 413."
    )


@pytest.mark.parametrize("intent", INTENT_TYPES)
def test_prompt_leaves_real_room_for_evidence(intent):
    """
    A prompt so large that little budget remains for context defeats the point:
    the model is told at length how to answer, using almost nothing to answer
    from. Require the evidence budget to beat the instruction budget.
    """
    import config
    p = prompts.answer_system_prompt(intent, TODAY, has_sources=True)
    prompt_tokens = len(p) / config.CHARS_PER_TOKEN
    context_tokens = config.MAX_CONTEXT_CHARS / config.CHARS_PER_TOKEN
    assert context_tokens > prompt_tokens, (
        f"{intent}: instructions ({prompt_tokens:.0f} tokens) now outweigh the "
        f"evidence budget ({context_tokens:.0f} tokens)."
    )


def test_unsourced_technical_advice_must_own_its_uncertainty():
    """
    Unsourced advice about a framework is the most dangerous kind: APIs
    deprecate and a confident wrong option costs an afternoon. Observed on a
    Next.js question answered from memory — it recommended the `domains` image
    list *instead of* `remotePatterns` (backwards), suggested HTTP/2 Server
    Push (removed from Chrome in 2022), and invented `compress: { brotli: true }`.
    """
    p = prompts.general_knowledge_prompt("how do I speed this up", TODAY, "advice_request")
    assert "verify against the current docs" in p
    assert "name the version" in p.lower()
    assert "invented" in p.lower()
