"""
Hybrid retrieval: BM25, RRF fusion, contextual headers, follow-up resolution.

`retrieval.py` imports nothing from the project and nothing heavy, so these run
without loading BGE-large or a cross-encoder.
"""

import pytest

from retrieval import (
    BM25, tokenize, reciprocal_rank_fusion, lexical_query_terms,
    chunk_header, contextualize, strip_header, title_from_url,
    looks_like_followup, resolve_followup, recall_at_k, mean_reciprocal_rank,
    contains_term, casing_variants,
)


# --- Word-boundary matching ----------------------------------------------

def test_contains_term_requires_a_whole_word():
    """
    Chroma's `$contains` is a raw substring filter. Measured live: "nat"
    matched *natural*, "liver" matched *delivers*, "400" matched *1400*.
    """
    assert not contains_term("all natural ingredients", "nat")
    assert not contains_term("delivers results", "liver")
    assert not contains_term("about 1400 calories", "400")


def test_contains_term_matches_the_real_thing():
    assert contains_term("Nova C provides vitamin C", "nova")
    assert contains_term("supports liver health", "liver")
    assert contains_term("Zyntrix 400 tablets", "400")


def test_contains_term_is_case_insensitive():
    assert contains_term("[Zyntrix — vitalishealth.com]", "zyntrix")


def test_casing_variants_cover_a_capitalised_header():
    """
    The header reads "[Zyntrix — ...]" while the query token is "zyntrix". A
    case-sensitive `$contains` on the token alone found nothing at all.
    """
    variants = casing_variants("zyntrix")
    assert "zyntrix" in variants and "Zyntrix" in variants and "ZYNTRIX" in variants


def test_casing_variants_deduplicates():
    assert casing_variants("400") == ["400"]


def test_casing_variants_of_empty_is_empty():
    assert casing_variants("") == []


# --- Tokenization ---------------------------------------------------------

def test_tokenize_drops_stopwords_and_keeps_product_tokens():
    assert tokenize("What is the dosage of Zyntrix 400?") == ["dosage", "zyntrix", "400"]


def test_tokenize_keeps_digits_because_they_distinguish_products():
    """"400" is the entire difference between Zyntrix 400 and Zyntrix 200."""
    assert "400" in tokenize("Zyntrix 400")
    assert "200" in tokenize("Zyntrix 200")


# --- BM25 -----------------------------------------------------------------

def test_bm25_ranks_exact_term_match_first():
    docs = [
        "Hepalin Forte supports liver health with essential phospholipids.",
        "Zyntrix 400 is an ibuprofen analgesic for pain and fever.",
        "Nova C provides high strength vitamin C with bioflavonoids.",
    ]
    best = BM25(docs).top_n("Zyntrix 400 ibuprofen", 1)
    assert best == [1]


def test_bm25_idf_is_never_negative():
    """
    A term in more than half the pool must not score BELOW a document that
    lacks it. Unfloored Robertson IDF goes negative there and inverts the rank.
    """
    docs = ["vitamin c tablet"] * 8 + ["vitamin c tablet zyntrix"]
    bm = BM25(docs)
    assert all(v >= 0 for v in bm.idf.values())
    scores = bm.score("vitamin")
    assert min(scores) >= 0.0


def test_bm25_scores_zero_when_nothing_matches():
    assert BM25(["liver support capsule"]).score("aeroplane") == [0.0]


def test_bm25_handles_empty_corpus():
    assert BM25([]).score("anything") == []
    assert BM25([]).top_n("anything", 5) == []


def test_bm25_length_normalisation_prefers_the_focused_document():
    short = "Zyntrix 400 dosage: one tablet."
    padded = "Zyntrix 400 dosage: one tablet. " + ("unrelated filler text. " * 200)
    scores = BM25([short, padded]).score("Zyntrix 400 dosage")
    assert scores[0] > scores[1]


# --- Reciprocal Rank Fusion ----------------------------------------------

def test_rrf_rewards_agreement_between_channels():
    """
    A document both channels rank well must beat one that a single channel
    ranks first. That discrimination is the entire point of fusing.
    """
    dense = ["a", "b", "c"]
    lexical = ["c", "b", "z"]
    fused = [k for k, _ in reciprocal_rank_fusion([dense, lexical])]
    assert fused[0] == "b" or fused[0] == "c"
    assert fused.index("b") < fused.index("z")


def test_rrf_needs_no_shared_score_scale():
    """Only rank positions are read, so BM25's unbounded scores never leak in."""
    fused = dict(reciprocal_rank_fusion([["x"], ["x"]]))
    assert fused["x"] == pytest.approx(2 / 61)


def test_rrf_weights_shift_the_balance():
    dense_only = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 0.1])
    assert dense_only[0][0] == "a"
    lexical_only = reciprocal_rank_fusion([["a"], ["b"]], weights=[0.1, 1.0])
    assert lexical_only[0][0] == "b"


def test_rrf_is_deterministic_on_ties():
    a = reciprocal_rank_fusion([["p", "q"], ["p", "q"]])
    b = reciprocal_rank_fusion([["p", "q"], ["p", "q"]])
    assert a == b


def test_rrf_handles_empty_input():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


# --- Lexical query terms --------------------------------------------------

def test_lexical_terms_prefer_the_entity():
    terms = lexical_query_terms("plan a campaign for Zyntrix 400", entity="Zyntrix 400")
    assert terms == ["zyntrix", "400"]


def test_lexical_terms_keep_the_name_even_when_it_arrives_last():
    """
    The subject often comes at the END of a question. Taking the first `limit`
    tokens in query order would keep the framing and discard the subject.
    """
    terms = lexical_query_terms("best health supplement tablet for Hepalin", limit=3)
    assert "hepalin" in terms


def test_lexical_terms_prefer_capitalised_and_numeric_tokens():
    """
    Both signals are language-general: a capital mid-sentence means the user
    typed a proper noun, and a digit almost always marks a model or dosage.
    """
    terms = lexical_query_terms("what is the recommended amount for Zyntrix 500", limit=2)
    assert set(terms) == {"zyntrix", "500"}


def test_lexical_terms_drop_navigational_filler_only():
    """
    The pre-filter is domain-NEUTRAL. Words like "supplement" or "tablet" are
    filler in one corpus and keys in another, so that judgement belongs to the
    corpus (LEXICAL_MAX_DF), not to a word list here.
    """
    terms = lexical_query_terms("click here for more info about Zyntrix")
    assert "zyntrix" in terms
    for nav in ("click", "here", "more", "info"):
        assert nav not in terms


def test_lexical_terms_are_capped():
    long_query = "alpha bravo charlie delta echo foxtrot golf hotel"
    assert len(lexical_query_terms(long_query, limit=3)) == 3


def test_lexical_terms_extra_weak_is_an_escape_hatch():
    assert "zyntrix" not in lexical_query_terms("about Zyntrix", extra_weak=["zyntrix"])


# --- Contextual chunk headers --------------------------------------------

def test_title_from_url_reads_the_product_slug():
    url = "https://www.vitalishealth.com/products/general-wellbeing/nova-c"
    assert title_from_url(url) == "Nova C"


def test_title_from_url_drops_a_file_extension():
    assert title_from_url("https://x.com/a/hepalin-forte.html") == "Hepalin Forte"


def test_title_from_url_lowercases_particles():
    """Observed on the live store: "Board OF Executives"."""
    assert title_from_url("https://x.com/board-of-executives") == "Board of Executives"


def test_title_from_url_keeps_a_single_letter_designation_uppercase():
    """The "C" in nova-c is a product designation, not a word."""
    assert title_from_url("https://x.com/nova-c") == "Nova C"


def test_chunk_header_names_the_product_and_the_domain():
    header = chunk_header(url="https://www.vitalishealth.com/products/x/zyntrix-400")
    assert "Zyntrix 400" in header
    assert "vitalishealth.com" in header
    assert "www." not in header


def test_chunk_header_does_not_repeat_the_title_as_topic():
    header = chunk_header(url="https://a.com/nova-c", title="Nova C", topic="nova c")
    assert header.count("Nova C") == 1


def test_chunk_header_is_empty_when_there_is_nothing_to_say():
    assert chunk_header() == ""


def test_contextualize_distinguishes_sibling_products():
    """
    The failure this exists to prevent: an orphan sentence that matches every
    product page in the catalogue equally well.
    """
    orphan = "Take one capsule three times daily with meals."
    a = contextualize(orphan, url="https://www.vitalishealth.com/products/x/nova-c")
    b = contextualize(orphan, url="https://www.vitalishealth.com/products/x/nova-c-ester")
    assert a != b
    assert "Nova C" in a and "Nova C Ester" in b


def test_contextualize_is_idempotent():
    """Re-indexing a page must not stack headers."""
    once = contextualize("body text", url="https://a.com/nova-c")
    assert contextualize(once, url="https://a.com/nova-c") == once


def test_contextualize_returns_chunk_unchanged_with_no_identity():
    assert contextualize("body text") == "body text"


def test_strip_header_is_the_inverse():
    chunk = "Take one capsule three times daily."
    assert strip_header(contextualize(chunk, url="https://a.com/nova-c")) == chunk


def test_strip_header_leaves_an_unheadered_chunk_alone():
    assert strip_header("plain text") == "plain text"


def test_strip_header_does_not_eat_a_markdown_link_line():
    text = "[Nova C](https://a.com)\nmore"
    assert strip_header(text) == text


# --- Follow-up resolution -------------------------------------------------

def test_pronoun_followup_is_detected():
    assert looks_like_followup("what about its dosage?")
    assert looks_like_followup("and its side effects")


def test_bare_fragment_is_detected():
    assert looks_like_followup("side effects?")


def test_self_contained_question_is_not_a_followup():
    """
    The dangerous false positive: pasting a stale entity onto a question that
    already has one silently answers a different question.
    """
    assert not looks_like_followup("What is the dosage of Zyntrix 400?")
    assert not looks_like_followup("Which mutual fund is best for SIP in India")


def test_resolve_followup_pulls_the_subject_from_history():
    out = resolve_followup("what about its dosage?",
                           history=["User: tell me about Zyntrix 400",
                                    "Assistant: Zyntrix 400 is an analgesic."])
    assert "Zyntrix 400" in out
    assert "dosage" in out


def test_resolve_followup_prefers_an_explicit_entity():
    out = resolve_followup("and the price?", history=["something else"],
                           last_entity="Hepalin Forte")
    assert "Hepalin Forte" in out


def test_resolve_followup_leaves_a_standalone_question_alone():
    q = "What is the dosage of Zyntrix 400?"
    assert resolve_followup(q, history=["User: tell me about Nova C"]) == q


def test_resolve_followup_without_history_is_a_no_op():
    assert resolve_followup("what about its dosage?") == "what about its dosage?"


def test_resolve_followup_does_not_duplicate_a_subject_already_present():
    out = resolve_followup("its dosage Zyntrix 400", last_entity="Zyntrix 400")
    assert out.count("Zyntrix 400") == 1


def test_resolve_followup_ignores_sentence_initial_capitals():
    """"Some" opening a sentence is not a proper noun to carry forward."""
    out = resolve_followup("what about its dosage?",
                           history=["Some people ask about this."])
    assert out == "what about its dosage?"


# --- Retrieval metrics ----------------------------------------------------

def test_recall_at_k_counts_only_the_top_k():
    retrieved = ["a.com/1", "b.com/2", "c.com/3"]
    assert recall_at_k(retrieved, ["c.com/3"], k=3) == 1.0
    assert recall_at_k(retrieved, ["c.com/3"], k=2) == 0.0


def test_recall_at_k_normalises_urls():
    assert recall_at_k(["https://www.a.com/x/"], ["http://a.com/x?utm=1"], k=1) == 1.0


def test_recall_at_k_with_no_known_relevant_is_vacuously_one():
    assert recall_at_k(["a"], [], k=5) == 1.0


def test_mrr_rewards_ranking_the_evidence_first():
    """
    Only ~8 chunks fit under the TPM cap, so rank 1 and rank 20 are the
    difference between an answer and a shrug.
    """
    assert mean_reciprocal_rank(["hit", "b", "c"], ["hit"]) == 1.0
    assert mean_reciprocal_rank(["a", "b", "hit"], ["hit"]) == pytest.approx(1 / 3)
    assert mean_reciprocal_rank(["a", "b"], ["hit"]) == 0.0


# --- Subject identity (cache / curated-answer safety) --------------------
# A curated answer is served BEFORE retrieval or any API call, so a wrong match
# cannot be caught downstream. Two questions differing only in the product they
# name are the same sentence but for one word and embed almost identically.

from retrieval import name_tokens, same_subject  # noqa: E402


def test_name_tokens_finds_proper_nouns_and_model_numbers():
    assert name_tokens("plan a campaign for Zyntrix 400") == {"zyntrix", "400"}


def test_name_tokens_ignores_a_sentence_initial_capital():
    """"Plan" opening a sentence is not the name of anything."""
    assert name_tokens("Plan a campaign for products") == set()


def test_name_tokens_reads_the_host_of_a_url():
    assert "example" in name_tokens("summarise https://www.example.com/products")


def test_name_tokens_does_not_read_url_path_segments_as_prose():
    assert "products" not in name_tokens("read https://example.com/Products/Detail")


def test_same_subject_accepts_a_rephrasing():
    assert same_subject("plan a digital campaign for Zyntrix 400",
                        "help me plan an online campaign for Zyntrix 400")


def test_same_subject_rejects_a_different_product():
    assert not same_subject("plan a campaign for Zyntrix 400",
                            "plan a campaign for Hepalin Forte")


def test_same_subject_rejects_a_sibling_variant():
    assert not same_subject("plan a campaign for Nova C Ester",
                            "plan a campaign for Nova C Chewable")


def test_same_subject_rejects_a_missing_model_number():
    """"X" and "X 400" are different products, not the same one."""
    assert not same_subject("dosage of Zyntrix", "dosage of Zyntrix 400")


def test_same_subject_rejects_a_different_site():
    assert not same_subject("summarise https://example.com",
                            "summarise https://northwind.example.org")


def test_same_subject_rejects_a_name_on_only_one_side():
    assert not same_subject("how do I stay healthy", "is Zyntrix 400 healthy")
    assert not same_subject("is Zyntrix 400 healthy", "how do I stay healthy")


def test_same_subject_falls_back_to_overlap_when_nothing_is_named():
    """
    An all-lowercase question names nothing detectable, so there is no name to
    get wrong and term overlap is a proportionate guard.
    """
    assert same_subject("how do i stay healthy", "how can i stay healthy")
    assert not same_subject("plan a campaign for zyntrix",
                            "plan a campaign for hepalin")


# --- Substance: concrete vs. on-topic-but-empty ---------------------------
# A cross-encoder rates "Freelancing can be a great way to earn money while you
# travel" as highly relevant to a question about earning money while
# travelling, and it says nothing. Eight chunks like that produce a listicle,
# because a listicle is all the evidence supports.

from retrieval import substance_score  # noqa: E402

FILLER = ("Freelancing can be a great way to earn money while you travel. "
          "There are many options available and much more to explore.")
CONCRETE = ("Teach English online via Cambly or italki; rates run $10-22/hour "
            "and most require a TEFL certificate, which takes about 120 hours.")


def test_concrete_passages_outscore_filler():
    assert substance_score(CONCRETE) > substance_score(FILLER)


def test_pure_filler_scores_zero():
    assert substance_score(FILLER) == 0.0
    assert substance_score("One of the best ways is to be creative. "
                           "The possibilities are endless!") == 0.0


def test_figures_drive_the_score():
    assert substance_score("Seasonal fruit picking pays AUD 25/hour and runs "
                           "for 3 months across the harvest season.") > 0.3


def test_seo_filler_is_penalised_even_with_a_figure():
    """Content farms open with 'there are many ways to' and follow with nothing."""
    padded = ("There are many ways to earn money abroad. In this article we will "
              "explore 10 options. Read on to find out more about each one.")
    assert substance_score(padded) < 0.2


def test_short_or_empty_text_is_safe():
    assert substance_score("") == 0.0
    assert substance_score("Yes.") == 0.0
    assert substance_score(None) == 0.0


def test_score_stays_in_range():
    stuffed = "$10 20% 30kg 40km 50 hours " * 40
    assert 0.0 <= substance_score(stuffed) <= 1.0
