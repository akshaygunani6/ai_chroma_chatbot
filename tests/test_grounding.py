"""
Post-generation groundedness check.

Every other safeguard in this project runs BEFORE the answer exists. This one
inspects what was actually written, which is how these got through:

    "silymarin, vitamin E, and B-complex"  - Hepalin Forte contains none of it
    "United States, United Kingdom"        - markets the company does not sell in
    "300 million people"                   - a statistic from nowhere

It is advisory by design: it reports what could not be verified rather than
deleting text, because removing a correct sentence is worse than flagging one.
"""
import pytest

from grounding import extract_claims, check_grounding, grounding_note

CONTEXT = """
[Source: https://ph.vitalishealth.com/products/gastro-care/hepalin-forte]
HEPALIN FORTE contains essential phospholipids, B-vitamins and Vitamin E which
support liver cell-membrane repair. Dosage: 1 capsule 3 times daily with meals.
Price KES 450.00.
"""


# ---------------------------------------------------------------
# The regressions this exists for
# ---------------------------------------------------------------
def test_invented_ingredient_is_flagged():
    """
    The single most damaging fabrication. It is lowercase, so a
    capitalised-words-only rule missed it entirely.
    """
    answer = "Clinically formulated with silymarin to aid liver detox."
    report = check_grounding(answer, CONTEXT)
    assert "silymarin" in [u.lower() for u in report["unsupported"]]


def test_invented_markets_are_flagged():
    answer = "Targeting adults in the United States, Canada and Australia."
    unsupported = " ".join(check_grounding(answer, CONTEXT)["unsupported"]).lower()
    assert "canada" in unsupported
    assert "australia" in unsupported


def test_invented_statistic_is_flagged():
    answer = "Did you know 300 million people live with chronic hepatitis?"
    assert any("300 million" in u for u in check_grounding(answer, CONTEXT)["unsupported"])


def test_real_composition_is_supported():
    answer = ("HEPALIN FORTE supplies essential phospholipids, B-vitamins and "
              "Vitamin E. Take 1 capsule 3 times daily.")
    report = check_grounding(answer, CONTEXT)
    supported = " ".join(report["supported"]).lower()
    assert "phospholipids" in supported
    assert report["ratio"] >= 0.75


def test_fabricated_scores_far_below_grounded():
    """The ratio must actually separate the two, not just differ slightly."""
    fabricated = ("Formulated with silymarin and milk thistle for customers in "
                  "Canada and Australia; 300 million people affected.")
    grounded = ("HEPALIN FORTE contains essential phospholipids and Vitamin E; "
                "dosage 1 capsule 3 times daily.")
    assert (check_grounding(grounded, CONTEXT)["ratio"]
            - check_grounding(fabricated, CONTEXT)["ratio"]) > 0.4


# ---------------------------------------------------------------
# Must not cry wolf
# ---------------------------------------------------------------
def test_proposed_budgets_are_not_flagged():
    """
    A budget is the model's own suggestion and is SUPPOSED to be absent from the
    sources. Flagging it would drown the real signal.
    """
    answer = "Budget (assumption): total $12,000 split 40% Instagram, 30% Facebook."
    assert check_grounding(answer, CONTEXT)["unsupported"] == []


@pytest.mark.parametrize("line", [
    "**Target Audience**",
    "## Campaign Channels",
    "Objective:",
])
def test_headings_are_not_claims(line):
    assert extract_claims(line) == []


def test_generic_marketing_words_are_ignored():
    answer = "The campaign strategy will improve engagement across channels."
    assert check_grounding(answer, CONTEXT)["unsupported"] == []


def test_units_match_across_spellings():
    """Sources write '26.7 g', '26.7g' and '26.7 grams' interchangeably."""
    ctx = "Chicken breast provides 26.7 grams of protein per serving."
    assert check_grounding("It has **26.7 g** of protein.", ctx)["unsupported"] == []


def test_thousands_separators_do_not_break_matching():
    ctx = "The fund manages 1,570.4 Cr in assets."
    assert check_grounding("AUM is 1570.4 Cr.", ctx)["unsupported"] == []


# ---------------------------------------------------------------
# Guards
# ---------------------------------------------------------------
@pytest.mark.parametrize("bad", ["", None])
def test_empty_answer_scores_as_grounded(bad):
    """No claims means nothing to doubt, not a failure."""
    r = check_grounding(bad, CONTEXT)
    assert r["ratio"] == 1.0 and r["total"] == 0


def test_empty_context_flags_everything():
    r = check_grounding("Contains silymarin and milk thistle.", "")
    assert r["ratio"] < 0.5


def test_sources_block_is_not_scanned():
    """URLs in the trailing source list are not claims about the subject."""
    answer = "It contains phospholipids.\n\n**Sources:**\n- https://weirdo-domain.example/x"
    assert not any("weirdo" in u.lower() for u in check_grounding(answer, CONTEXT)["unsupported"])


def test_note_is_empty_when_everything_checks_out():
    assert grounding_note({"total": 3, "supported": ["a"], "unsupported": [], "ratio": 1.0}) == ""


def test_note_names_the_specific_items():
    """A vague warning is noise; naming the items lets the reader verify them."""
    note = grounding_note({"total": 2, "supported": [], "ratio": 0.0,
                           "unsupported": ["silymarin", "Canada"]})
    assert "silymarin" in note and "Canada" in note
    assert "may be correct" in note


def test_note_truncates_a_long_list():
    note = grounding_note({"total": 20, "supported": [], "ratio": 0.0,
                           "unsupported": [f"item{i}" for i in range(20)]}, limit=3)
    assert "and 17 more" in note


# ---------------------------------------------------------------
# The check must not flag an answer for talking about its sources
# ---------------------------------------------------------------
# Live failure: an answer that correctly said the sources contained no
# principles was flagged for "provided, reference, article, discuss,
# detailing" — the very words used to describe the sources. A check that
# contradicts an answer for being careful teaches the reader to ignore it.

META_ANSWER = (
    "No specific UI design principles are listed in the provided sources; they "
    "only reference that Apple's Human Interface Guidelines and a Smashing "
    "Magazine article discuss design principles for 2026 without detailing them."
)


def test_a_statement_about_the_sources_raises_no_flags():
    report = check_grounding(META_ANSWER, "Some unrelated retrieved text.")
    assert report["unsupported"] == []
    assert grounding_note(report) == ""


def test_words_for_talking_about_documents_are_not_claims():
    report = check_grounding(
        "The article provides details and references several guidelines.",
        "Unrelated context.")
    for filler in ("provided", "reference", "article", "discuss", "detailing",
                   "guidelines", "specific"):
        assert filler not in [u.lower() for u in report["unsupported"]]


def test_a_real_fabrication_is_still_caught():
    """The guards must not blunt the check itself."""
    report = check_grounding(
        "It contains silymarin and is sold in Canada at 500 mg per capsule.",
        "The product contains essential phospholipids and B-vitamins.")
    flagged = " ".join(report["unsupported"]).lower()
    assert "silymarin" in flagged
    assert "canada" in flagged
    assert "500 mg" in flagged


# ---------------------------------------------------------------
# Advisory answers: new words are the answer, not a fabrication
# ---------------------------------------------------------------
# Live: a genuinely good "what should we add to this page" answer scored 33%
# and flagged `dosage`, `instructions`, `interactive`. A badge that punishes an
# answer for doing exactly what was asked is worse than no badge.

ADVICE = (
    "**Add a Personalized Liver Health Quiz** - place a short 4-question quiz "
    "above the fold, gated by an email address, turning visitor profiles into leads.\n"
    "**Add a Dosage Reminder opt-in** - a checkbox near the dosage instruction "
    "capturing phone number and consent."
)
PAGE = "LIVOLIN FORTE. Take 1 capsule 3 times daily with meals. Essential phospholipids."


def test_advisory_mode_does_not_flag_recommendation_vocabulary():
    report = check_grounding(ADVICE, PAGE, advisory=True)
    flagged = [u.lower() for u in report["unsupported"]]
    for word in ("quiz", "reminder", "checkbox", "interactive", "instruction"):
        assert word not in flagged


def test_advisory_mode_still_catches_an_invented_figure():
    """
    A fabricated clinical number attached to a real product is a regulatory
    problem regardless of what the question was.
    """
    answer = ADVICE + "\nThe page can cite the proven 47% reduction in liver enzymes."
    report = check_grounding(answer, PAGE, advisory=True)
    assert any("47" in u for u in report["unsupported"])


def test_advisory_mode_accepts_a_figure_taken_from_the_page():
    report = check_grounding(
        "Reference the existing 1 capsule 3 times daily instruction.", PAGE,
        advisory=True)
    assert report["unsupported"] == []


def test_strict_mode_is_unchanged_by_the_advisory_flag():
    """Lookup answers keep the full term check."""
    report = check_grounding("It contains silymarin.", PAGE, advisory=False)
    assert any("silymarin" in u.lower() for u in report["unsupported"])


def test_percentages_are_detected_as_figures():
    """
    A pre-existing hole: the whole unit list sat inside one `(?:...)\b` group,
    and `%` is a non-word character, so `%` followed by a space had no word
    boundary and NO PERCENTAGE WAS EVER CHECKED. A fabricated "clinically
    proven 40% improvement" is the most damaging claim this module exists to
    catch, and it passed silently.
    """
    from grounding import _NUMERIC_CLAIM_RE
    assert _NUMERIC_CLAIM_RE.findall("a 47% drop") == ["47%"]
    assert _NUMERIC_CLAIM_RE.findall("proven 40 % improvement") == ["40 %"]


def test_alphabetic_units_still_require_a_word_boundary():
    from grounding import _NUMERIC_CLAIM_RE
    assert _NUMERIC_CLAIM_RE.findall("300 mg daily") == ["300 mg"]
    assert _NUMERIC_CLAIM_RE.findall("300 mgx") == []


def test_a_fabricated_percentage_is_caught():
    report = check_grounding("Clinically proven 40% improvement in liver function.",
                             "Supports liver health with essential phospholipids.")
    assert any("40%" in u for u in report["unsupported"])


# ---------------------------------------------------------------
# Term-checking needs a named subject to be worth anything
# ---------------------------------------------------------------
# Live: "how to make money while travelling" scored 52% and flagged
# `marketable`, `freelance`, `graphic`, `design`, `secure`, `project` — ordinary
# English, none of it a fabrication. There was no product to misrepresent, so
# the term check was measuring vocabulary, not honesty.

def test_a_general_answer_is_checked_on_figures_only():
    answer = ("Build a marketable freelance skill in graphic design and secure "
              "remote project work paying $10-20 per hour.")
    report = check_grounding(answer, "Freelancers earn $10-20 per hour online.",
                             advisory=True)
    assert report["unsupported"] == []


def test_a_fabricated_rate_is_caught_even_on_a_general_answer():
    report = check_grounding("Street performing reliably pays $900 per hour.",
                             "Busking earnings are modest.", advisory=True)
    assert any("900" in u for u in report["unsupported"])


def test_a_named_subject_keeps_the_full_term_check():
    """Where a real product is named, an invented ingredient still matters."""
    report = check_grounding("Hepalin Forte contains silymarin.",
                             "Hepalin Forte contains essential phospholipids.",
                             advisory=False)
    assert any("silymarin" in u.lower() for u in report["unsupported"])
