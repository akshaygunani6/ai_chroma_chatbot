"""
Telling sibling products apart.

Vitalis Health sells NOVA C, NOVA-C Ester, NOVA C 1000 and NOVA C Yummy Gummyz. Every
one of those names CONTAINS "Nova C", so lexical, embedding and entity scoring
all rate them equally and Google's own order decides. It put the Ester page
first, and a campaign was planned for the wrong product — a failure the reader
cannot see, because the answer looks perfectly coherent.
"""
import pytest

from scoring import name_specificity, variant_names, looks_like_product_family

NOVA_C_RESULTS = [
    ("https://www.vitalishealth.com/products/general-wellbeing/nova-c",
     "NOVA C: High Strength Vitamin C Formula by Vitalis Health"),
    ("https://www.vitalishealth.com/products/general-wellbeing/nova-c-ester",
     "NOVA-C Ester: High-Strength Vitamin C Drink"),
    ("https://biolife.vitalishealth.com/product/nova-c-1000/",
     "Nova C 1000 for Strong Immunity"),
    ("https://www.vitalishealth.com/products/kiddz-care/nova-c-chewable",
     "Nova C Chewable: Kids' Orange Vitamin C Gummies"),
]


# ---------------------------------------------------------------
# Exact name beats sibling
# ---------------------------------------------------------------
def test_exact_product_outranks_every_variant():
    """The regression: the Ester page was chosen for a question about Nova C."""
    scores = {url: name_specificity("Nova C", url, title) for url, title in NOVA_C_RESULTS}
    exact = scores["https://www.vitalishealth.com/products/general-wellbeing/nova-c"]
    for url, score in scores.items():
        if url.endswith("/nova-c"):
            continue
        assert exact > score, f"{url} scored {score} against exact {exact}"


def test_exact_match_scores_one():
    assert name_specificity("Nova C", ".../nova-c", "NOVA C") == pytest.approx(1.0)


def test_more_qualifiers_means_lower_score():
    """One extra word is a closer sibling than two."""
    one = name_specificity("Nova C", ".../nova-c-ester", "NOVA-C Ester")
    two = name_specificity("Nova C", ".../nova-c-chewable-orange", "Nova C Chewable Orange")
    assert one > two


def test_unrelated_product_scores_zero():
    assert name_specificity("Nova C", ".../zyntrix-400", "Zyntrix 400") == 0.0


def test_category_words_in_the_path_are_ignored():
    """'products', 'general-wellbeing' etc. appear in every URL."""
    a = name_specificity("Nova C", "https://x.com/products/general-wellbeing/nova-c", "NOVA C")
    assert a == pytest.approx(1.0)


def test_entity_with_a_number_still_matches_its_page():
    """'Zyntrix 400' vs a slug of just 'zyntrix' must still count as a match."""
    assert name_specificity("Zyntrix 400", ".../zyntrix", "ZYNTRIX 400 fast pain relief") > 0


@pytest.mark.parametrize("bad", ["", None])
def test_degenerate_entity(bad):
    assert name_specificity(bad, ".../nova-c", "NOVA C") == 0.0


# ---------------------------------------------------------------
# Disclosing the alternatives
# ---------------------------------------------------------------
def test_variants_are_listed():
    names = " | ".join(variant_names("Nova C", NOVA_C_RESULTS)).lower()
    assert "ester" in names
    assert "1000" in names
    assert "chewable" in names


def test_the_exact_product_is_not_listed_as_its_own_variant():
    for v in variant_names("Nova C", NOVA_C_RESULTS):
        assert v != "NOVA C: High Strength Vitamin C Formula by Vitalis Health"


def test_no_variants_when_only_the_exact_product_matches():
    only = [("https://x.com/products/nova-c", "NOVA C")]
    assert variant_names("Nova C", only) == []


def test_duplicate_variants_are_collapsed():
    dupes = NOVA_C_RESULTS + [
        ("https://ng.vitalishealth.com/vitamins/nova-c-ester/", "NOVA-C ESTER"),
    ]
    names = variant_names("Nova C", dupes)
    assert sum("ester" in n.lower() for n in names) == 1


@pytest.mark.parametrize("bad", ["", None])
def test_degenerate_variant_input(bad):
    assert variant_names(bad, NOVA_C_RESULTS) == []


# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
def test_name_boost_can_lift_an_exact_match_over_googles_order():
    """
    Google put the Ester page first. The boost must be able to overcome that
    rank prior, without being so large it beats genuine relevance.
    """
    import config
    assert 0.15 <= config.NAME_EXACT_BOOST <= 0.5


# ---------------------------------------------------------------
# Readable labels
# ---------------------------------------------------------------
def test_slug_only_variants_render_readably():
    """
    "nova-c-chewable-orange" is a URL fragment, not a product name. Chunks
    carry no title metadata, so this is the common case in practice.
    """
    rows = [("https://ng.vitalishealth.com/kidz-care/nova-c-chewable-orange/", "")]
    labels = variant_names("Nova C", rows)
    assert labels == ["Nova C Chewable Orange"]


def test_marketing_clause_is_trimmed_from_titles():
    rows = [("https://x.com/products/nova-c-ester",
             "NOVA-C Ester: High-Strength Vitamin C Drink by Vitalis Health")]
    assert variant_names("Nova C", rows) == ["NOVA-C Ester"]


def test_short_tokens_stay_uppercase():
    rows = [("https://x.com/products/nova-c-1000", "")]
    assert variant_names("Nova C", rows) == ["Nova C 1000"]


# ---------------------------------------------------------------
# A coincidental token match is not a product family
# ---------------------------------------------------------------
# Live failure: asked "UI design principles in 2026", the entity came back as
# "UI", every article slug containing "ui" was reported as a sibling product,
# and the answer opened by telling the reader that this brand also sells
# "UI UX Design Principles Powered BY AI IN 2026". No brand, no products.

GENERIC_ARTICLE_RESULTS = [
    ("https://axcelworld.com/ui-ux-design-principles-powered-by-ai-in-2026/", ""),
    ("https://www.tridium.com/us/en/events/2026/05/2026-05-28-ui-ux-principles", ""),
    ("https://www.smashingmagazine.com/2026/04/practical-guide-design-principles/", ""),
]


def test_a_generic_two_letter_entity_has_no_variants():
    assert variant_names("UI", GENERIC_ARTICLE_RESULTS) == []


def test_a_single_common_word_entity_has_no_variants():
    assert variant_names("design", GENERIC_ARTICLE_RESULTS) == []


def test_a_candidate_adding_many_qualifiers_is_not_a_sibling():
    """
    A sibling adds "Ester" or "1000". A slug adding eight words merely happens
    to contain the token.
    """
    assert variant_names("Nova C", [
        ("https://x.com/nova-c-ultimate-guide-to-buying-vitamins-online-2026", ""),
    ]) == []


def test_real_siblings_still_reported():
    """The guards must not disarm the check they protect."""
    names = variant_names("Nova C", [
        ("https://x.com/products/nova-c-ester", "NOVA-C Ester"),
        ("https://x.com/products/nova-c-1000", "Nova C 1000"),
    ])
    assert len(names) == 2


def test_a_product_with_a_digit_counts_as_a_family_name():
    assert looks_like_product_family("Zyntrix 400")
    assert looks_like_product_family("Nova C")


def test_a_generic_term_is_not_a_family_name():
    assert not looks_like_product_family("UI")
    assert not looks_like_product_family("design")
    assert not looks_like_product_family("")
