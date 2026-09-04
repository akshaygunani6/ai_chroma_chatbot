"""
Typographic normalization of streamed answers.

Models emit characters that look identical to ordinary ones but are not:
U+202F narrow no-break space, U+00A0 no-break space, U+2011 non-breaking hyphen.
Observed live as "Vivek\u202fDhawan" and "3\u2011ounce". They break substring
matching, copy-paste and site search, and render inconsistently — for no benefit.
"""
import ast
import logging
import re

import pytest

logging.disable(logging.CRITICAL)


def _load():
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    ns = {"re": re, "logging": logging}
    wanted = {"normalize_text", "_UNICODE_FIXES", "_UNICODE_RE"}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["normalize_text"]


normalize_text = _load()


@pytest.mark.parametrize("raw,expected", [
    ("Vivek\u202fDhawan", "Vivek Dhawan"),       # narrow no-break space
    ("Vivek\u00a0Dhawan", "Vivek Dhawan"),       # no-break space
    ("3\u2011ounce", "3-ounce"),                 # non-breaking hyphen
    ("5\u2009years", "5 years"),                 # thin space
    ("10\u2007kg", "10 kg"),                     # figure space
    ("zero\u200bwidth", "zerowidth"),            # zero-width space
    ("\ufeffbom", "bom"),                        # BOM
])
def test_lookalike_characters_are_normalized(raw, expected):
    assert normalize_text(raw) == expected


def test_regression_ceo_name_becomes_searchable():
    """
    The eval harness failed a CORRECT answer because of an invisible U+202F
    between the two words.
    """
    out = normalize_text("The CEO of Vitalis Health is Vivek\u202fDhawan.")
    assert "vivek dhawan" in out.lower()


def test_ordinary_text_is_untouched():
    text = "The CEO is Vivek Dhawan. 26.7 g per 3-ounce serving — see below."
    assert normalize_text(text) == text


def test_em_and_en_dashes_are_preserved():
    """These are legitimate punctuation, not look-alikes."""
    text = "2020–2024 — a range"
    assert normalize_text(text) == text


@pytest.mark.parametrize("empty", ["", None])
def test_empty_input(empty):
    assert normalize_text(empty) == empty


def test_markdown_and_urls_survive():
    text = "See ([groww.in](https://groww.in/x)) for **18 g** of protein"
    assert normalize_text(text) == text
