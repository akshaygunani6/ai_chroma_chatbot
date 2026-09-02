"""
Tests for mmr_diverse — the TF-IDF diversity selector used on the web path.

Extracted by AST so these run without torch/chromadb.
"""
import ast
import logging

import numpy as np
import pytest

logging.disable(logging.CRITICAL)


class Doc:
    """Stand-in for langchain Document."""
    def __init__(self, text, source="s"):
        self.page_content = text
        self.metadata = {"source": source}


def _load():
    from sklearn.feature_extraction.text import TfidfVectorizer
    import typing as _t
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    ns = {"logging": logging, "np": np, "TfidfVectorizer": TfidfVectorizer,
          "Document": Doc, "List": _t.List}
    for node in tree.body:
        if getattr(node, "name", None) == "mmr_diverse":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["mmr_diverse"]


mmr_diverse = _load()


def texts_of(docs):
    return [d.page_content for d in docs]


# ---------------------------------------------------------------
# Guards
# ---------------------------------------------------------------
def test_empty_input():
    assert mmr_diverse([], k=5) == []


def test_fewer_docs_than_k_returns_all_unchanged():
    docs = [Doc("a"), Doc("b")]
    assert mmr_diverse(docs, k=5) is docs


def test_returns_exactly_k_when_there_are_more():
    docs = [Doc(f"topic {i} unique words here") for i in range(20)]
    assert len(mmr_diverse(docs, k=6)) == 6


def test_top_ranked_doc_is_always_kept():
    """The best-ranked chunk must never be dropped for diversity."""
    docs = [Doc("the single most relevant passage")] + \
           [Doc(f"other passage number {i}") for i in range(10)]
    assert mmr_diverse(docs, k=4)[0].page_content == "the single most relevant passage"


# ---------------------------------------------------------------
# The behaviour it exists for
# ---------------------------------------------------------------
def test_near_duplicates_are_skipped_in_favour_of_new_content():
    """
    Regression: relevance-only ranking filled the context with chunks about the
    same few foods and dropped the rest, so the answer lost most of its items.
    """
    docs = [
        Doc("chicken breast protein 26 grams per serving"),
        Doc("chicken breast protein 26 grams per serving lean"),   # near-duplicate
        Doc("chicken breast has 26 grams of protein, lean meat"),  # near-duplicate
        Doc("quinoa carbohydrate fiber magnesium phosphorus grain"),
        Doc("salmon omega three fatty acids fish oil"),
    ]
    picked = texts_of(mmr_diverse(docs, k=3, lambda_mult=0.5))
    assert any("quinoa" in t for t in picked), "a distinct topic should be selected"
    assert sum("chicken" in t for t in picked) < 3, "duplicates should not fill the slots"


def test_lambda_zero_is_pure_relevance_order():
    docs = [Doc(f"passage {i} about distinct subject {i}") for i in range(10)]
    picked = mmr_diverse(docs, k=4, lambda_mult=0.0)
    assert texts_of(picked) == texts_of(docs[:4])


def test_higher_lambda_changes_the_selection():
    docs = [
        Doc("alpha protein content grams serving"),
        Doc("alpha protein content grams serving again"),
        Doc("alpha protein grams per serving repeated"),
        Doc("beta something entirely different subject matter"),
    ]
    relevance_only = texts_of(mmr_diverse(docs, k=2, lambda_mult=0.0))
    diverse = texts_of(mmr_diverse(docs, k=2, lambda_mult=0.8))
    assert relevance_only != diverse


# ---------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------
def test_all_identical_documents_do_not_hang():
    docs = [Doc("exactly the same text") for _ in range(10)]
    assert len(mmr_diverse(docs, k=3)) == 3


def test_empty_strings_do_not_raise():
    docs = [Doc(""), Doc(""), Doc("real content here"), Doc("")]
    assert len(mmr_diverse(docs, k=2)) == 2


def test_stopword_only_documents_fall_back_to_rank_order():
    """TF-IDF raises on an all-stopword vocabulary; must degrade, not crash."""
    docs = [Doc("the and of"), Doc("a an the"), Doc("of the and"), Doc("an a the")]
    out = mmr_diverse(docs, k=2)
    assert len(out) == 2


def test_selection_is_deterministic():
    docs = [Doc(f"subject {i} with distinct terms {i*7}") for i in range(15)]
    assert texts_of(mmr_diverse(docs, k=5)) == texts_of(mmr_diverse(docs, k=5))
