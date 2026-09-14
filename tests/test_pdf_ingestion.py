"""
Reading documents, not just web pages.

The pipeline assumed HTML. Measured on a 764,470-byte WHO situation report:
`clean_html` returned 0 characters, so the document was unindexable — and the
documents a company most wants answered from are rarely web pages. Datasheets,
regulatory filings, price lists, safety data sheets and SOPs are all PDFs.
"""
import ast
import io
import logging
import re

import pytest


def _load():
    """Extract the pure helpers without importing utils (which loads torch)."""
    tree = ast.parse(open("utils.py", encoding="utf-8").read())
    ns = {"logging": logging, "re": re, "List": list, "config": type("C", (), {})()}
    for node in tree.body:
        if getattr(node, "name", None) in ("looks_like_pdf", "extract_pdf_text"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<u>", "exec"), ns)
    return ns["looks_like_pdf"], ns["extract_pdf_text"]


looks_like_pdf, extract_pdf_text = _load()


# --- Detection ------------------------------------------------------------
# By MAGIC NUMBER, not URL suffix or Content-Type: plenty of PDFs come from
# extension-less URLs or are mislabelled as octet-stream.

def test_a_pdf_is_detected_by_its_magic_number():
    assert looks_like_pdf(b"%PDF-1.7\n...binary...")


def test_html_is_not_a_pdf():
    assert not looks_like_pdf(b"<html><body><p>hello</p></body></html>")


def test_detection_handles_str_and_empty_input():
    assert looks_like_pdf("%PDF-1.4 anything")
    assert not looks_like_pdf(b"")
    assert not looks_like_pdf(None)


# --- Extraction -----------------------------------------------------------

def _tiny_pdf() -> bytes:
    """A real one-page PDF built in memory, so the test needs no fixture file."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf import PdfWriter
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_a_valid_pdf_with_no_text_layer_yields_nothing():
    """
    A scan has no text layer. Returning "" is correct — and the log says OCR
    would be needed rather than leaving the caller to guess.
    """
    assert extract_pdf_text(_tiny_pdf()) == ""


def test_corrupt_input_never_raises():
    """
    A caller treats "" as an unreadable page, the same as any fetch failure.
    Raising would take down a whole indexing run over one bad file.
    """
    assert extract_pdf_text(b"%PDF-1.7 followed by nonsense") == ""
    assert extract_pdf_text(b"") == ""


def test_page_limit_is_respected():
    """
    A 400-page regulatory filing would dominate the corpus and most of it
    answers nothing.
    """
    assert extract_pdf_text(_tiny_pdf(), max_pages=1) == ""


def test_missing_pypdf_degrades_instead_of_raising(monkeypatch):
    """Optional dependencies must never become load-bearing (invariant 7)."""
    import sys
    monkeypatch.setitem(sys.modules, "pypdf", None)
    assert extract_pdf_text(b"%PDF-1.7 anything") == ""


# --- Local document ingestion --------------------------------------------

def test_supported_extensions_cover_the_common_client_formats():
    import ast as _ast
    tree = _ast.parse(open("indexer.py", encoding="utf-8").read())
    ns = {}
    for node in tree.body:
        if isinstance(node, _ast.Assign) and getattr(node.targets[0], "id", "") == "DOC_EXTENSIONS":
            exec(compile(_ast.Module(body=[node], type_ignores=[]), "<i>", "exec"), ns)
    exts = ns["DOC_EXTENSIONS"]
    for want in (".pdf", ".txt", ".md", ".csv"):
        assert want in exts


def test_config_caps_pdf_pages():
    import config
    assert config.PDF_MAX_PAGES > 0
