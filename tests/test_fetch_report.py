"""
The per-URL outcome report from fetch_pages_parallel.

This contract was silently broken once: `outcome` was initialised but never
populated or copied into `report`, so the caller received an empty dict and NO
domain reliability was recorded at all — while the stale stats already in the
cache made it look like the feature was working. These tests pin the contract
without touching the network.
"""
import ast
import logging

import pytest

logging.disable(logging.CRITICAL)


def _load():
    """Extract fetch_pages_parallel with its network tiers stubbed out."""
    tree = ast.parse(open("utils.py", encoding="utf-8").read())
    ns = {
        "logging": logging, "time": __import__("time"),
        "List": list, "Tuple": tuple, "Optional": __import__("typing").Optional,
        # Stubs, overridden per-test.
        "_run_async": lambda coro: coro,
        "_fetch_many_fast_async": lambda urls, timeout: [],
        "_fetch_many_scrapingbee": lambda urls, timeout: [],
        "_fetch_many_playwright_async": lambda urls, timeout: [],
        "looks_like_boilerplate": lambda t: not (t and t.strip()),
    }
    for node in tree.body:
        if getattr(node, "name", None) == "fetch_pages_parallel":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<utils>", "exec"), ns)
    return ns


NS = _load()


def run(urls, fast=None, sb=None, pw=None, min_pages=2):
    """Drive fetch_pages_parallel with scripted tier results."""
    fast, sb, pw = fast or {}, sb or {}, pw or {}
    NS["_fetch_many_fast_async"] = lambda u, timeout: [(x, fast.get(x, "")) for x in u]
    NS["_fetch_many_scrapingbee"] = lambda u, timeout: [(x, sb.get(x, "")) for x in u]
    NS["_fetch_many_playwright_async"] = lambda u, timeout: [(x, pw.get(x, "")) for x in u]
    report = {}
    pages = NS["fetch_pages_parallel"](urls, min_pages=min_pages, report=report)
    return pages, report


A, B, C = "https://a.com/1", "https://b.com/2", "https://c.com/3"
TEXT = "real content " * 20


def test_report_is_populated_at_all():
    """The exact regression: report came back empty, so nothing was learned."""
    _, report = run([A], fast={A: TEXT})
    assert report, "report must not be empty"


def test_successful_fetch_is_reported_ok():
    pages, report = run([A], fast={A: TEXT})
    assert report[A] == "ok"
    assert len(pages) == 1


def test_total_failure_is_reported_failed():
    pages, report = run([A], min_pages=1)
    assert report[A] == "failed"
    assert pages == []


def test_every_url_appears_in_the_report():
    _, report = run([A, B, C], fast={A: TEXT}, min_pages=1)
    assert set(report) == {A, B, C}


def test_url_rescued_by_a_later_tier_is_ok_not_failed():
    _, report = run([A], sb={A: TEXT}, min_pages=1)
    assert report[A] == "ok", "a page ScrapingBee rescued is a success"


def test_skipped_is_distinct_from_failed():
    """
    Regression: groww.in was recorded as a failure because the fetcher stopped
    escalating once it had enough pages — it was never actually retried.
    """
    _, report = run([A, B], fast={A: TEXT}, min_pages=1)
    assert report[A] == "ok"
    assert report[B] == "skipped", "not retried means not judged"


def test_failed_when_escalation_actually_ran():
    """With min_pages unmet, every tier runs, so a failure is a real failure."""
    _, report = run([A, B], fast={A: TEXT}, min_pages=2)
    assert report[B] == "failed"


def test_report_is_optional():
    pages, _ = run([A], fast={A: TEXT})
    assert NS["fetch_pages_parallel"]([A], min_pages=1) is not None


def test_empty_url_list():
    assert NS["fetch_pages_parallel"]([], report={}) == []
