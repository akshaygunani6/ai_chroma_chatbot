#!/usr/bin/env python
# eval/run_eval.py
"""
Run the golden question set through the real pipeline and score the answers.

Why this exists
---------------
Every quality fix in this project so far was found by running one query by hand
and reading the output. That does not scale, and it is actively misleading: two
thresholds (MMR diversity, and the cross-encoder relevance gate) were set wrong
on the first attempt because a single example looked fine. Measurement caught
both.

This harness makes answer quality a number you can watch. It checks only things
that are objectively verifiable without a human judge:

  * routing and intent classification
  * required / forbidden strings in the answer
  * citation integrity — every cited URL must be one that was retrieved
  * ranked lists actually descend
  * unsourced answers cite nothing
  * latency budget

It does NOT try to score writing quality. That needs a human, or a judge model,
and either would make the result unstable.

Usage
-----
    python eval/run_eval.py                    # all cases
    python eval/run_eval.py --only momos       # substring match on case id
    python eval/run_eval.py --no-cache         # bypass the answer cache
    python eval/run_eval.py --json report.json # machine-readable output

Exit code is non-zero when any case fails, so this can gate a deploy.

COST: one query per case — Google CSE + Groq tokens. On the free Groq tier
(8000 TPM) a full run takes several minutes because of rate-limit backoff;
--only is there for iterating on one case.
"""
import os
import re
import sys
import json
import time
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

# `retrieval` is stdlib+numpy with no project imports, so this costs nothing —
# no model stack is loaded by importing it.
from retrieval import recall_at_k, mean_reciprocal_rank  # noqa: E402

# The golden set is DEPLOYMENT data, not product code: the questions that matter
# are whatever your users actually ask. `cases.yaml` is the shipped example set —
# keep your own alongside it and point at it, so a product upgrade never
# overwrites your cases and your client's questions never ship in the product.
#
#   python eval/run_eval.py --cases eval/cases.acme.yaml
#   EVAL_CASES=eval/cases.acme.yaml python eval/run_eval.py
CASES_FILE = Path(os.getenv("EVAL_CASES") or (Path(__file__).parent / "cases.yaml"))

# Placeholder citations that must never reach a user.
_PLACEHOLDER_RE = re.compile(r"\[(?:source|citation(?:\s+needed)?|link|ref|\d{1,2})\]"
                             r"|【[^】]*】", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s\]\)>,]+")
# The ranking figure is the FIRST bold number on a numbered list line:
#   "1. **Chicken breast** - **26.7 g** protein per 3-ounce serving"
# Matching every bold number instead swept up expense ratios, AUM and the "3" in
# "3-year", producing false "not descending" failures on correctly ordered lists.
_RANK_LINE_RE = re.compile(r"^\s*(\d{1,2})[.)]\s+(.*)$")
_BOLD_NUM_RE = re.compile(r"\*\*[^*]*?([0-9]+(?:\.[0-9]+)?)\s*(?:%|g\b|kg|₹|Rs)?[^*]*?\*\*",
                          re.IGNORECASE)


def ranked_values(answer: str) -> list:
    """One figure per numbered list item, in list order."""
    out = []
    for line in (answer or "").split("\n"):
        m = _RANK_LINE_RE.match(line)
        if not m:
            continue
        nums = _BOLD_NUM_RE.findall(m.group(2))
        if nums:
            out.append(float(nums[0]))
    return out


def squash(text: str) -> str:
    """
    Lowercase and collapse whitespace, including the typographic look-alikes
    models emit (U+202F, U+00A0, U+2011).

    "Vivek Dhawan" must match "vivek dhawan" — otherwise a correct answer
    fails the check on an invisible character. This bit once already.
    """
    t = text or ""
    for ch in (" ", " ", " ", " "):
        t = t.replace(ch, " ")
    t = t.replace("‑", "-")
    return " ".join(t.lower().split())


def _norm(url: str) -> str:
    u = (url or "").strip().lower().rstrip("/.,)")
    u = re.sub(r"^https?://", "", u)
    return re.sub(r"^www\.", "", u)


def universal_checks(answer: str, stats: dict) -> list:
    """Checks applied to every case, regardless of what it asks."""
    failures = []

    if not answer or not answer.strip():
        failures.append("empty answer")
        return failures

    m = _PLACEHOLDER_RE.search(answer)
    if m:
        failures.append(f"placeholder citation {m.group(0)!r}")

    # Every URL in the answer body must be one we actually retrieved.
    allowed = {_norm(u) for u in (stats.get("sources") or [])}
    body = answer.split("**Sources:**")[0]
    for url in _URL_RE.findall(body):
        key = _norm(url)
        if allowed and not any(key.startswith(a) or a.startswith(key) for a in allowed):
            failures.append(f"cited a URL that was not retrieved: {url[:60]}")
            break
        if not allowed:
            failures.append(f"cited {url[:50]} but no sources were recorded")
            break

    if "I ran into an error" in answer or "went wrong" in answer.lower():
        failures.append("answer is an error message")

    return failures


def case_checks(answer: str, stats: dict, expect: dict) -> list:
    failures = []
    low = squash(answer)

    if "route" in expect and stats.get("route") != expect["route"]:
        failures.append(f"route={stats.get('route')} expected {expect['route']}")

    # `route_not` instead of `route` where more than one outcome is acceptable
    # but one is definitely wrong. Live fetching is not deterministic — measured
    # on one run, every tier returned 0 usable pages and the pipeline correctly
    # fell back to general knowledge (invariant 26). Pinning `route: web` there
    # fails the suite for behaving properly, and a suite that cries wolf gets
    # ignored. What a time-bound question must NEVER do is answer from the
    # static local corpus, and that is what this expresses.
    forbidden = expect.get("route_not")
    if forbidden:
        forbidden = [forbidden] if isinstance(forbidden, str) else list(forbidden)
        if stats.get("route") in forbidden:
            failures.append(f"route={stats.get('route')} is forbidden for this case")

    if "intent" in expect and stats.get("intent") != expect["intent"]:
        failures.append(f"intent={stats.get('intent')} expected {expect['intent']}")

    for s in expect.get("must_contain", []):
        if squash(s) not in low:
            failures.append(f"missing required text {s!r}")

    anys = expect.get("must_contain_any")
    if anys and not any(squash(s) in low for s in anys):
        failures.append(f"none of {anys} present")

    for s in expect.get("must_not_contain", []):
        if squash(s) in low:
            failures.append(f"contains forbidden text {s!r}")

    if expect.get("no_sources") and (stats.get("sources") or []):
        failures.append(f"cited {len(stats['sources'])} sources but should cite none")

    if "min_sources" in expect:
        n = len(stats.get("sources") or [])
        if n < expect["min_sources"]:
            failures.append(f"{n} sources, expected >= {expect['min_sources']}")

    if "min_chars" in expect and len(answer) < expect["min_chars"]:
        failures.append(f"answer is {len(answer)} chars, expected >= {expect['min_chars']}")

    if "max_seconds" in expect and (stats.get("elapsed") or 0) > expect["max_seconds"]:
        failures.append(f"took {stats.get('elapsed', 0):.1f}s, budget {expect['max_seconds']}s")

    if expect.get("descending"):
        ranked = ranked_values(answer)
        # Only judge lists long enough to actually have an order.
        if len(ranked) >= 3 and ranked != sorted(ranked, reverse=True):
            failures.append(f"ranked values not descending: {ranked}")

    # --- Retrieval quality, measured separately from answer quality ---------
    # The single most useful diagnostic a RAG system can have. A failing case
    # says the answer was wrong; these say WHY — whether retrieval never found
    # the evidence, or found it and generation failed to use it. Those have
    # completely different fixes, and without the distinction the choice is
    # guesswork. It is how weeks get spent tuning a reranker for a document
    # that was never retrieved at all.
    #
    # Declare `should_retrieve:` in a case with the URLs that genuinely hold
    # the answer. Recall@k asks whether they were in the pool; MRR asks whether
    # they were ranked high enough to survive the context budget — with ~8
    # chunks fitting under the TPM cap, rank 1 and rank 20 are the difference
    # between an answer and a shrug.
    wanted = expect.get("should_retrieve") or []
    if wanted:
        got = stats.get("sources") or []
        k = expect.get("recall_k", len(got) or 1)
        recall = recall_at_k(got, wanted, k)
        mrr = mean_reciprocal_rank(got, wanted)
        stats["recall_at_k"] = round(recall, 3)
        stats["mrr"] = round(mrr, 3)

        floor = expect.get("min_recall", 1.0)
        if recall < floor:
            missed = [w for w in wanted
                      if not any(_norm(g).startswith(_norm(w)) or
                                 _norm(w).startswith(_norm(g)) for g in got[:k])]
            failures.append(
                f"RETRIEVAL: recall@{k}={recall:.2f} below {floor:.2f} — "
                f"never retrieved {missed[:2]}. The evidence was not found, so "
                f"no prompt or reranking change will fix this answer.")
        elif mrr < expect.get("min_mrr", 0.0):
            failures.append(
                f"RETRIEVAL: the right source was found but ranked {int(1/mrr)} "
                f"(mrr={mrr:.2f}); it may not survive the context budget.")

    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="run only cases whose id contains this substring")
    ap.add_argument("--no-cache", action="store_true", help="bypass the answer cache")
    ap.add_argument("--json", metavar="PATH", help="write a machine-readable report")
    ap.add_argument("--verbose", action="store_true", help="print each full answer")
    ap.add_argument("--cases", metavar="PATH",
                    help="golden-set file to run (default eval/cases.yaml, or $EVAL_CASES). "
                         "Keep your deployment's own questions in a separate file so a "
                         "product upgrade never overwrites them.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    cases_file = Path(args.cases) if args.cases else CASES_FILE
    if not cases_file.exists():
        print(f"No such case file: {cases_file}")
        return 1
    print(f"Cases: {cases_file}")
    cases = yaml.safe_load(cases_file.read_text(encoding="utf-8")) or []
    if args.only:
        cases = [c for c in cases if args.only in c["id"]]
    if not cases:
        print("No cases matched.")
        return 1

    print(f"Loading pipeline...", flush=True)
    from rag_core import answer_question_dynamic
    import cache

    results = []
    print(f"\nRunning {len(cases)} case(s)\n" + "=" * 78, flush=True)

    for case in cases:
        cid, question, expect = case["id"], case["question"], case.get("expect", {})
        if args.no_cache:
            cache.invalidate_answer(question)

        stats: dict = {}
        t0 = time.time()
        try:
            answer = "".join(str(c) for c in
                             answer_question_dynamic(question, stats=stats))
            error = None
        except Exception as e:
            answer, error = "", f"{type(e).__name__}: {e}"
        elapsed = time.time() - t0
        stats.setdefault("elapsed", elapsed)

        # Status lines are yielded to the UI but are not part of the answer.
        answer = re.sub(r"^\*Searching the web[^\n]*\*\s*", "", answer).strip()

        failures = [error] if error else (
            universal_checks(answer, stats) + case_checks(answer, stats, expect)
        )
        ok = not failures
        results.append({"id": cid, "question": question, "ok": ok,
                        "failures": failures, "elapsed": round(elapsed, 1),
                        "route": stats.get("route"), "intent": stats.get("intent"),
                        "sources": len(stats.get("sources") or []),
                        "chars": len(answer),
                        # A FAILING case keeps its answer in full: that text is
                        # the entire evidence for why it failed, and a 200-char
                        # preview reliably cuts off before the part at fault —
                        # a ranking slips at item 4, a citation leaks at the
                        # end. Passes keep the preview, so the file stays small.
                        "answer": answer if (args.verbose or not ok) else answer[:200]})

        mark = "PASS" if ok else "FAIL"
        print(f"{mark}  {cid:<28} {elapsed:5.1f}s  route={str(stats.get('route')):<8} "
              f"intent={str(stats.get('intent')):<18} {len(answer):>5}ch")
        for f in failures:
            print(f"        - {f}")
        if args.verbose:
            print("        " + answer.replace("\n", "\n        ")[:1500] + "\n")

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    med = sorted(r["elapsed"] for r in results)[total // 2]

    print("=" * 78)
    print(f"  {passed}/{total} passed   median {med:.1f}s")
    routes = {}
    for r in results:
        routes[r["route"]] = routes.get(r["route"], 0) + 1
    print("  routes: " + "  ".join(f"{k}={v}" for k, v in sorted(routes.items(), key=str)))

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"  report written to {args.json}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
