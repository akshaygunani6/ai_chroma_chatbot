# eval/from_feedback.py
"""
Turn downvoted real questions into golden-set cases.

The gap this closes: every regression case in this project was written because
someone NOTICED a bad answer and bothered to encode it. That does not scale and
does not survive anyone leaving. Meanwhile `data/feedback.jsonl` already records
exactly which answers users rejected, and `data/interactions.jsonl` records what
the pipeline did to produce them — the two files together contain everything a
regression case needs, and nothing reads them.

    python eval/from_feedback.py --dry-run     # show what would be written
    python eval/from_feedback.py               # append new cases
    python eval/from_feedback.py --limit 20

Output goes to `eval/cases.from_feedback.yaml`, never to `cases.yaml`: generated
cases are DEPLOYMENT data (invariant 52) and must not be mixed with the curated
product set. Run them with:

    python eval/run_eval.py --cases eval/cases.from_feedback.yaml

**What a generated case can and cannot assert.** It does not know the right
answer — nobody recorded one. What it does know is precisely how this answer
failed, so it asserts "do not do THAT again": too short, refused, cited
nothing, opened with a preamble. That is what a regression case is for. Treat
each generated case as a draft: tighten it with `must_contain` once you know
what the answer should have said.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

OUT_FILE = Path(__file__).parent / "cases.from_feedback.yaml"
CURATED_FILE = Path(__file__).parent / "cases.yaml"

# Phrases that mark an answer as a refusal rather than an answer. Kept in step
# with rag_core._REFUSAL_RE — a generated case asserting the wrong wording is
# worse than no case.
_REFUSAL_MARKERS = [
    "do not contain", "does not contain", "don't contain", "doesn't contain",
    "no specific", "not listed in", "not mentioned in", "no evidence in the",
    "could not find", "unable to find",
]

# Openings that announce the answer instead of being it (invariant 64).
_PREAMBLE_MARKERS = [
    "You'll get", "You will get", "Here's a list", "Here is a list",
    "In this answer", "This guide will", "Below you will find",
]

_SHORT_ANSWER = 250


def _slug(text: str, limit: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return (s[:limit].rstrip("_") or "case")


def _load_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def _existing_questions() -> set:
    """Questions already covered, in either file, so re-runs add nothing twice."""
    seen = set()
    for path in (CURATED_FILE, OUT_FILE):
        if not path.exists():
            continue
        try:
            for case in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
                q = (case.get("question") or "").strip().lower()
                if q:
                    seen.add(" ".join(q.split()))
        except Exception:
            continue
    return seen


def _expectations(answer: str, interaction: dict, note: str) -> tuple:
    """
    (expect dict, list of human-readable reasons) derived from HOW it failed.

    Only assertions the recorded evidence actually supports. A generated case
    that guesses at the right answer would fail for the wrong reason and get
    deleted, taking the real signal with it.
    """
    expect: dict = {}
    why: list = []
    ans = answer or ""
    low = ans.lower()

    hits = [m for m in _REFUSAL_MARKERS if m in low]
    if hits:
        expect["must_not_contain"] = sorted(set(hits))
        why.append("refused instead of answering")

    if 0 < len(ans) < _SHORT_ANSWER:
        expect["min_chars"] = _SHORT_ANSWER
        why.append(f"answer was only {len(ans)} characters")

    preambles = [m for m in _PREAMBLE_MARKERS if m.lower() in low]
    if preambles:
        expect.setdefault("must_not_contain", []).extend(preambles)
        expect["must_not_contain"] = sorted(set(expect["must_not_contain"]))
        why.append("opened with a preamble instead of the answer")

    sources = interaction.get("sources") or []
    route = interaction.get("route")
    if not sources and route in ("web", "local", "site"):
        expect["min_sources"] = 1
        why.append(f"route was {route} but nothing was cited")

    elapsed = interaction.get("elapsed") or 0
    if elapsed > 60:
        expect["max_seconds"] = 90
        why.append(f"took {elapsed:.0f}s")

    # A note is the user telling you what was wrong; it belongs in the case even
    # when nothing can be asserted from it automatically.
    if note.strip():
        why.append(f"user note: {note.strip()}")

    if not expect:
        # Nothing measurable failed, so assert only that it still produces a
        # real answer. Weak, but it pins the question so a human can tighten it.
        expect["min_chars"] = _SHORT_ANSWER
        why.append("downvoted with no automatically detectable defect — "
                   "TIGHTEN THIS CASE by hand")

    return expect, why


def build(limit: int) -> list:
    import feedback

    interactions = {r.get("id"): r for r in _load_jsonl(feedback.INTERACTIONS_LOG)}
    already = _existing_questions()

    cases, seen = [], set()
    for rec in reversed(_load_jsonl(feedback.FEEDBACK_LOG)):   # newest first
        if rec.get("rating") != "down":
            continue
        q = " ".join((rec.get("query") or "").split())
        key = q.lower()
        if not q or key in seen or key in already:
            continue
        seen.add(key)

        inter = interactions.get(rec.get("id"), {})
        expect, why = _expectations(inter.get("answer", ""), inter,
                                    rec.get("note") or "")

        cases.append({
            "id": f"fb_{_slug(q)}",
            "question": q,
            "why": ("Downvoted by a user on "
                    f"{(rec.get('ts') or '')[:10]}. Observed: "
                    + "; ".join(why) + "."),
            "expect": expect,
        })
        if len(cases) >= limit:
            break
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=25,
                    help="maximum new cases to generate (default 25)")
    ap.add_argument("--dry-run", action="store_true", help="print, write nothing")
    args = ap.parse_args()

    cases = build(args.limit)
    if not cases:
        print("No new downvoted questions to add.")
        print("(Every downvote is either already covered, or there are none yet.)")
        return 0

    body = yaml.safe_dump(cases, sort_keys=False, allow_unicode=True,
                          default_flow_style=False, width=88)
    if args.dry_run:
        print(f"# {len(cases)} case(s) would be appended to {OUT_FILE}\n")
        print(body)
        return 0

    header = ("# Generated from user downvotes by eval/from_feedback.py.\n"
              "# DEPLOYMENT data, not product code — safe to edit by hand.\n"
              "# Each case asserts only how the answer FAILED; add must_contain\n"
              "# once you know what it should have said.\n")
    exists = OUT_FILE.exists()
    with open(OUT_FILE, "a", encoding="utf-8") as f:
        if not exists:
            f.write(header)
        f.write("\n" + body)

    print(f"Added {len(cases)} case(s) to {OUT_FILE}")
    for c in cases:
        print(f"  {c['id']}: {c['question'][:66]}")
    print(f"\nRun them:  python eval/run_eval.py --cases {OUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
