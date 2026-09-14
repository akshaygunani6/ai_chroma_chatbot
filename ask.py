# ask.py
"""
Ask one question and see WHY the answer came out that way.

The UI shows an answer and a few provenance badges. When an answer is wrong,
that is not enough to act on: the useful question is always which stage failed,
and the stages fail in ways that look identical from the outside.

    a wrong answer from good sources     -> a prompt/shape problem
    a wrong answer from bad sources      -> a search-query or ranking problem
    a vague answer from empty sources    -> a fetching problem
    "the sources do not contain this"    -> a grounding-contract problem

This prints all four so the diagnosis takes seconds instead of a debugging
session. Every real fix this project has had started with exactly this trail.

    python ask.py "why there are no job calls in 2026?"
    python ask.py "what is the dosage of X" --fresh     # bypass the answer cache
    python ask.py "..." --chunks                        # show the retrieved text
"""
import argparse
import io
import logging
import sys
import time

# A piped or redirected stdout on Windows defaults to cp1252, and this report
# is full of box-drawing rules, bullets and rupee/euro signs — so the tool
# crashed with UnicodeEncodeError the moment anyone did `python ask.py ... |
# more` or `> out.txt`, which is exactly when a long diagnostic is most useful.
# `errors="replace"` rather than a hard UTF-8 guarantee: a mangled character in
# a diagnostic is a nuisance, a traceback instead of the diagnosis is not.
for _stream in ("stdout", "stderr"):
    try:
        getattr(sys, _stream).reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Route library chatter away from the report; keep our own INFO lines.
logging.basicConfig(level=logging.WARNING, format="%(message)s")
for _noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers",
               "chromadb", "PIL", "playwright"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)


def _rule(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m\n" + "─" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", help="the question to ask")
    ap.add_argument("--fresh", action="store_true",
                    help="bypass the answer cache (a cached answer hides every bug "
                         "that produced it)")
    ap.add_argument("--chunks", action="store_true",
                    help="print the retrieved text the answer was written from")
    ap.add_argument("--trace", action="store_true",
                    help="show the pipeline's own routing/fetch log")
    args = ap.parse_args()

    if args.trace:
        logging.getLogger().setLevel(logging.INFO)

    from cache import invalidate_answer
    from rag_core import answer_question_dynamic
    from retrieval import name_tokens, lexical_query_terms
    from scoring import (looks_like_advice_request, looks_like_task_request,
                         is_time_sensitive, is_multi_part, looks_like_computation,
                         safety_topic)

    q = args.question.strip()
    if args.fresh:
        invalidate_answer(q)

    _rule("QUESTION")
    print(q)
    print(f"\n  names           : {sorted(name_tokens(q)) or '(none detected)'}")
    print(f"  lexical keys    : {lexical_query_terms(q)}")
    print(f"  advisory / task : {looks_like_advice_request(q)} / {looks_like_task_request(q)}")
    print(f"  time-sensitive  : {is_time_sensitive(q)}")
    # Which CONDITIONAL prompt blocks this question switched on. Without this
    # the blocks are invisible from the outside: a safety referral that failed
    # to fire and one that was never meant to look identical in the answer.
    blocks = [name for name, on in (
        ("multi-part", is_multi_part(q)),
        ("arithmetic", looks_like_computation(q)),
        (f"safety:{safety_topic(q)}", bool(safety_topic(q))),
    ) if on]
    print(f"  prompt blocks   : {', '.join(blocks) if blocks else '(none — plain path)'}")

    stats: dict = {}
    t0 = time.time()
    _rule("ANSWER")
    parts = []
    try:
        for piece in answer_question_dynamic(q, stats=stats):
            parts.append(piece)
            sys.stdout.write(piece)
            sys.stdout.flush()
    except Exception as e:
        print(f"\n[pipeline raised] {type(e).__name__}: {e}")
    elapsed = time.time() - t0
    print()

    _rule("HOW IT WAS PRODUCED")
    route = stats.get("route")
    print(f"  route           : {route}")
    print(f"  intent          : {stats.get('intent')}   entity={stats.get('entity')!r}")
    if stats.get("search_provider"):
        print(f"  search          : {stats['search_provider']}"
              f"   query={stats.get('search_query')!r}")
    if stats.get("technologies"):
        print(f"  technologies    : {stats['technologies']}")
    if stats.get("resolved_query"):
        print(f"  follow-up as    : {stats['resolved_query']!r}")
    print(f"  local top sim   : {stats.get('top_sim')}  "
          f"(web fallback below {_threshold()})")
    print(f"  pages read      : {stats.get('pages_read')}")
    print(f"  elapsed         : {elapsed:.1f}s"
          f"{'  (CACHED — rerun with --fresh)' if stats.get('cached') else ''}")

    g = stats.get("grounding")
    if g is not None:
        unver = stats.get("unverified") or []
        print(f"  grounded        : {g:.0%}"
              + (f"   unverified: {unver[:6]}" if unver else "   (nothing unverified)"))

    srcs = stats.get("sources") or []
    _rule(f"SOURCES ({len(srcs)})")
    if not srcs:
        print("  none — the answer was NOT written from retrieved pages.")
        if route == "general":
            print("  This is the general-knowledge path: retrieval found nothing on")
            print("  topic. Check the search query above, not the prompt.")
    for s in srcs:
        print(f"  {s}")

    if args.chunks:
        _rule("RETRIEVED TEXT")
        for i, doc in enumerate(stats.get("context_docs") or [], 1):
            src = (getattr(doc, "metadata", {}) or {}).get("source", "?")
            body = " ".join((getattr(doc, "page_content", "") or "").split())
            print(f"\n  [{i}] {src}\n      {body[:400]}")
        if not stats.get("context_docs"):
            print("  (not recorded for this route)")

    _rule("WHAT TO LOOK AT")
    for line in _diagnose(stats, "".join(parts)):
        print(f"  • {line}")
    return 0


def _threshold() -> float:
    import config
    return config.BEST_SCORE_WEAK


def _diagnose(stats: dict, answer: str) -> list:
    """Point at the stage most likely responsible, rather than guessing."""
    out = []
    route, srcs = stats.get("route"), stats.get("sources") or []
    low = (answer or "").lower()

    if stats.get("cached"):
        out.append("Served from cache — this answer may predate your last fix. "
                   "Re-run with --fresh before concluding anything.")
    if route == "general" or (not srcs and route == "web"):
        out.append("No usable sources. This is a SEARCH or FETCH problem, not a "
                   "prompt problem: check the search query in --trace, then whether "
                   "the pages actually returned text.")
    if any(m in low for m in ("do not contain", "does not contain", "no specific",
                             "not listed in")):
        out.append("The answer refuses on grounding. If the question asked what to "
                   "ADD or IMPROVE, the intent should be advice_request — the "
                   "sources are the situation, not the answer (invariant 57).")
    g = stats.get("grounding")
    if g is not None and g < 0.5 and stats.get("unverified"):
        out.append("Low grounding with specific unverified terms — check whether "
                   "those are inventions or ordinary vocabulary (invariants 41, 67).")
    if srcs and len(answer) < 250:
        out.append("Sources were retrieved but the answer is very short. Look at "
                   "the shape's max_tokens and at whether reasoning tokens ate the "
                   "budget (invariant 9).")
    if not out:
        out.append("Nothing anomalous. If the answer is still wrong, the sources "
                   "are probably weak — inspect them with --chunks.")
    return out


if __name__ == "__main__":
    sys.exit(main())
