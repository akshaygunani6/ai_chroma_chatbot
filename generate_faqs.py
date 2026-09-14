# generate_faqs.py
"""
Turn indexed pages into a verified-answer memory, offline.

The cheapest layer in this system is `curated_qa`: `feedback.find_curated_answer`
is checked BEFORE retrieval, before intent detection and before any API call, so
a hit costs zero tokens and about two milliseconds. On this deployment it held
**two rows** against a 3,191-chunk corpus — the layer that can answer for free
was empty, while every question paid the full 5-9k tokens.

Meanwhile the knowledge graph spends ONE LLM CALL PER INDEXED PAGE to build
triples that answered roughly 1 question in 17. This script is that budget,
spent where hits are free.

It reads pages back out of Chroma — no re-fetching, the text is already stored —
asks a model for the questions each page actually answers, verifies every answer
against the page with `grounding.check_grounding`, and promotes the survivors.

    python generate_faqs.py --dry-run --limit 5      # see what it would write
    python generate_faqs.py --domain megawecare.com  # your own content first
    python generate_faqs.py --local                  # unmetered, see below
    python generate_faqs.py --limit 200

**Run it on a local model.** Generation here has no latency requirement, so it
has no business competing with live questions for a 200,000 token/day allowance
(invariant 32). Point `LOCAL_LLM_BASE_URL` at Ollama and pass `--local`:

    ollama serve && ollama pull qwen3.6:8b
    LOCAL_LLM_BASE_URL=http://localhost:11434/v1 python generate_faqs.py --local

Safe to re-run: a page that already has curated entries is skipped, so this
resumes after an interruption rather than duplicating work.
"""
import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
for _noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "chromadb"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)

import config

# How much of a page the model is shown. A page is 6.5 chunks on average here;
# this is generous enough for a product page or an article and still well inside
# a small local model's context.
PAGE_CHARS = int(config.__dict__.get("FAQ_PAGE_CHARS", 6000))
QUESTIONS_PER_PAGE = 4
# A generated answer has to be checkable against its own page.
#
# Higher than the live `GROUNDING_MIN_RATIO` (0.75) on purpose, and the
# difference is not cosmetic: live, the grounding check is ADVISORY — it prints
# a warning beside an answer the reader can weigh against visible sources. Here
# it is a GATE, and what it admits is served verbatim, before retrieval, on
# every future matching question, with nothing downstream ever re-examining it.
# At 0.75 a promoted entry can carry one unverified specific in four; for a
# catalogue of medicines answered as fact, that is too loose.
#
# Measured on the first two pages: 0.85 keeps the six answers that scored 100%
# and drops two at 79% and 83% — a yield worth having at a bar worth trusting.
MIN_GROUNDING = 0.85


_SYSTEM = """You write the FAQ for a single web page.

You are given ONE page of text. Produce the questions a real person would ask
that THIS PAGE genuinely answers, with the answer drawn only from the page.

Rules:
1. Every answer must be stated on the page. Never add a fact, figure, dosage,
   indication, price or claim that is not there. If the page does not support a
   good answer, return fewer questions — an empty list is a valid response.
2. Write the question the way a USER would type it, and NAME the subject in it.
   "What is the dosage of Nova C?" not "What is the dosage?" — the question is
   stored on its own and matched against future questions, so a question that
   names nothing will match the wrong thing.
3. Vary the question shape: what it is, what it contains, who it is for, how to
   use it, what it costs, how it compares. Do not write four versions of one
   question.
4. Answers are one to three sentences. Copy figures and names exactly.
5. No marketing language. No "our product". State the fact.

Return ONLY a JSON object:
{"faqs": [{"question": "...", "answer": "..."}]}"""


def _page_text(chunks: List[str], limit: int = PAGE_CHARS) -> str:
    """Reassemble a page from its stored chunks, headers stripped."""
    from retrieval import strip_header
    seen, parts, total = set(), [], 0
    for c in chunks:
        body = strip_header(c or "").strip()
        if not body or body in seen:
            continue
        seen.add(body)
        parts.append(body)
        total += len(body)
        if total >= limit:
            break
    return "\n\n".join(parts)[:limit]


def load_pages(domain: Optional[str] = None) -> List[Tuple[str, List[str]]]:
    """Every indexed page as (url, chunks), longest-first."""
    from factory import chroma
    got = chroma._collection.get(include=["documents", "metadatas"], limit=1000000)
    pages: Dict[str, List[str]] = defaultdict(list)
    for doc, meta in zip(got.get("documents") or [], got.get("metadatas") or []):
        src = (meta or {}).get("source") or ""
        if not src:
            continue
        if domain and domain.lower() not in src.lower():
            continue
        pages[src].append(doc)
    # Longest pages first: they support the most questions per LLM call, so an
    # interrupted run has still covered the most valuable material.
    return sorted(pages.items(), key=lambda kv: -sum(len(c) for c in kv[1]))


def already_covered() -> set:
    """Source URLs that already have curated entries, so a re-run is a no-op."""
    try:
        from feedback import _get_curated_store
        store = _get_curated_store()
        if store is None:
            return set()
        got = store._collection.get(include=["metadatas"], limit=1000000)
    except Exception as e:
        logging.debug(f"Could not read curated store: {e}")
        return set()
    done = set()
    for meta in got.get("metadatas") or []:
        try:
            for u in json.loads((meta or {}).get("sources_json") or "[]"):
                done.add(u)
        except Exception:
            continue
    return done


def _parse_faqs(raw: str) -> List[dict]:
    """The model's JSON, defensively. A bad page must not stop the run."""
    if not raw:
        return []
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except Exception:
            return []
    items = data.get("faqs") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q = str(it.get("question") or "").strip()
        a = str(it.get("answer") or "").strip()
        if q and a:
            out.append({"question": q, "answer": a})
    return out


def faqs_for_page(url: str, text: str, local_only: bool) -> List[dict]:
    """Ask the model what this page answers. [] on any failure."""
    from llm import chat as llm_chat, QuotaExceeded
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user",
         "content": f"Page URL: {url}\n\n<page>\n{text}\n</page>\n\n"
                    f"Write up to {QUESTIONS_PER_PAGE} FAQ entries this page answers."},
    ]
    try:
        completion = llm_chat(messages, temperature=0.2, max_tokens=1200,
                              json_mode=True,
                              providers=["local"] if local_only else None)
        return _parse_faqs(completion.choices[0].message.content or "")
    except QuotaExceeded:
        raise
    except Exception as e:
        logging.warning(f"Generation failed for {url}: {e}")
        return []


def verify(faq: dict, page_text: str) -> Tuple[bool, float]:
    """
    Is this answer actually supported by the page it came from?

    The same check that runs on live answers (`grounding.check_grounding`), and
    the reason this script can be trusted to write into a store that is served
    BEFORE retrieval: a promoted answer is never compared against a source
    again, so it has to earn its place once, here.
    """
    from grounding import check_grounding
    try:
        report = check_grounding(faq["answer"], page_text)
        return report["ratio"] >= MIN_GROUNDING, float(report["ratio"])
    except Exception as e:
        logging.debug(f"Grounding check failed: {e}")
        return False, 0.0


def _names_its_subject(question: str) -> bool:
    """
    A stored question that names nothing will match the wrong thing.

    `find_curated_answer` matches on embedding similarity and is gated by
    `same_subject` (invariant 50) — a question with no name falls back to term
    overlap at a high bar, which a generated "What is the dosage?" fails against
    every real question. Worse, it embeds close to every other bare question in
    the store.
    """
    from retrieval import name_tokens, tokenize
    return bool(name_tokens(question)) or len(tokenize(question)) >= 4


def run(limit: int, domain: Optional[str], dry_run: bool, local_only: bool) -> int:
    from llm import QuotaExceeded

    pages = load_pages(domain)
    if not pages:
        logging.error("No indexed pages found. Run the indexer first.")
        return 1

    done = already_covered()
    todo = [(u, c) for u, c in pages if u not in done][:limit]
    logging.info(f"{len(pages)} page(s) indexed"
                 + (f" for domain {domain!r}" if domain else "")
                 + f"; {len(done)} already covered; processing {len(todo)}.")
    if not todo:
        logging.info("Nothing to do.")
        return 0

    from feedback import promote_answer

    kept = skipped = 0
    for i, (url, chunks) in enumerate(todo, 1):
        text = _page_text(chunks)
        if len(text) < 300:
            logging.debug(f"[{i}/{len(todo)}] too little text, skipping: {url}")
            continue
        try:
            faqs = faqs_for_page(url, text, local_only)
        except QuotaExceeded as e:
            logging.error(f"Out of model allowance after {i - 1} page(s): {e}")
            logging.error("Re-run with --local against an unmetered endpoint, "
                          "or wait for the daily reset. Progress is kept.")
            break

        logging.info(f"[{i}/{len(todo)}] {len(faqs)} candidate(s) from {url[:70]}")
        for faq in faqs:
            if not _names_its_subject(faq["question"]):
                logging.info(f"    - names nothing, dropped: {faq['question'][:60]!r}")
                skipped += 1
                continue
            ok, ratio = verify(faq, text)
            if not ok:
                logging.info(f"    - {ratio:.0%} grounded, dropped: {faq['question'][:60]!r}")
                skipped += 1
                continue
            if dry_run:
                print(f"  Q: {faq['question']}\n  A: {faq['answer']}\n     "
                      f"({ratio:.0%} grounded, {url})\n")
            else:
                promote_answer(faq["question"], faq["answer"], sources=[url])
            kept += 1

    verb = "would promote" if dry_run else "promoted"
    logging.info(f"Done: {verb} {kept} entr(ies), dropped {skipped}.")
    if not dry_run and kept:
        try:
            from feedback import curated_count
            logging.info(f"curated_qa now holds {curated_count()} row(s).")
        except Exception:
            pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=25,
                    help="pages to process this run (default 25)")
    ap.add_argument("--domain", help="only pages whose URL contains this, e.g. your own site")
    ap.add_argument("--dry-run", action="store_true", help="print, write nothing")
    ap.add_argument("--local", action="store_true",
                    help="use LOCAL_LLM_BASE_URL only — no metered allowance spent")
    args = ap.parse_args()

    if args.local and not config.LOCAL_LLM_BASE_URL:
        logging.error("--local needs LOCAL_LLM_BASE_URL set, e.g. "
                      "http://localhost:11434/v1 for Ollama.")
        return 1
    try:
        return run(args.limit, args.domain, args.dry_run, args.local)
    except KeyboardInterrupt:
        logging.info("Interrupted. Progress is kept; re-run to continue.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
