# backfill_context.py
"""
Add contextual headers to chunks that were indexed before headers existed.

A chunk loses its document identity the moment it is split. Measured on the
live store: the word "zyntrix" appears in ZERO of the 757 chunks, even though one
of the indexed pages is `vitalishealth.com/products/pain-care/zyntrix`. The product
name lives in the URL, in metadata — the body text says "ibuprofen", "tablet",
"pain", never the brand. So:

  * the lexical channel cannot find it (there is no term to match), and
  * the dense channel cannot tell it from any other analgesic page, because
    the only thing that distinguishes them is a name that isn't in the text.

`retrieval.contextualize` fixes that for everything indexed from now on. This
script fixes what is already there, without re-fetching a single page — Chroma
stores the document text, so the header can be prepended in place.

Re-embedding is the slow part and it is what makes the DENSE channel benefit;
the lexical channel works from the stored text alone and improves the moment
the documents are rewritten. `--no-reembed` therefore gives most of the win in
seconds, and is the right choice if you plan to re-index soon anyway.

    python backfill_context.py --dry-run     # what would change, changes nothing
    python backfill_context.py               # rewrite + re-embed
    python backfill_context.py --no-reembed  # rewrite text only, much faster
    python backfill_context.py --verify      # how many chunks carry a header

Safe to re-run: `contextualize` is idempotent, so a second pass is a no-op.
Close the Streamlit app first — Windows holds file locks on an open Chroma store.
"""
import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

import config
from retrieval import contextualize, chunk_header, strip_header

BATCH = 64


def _collection():
    import chromadb
    client = chromadb.PersistentClient(path=config.VECTOR_DB_CONFIG["path"])
    return client.get_collection(config.VECTOR_DB_CONFIG["collection_name"])


def _load(col):
    got = col.get(include=["documents", "metadatas"])
    return (got.get("ids") or [], got.get("documents") or [],
            got.get("metadatas") or [])


def verify() -> int:
    """How many chunks already carry a header, and can their names be recovered?"""
    col = _collection()
    ids, docs, metas = _load(col)
    with_header = sum(1 for d in docs if (d or "").lstrip().startswith("["))
    named = sum(1 for m in metas if chunk_header(url=(m or {}).get("source", "")))

    print(f"collection      : {config.VECTOR_DB_CONFIG['collection_name']}")
    print(f"chunks          : {len(ids)}")
    print(f"carrying header : {with_header}")
    print(f"header derivable: {named}  (from the source URL)")
    if len(ids) and with_header < named:
        print(f"\n{named - with_header} chunk(s) could carry a name and do not. "
              f"Run: python backfill_context.py")
    return 0


def backfill(dry_run: bool = False, reembed: bool = True) -> int:
    col = _collection()
    ids, docs, metas = _load(col)
    if not ids:
        logging.warning("Collection is empty; nothing to do.")
        return 0

    changed_ids, changed_docs = [], []
    for cid, doc, meta in zip(ids, docs, metas):
        meta = meta or {}
        url = meta.get("source") or ""
        # Strip whatever header is there before writing the right one.
        # `contextualize` is idempotent only against an IDENTICAL header, so a
        # chunk carrying a WRONG one — the query-shaped headers that poisoned
        # this store — would otherwise get a second header stacked on top of
        # the first rather than repaired. Stripping first also makes a re-run a
        # true no-op regardless of what the previous run wrote.
        # `topic` is NOT passed, for the same reason the indexer stopped
        # passing it (invariant 91): that metadata field holds the SEARCH QUERY
        # that found the page, not a property of the page. `_usable_topic`
        # catches the question-shaped ones, but a short noun-phrase query slips
        # through it — "How to Gain Muscle — body physique improvement tips —
        # healthline.com" survived the first repair pass because those four
        # words read like a descriptor. The page's own identity comes from its
        # URL slug; the query has no business in its header at all.
        updated = contextualize(strip_header(doc or ""), url=url)
        if updated != doc:
            changed_ids.append(cid)
            changed_docs.append(updated)

    logging.info(f"{len(changed_ids)} of {len(ids)} chunk(s) need a header.")
    if not changed_ids:
        return 0

    for sample in changed_docs[:3]:
        logging.info(f"  e.g. {sample.splitlines()[0]}")

    if dry_run:
        logging.info("Dry run: nothing written.")
        return 0

    embeddings = None
    if reembed:
        # Imported here, not at module scope, so --dry-run and --verify stay
        # fast: importing utils loads BGE-large and a cross-encoder.
        from utils import embed_texts
        logging.info(f"Re-embedding {len(changed_docs)} chunk(s)...")
        embeddings = []
        for i in range(0, len(changed_docs), BATCH):
            batch = changed_docs[i:i + BATCH]
            embeddings.extend(list(v) for v in embed_texts(batch))
            logging.info(f"  {min(i + BATCH, len(changed_docs))}/{len(changed_docs)}")
    else:
        logging.info("Skipping re-embedding: the lexical channel improves now, "
                     "the dense channel improves at the next re-index.")

    for i in range(0, len(changed_ids), BATCH):
        kwargs = {"ids": changed_ids[i:i + BATCH],
                  "documents": changed_docs[i:i + BATCH]}
        if embeddings is not None:
            kwargs["embeddings"] = embeddings[i:i + BATCH]
        col.update(**kwargs)

    logging.info(f"Updated {len(changed_ids)} chunk(s).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="report, change nothing")
    ap.add_argument("--no-reembed", action="store_true",
                    help="rewrite text only; skip the slow embedding pass")
    ap.add_argument("--verify", action="store_true", help="report header coverage")
    args = ap.parse_args()

    try:
        if args.verify:
            return verify()
        return backfill(dry_run=args.dry_run, reembed=not args.no_reembed)
    except Exception as e:
        logging.error(f"Backfill failed: {e}")
        logging.error("If this is a file-lock error, close the Streamlit app first.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
