# migrate_embeddings.py
"""
Re-embed the existing corpus after changing EMBEDDING_CONFIG["model_name"].

A Chroma collection's vector dimension is fixed at creation, so switching
embedding models makes the old directory unreadable (1024-dim vectors vs a
768-dim query). The usual advice is "delete and re-index", but that throws away
every page you already fetched and every knowledge-graph triple you paid an LLM
call to extract.

Chroma stores the document TEXT alongside the vectors, so nothing needs
re-fetching: export the documents, rebuild the store with the new model, and
re-embed locally. A 147-chunk corpus takes a few seconds.

    python migrate_embeddings.py --export      # back up first (always safe)
    python migrate_embeddings.py --migrate     # export, rebuild, re-import
    python migrate_embeddings.py --verify      # check dimensions and counts

The export file is kept afterwards, so a failed migration is recoverable.
"""
import os
import sys
import json
import shutil
import argparse
import logging
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

BACKUP_PATH = os.getenv("MIGRATION_BACKUP", "data/corpus_export.json")


def _client(path: str):
    import chromadb
    return chromadb.PersistentClient(path=path)


def export_corpus(chroma_dir: str, out_path: str = BACKUP_PATH) -> int:
    """Dump every collection's documents + metadata to JSON. No models loaded."""
    client = _client(chroma_dir)
    payload = {"exported_at": datetime.now(timezone.utc).isoformat(), "collections": {}}
    total = 0

    for col_info in client.list_collections():
        name = col_info.name
        col = client.get_collection(name)
        got = col.get(include=["documents", "metadatas"])
        docs = got.get("documents") or []
        metas = got.get("metadatas") or []
        payload["collections"][name] = [
            {"document": d, "metadata": m or {}}
            for d, m in zip(docs, metas) if d
        ]
        total += len(payload["collections"][name])
        logging.info(f"Exported {len(payload['collections'][name])} chunk(s) from '{name}'")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    logging.info(f"Wrote backup to {out_path} ({total} chunks total)")
    return total


def import_corpus(in_path: str = BACKUP_PATH, target_dir: str = None) -> int:
    """Re-add exported documents, embedding them with the CURRENT model."""
    with open(in_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    # Imported here so the export path stays model-free.
    from langchain_core.documents import Document
    from langchain_community.vectorstores import Chroma
    from factory import embeddings
    import config

    dest = target_dir or config.VECTOR_DB_CONFIG["path"]
    total = 0
    for name, rows in payload.get("collections", {}).items():
        if not rows:
            logging.info(f"Collection '{name}' was empty; skipping.")
            continue
        store = Chroma(
            collection_name=name,
            persist_directory=dest,
            embedding_function=embeddings,
        )
        docs = [Document(page_content=r["document"], metadata=r.get("metadata") or {})
                for r in rows if r.get("document")]
        # Batch so a large corpus does not build one enormous request.
        for i in range(0, len(docs), 128):
            store.add_documents(docs[i:i + 128])
        logging.info(f"Re-embedded {len(docs)} chunk(s) into '{name}'")
        total += len(docs)
    return total


def verify(chroma_dir: str) -> None:
    import config
    from factory import embeddings, EMBEDDING_DIM
    client = _client(chroma_dir)
    logging.info(f"Model: {config.EMBEDDING_CONFIG['model_name']} (dim {EMBEDDING_DIM})")
    for col_info in client.list_collections():
        col = client.get_collection(col_info.name)
        count = col.count()
        dim = "-"
        if count:
            got = col.get(limit=1, include=["embeddings"])
            embs = got.get("embeddings")
            if embs is not None and len(embs):
                dim = len(embs[0])
        status = "OK" if dim in ("-", EMBEDDING_DIM) else f"MISMATCH (expected {EMBEDDING_DIM})"
        logging.info(f"  {col_info.name}: {count} chunks, dim {dim} — {status}")


def main() -> int:
    import config
    chroma_dir = config.VECTOR_DB_CONFIG["path"]

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true", help="Back up documents to JSON and stop.")
    ap.add_argument("--migrate", action="store_true", help="Export, rebuild the store, re-embed.")
    ap.add_argument("--into", metavar="DIR",
                    help="Re-embed the backup into a NEW directory instead of replacing the "
                         "current one. Use this while the app is running: Windows holds file "
                         "locks on an open Chroma store, and a separate directory avoids both "
                         "the lock and any downtime. Point CHROMA_DIR at it afterwards.")
    ap.add_argument("--verify", action="store_true", help="Report collection counts and dimensions.")
    ap.add_argument("--yes", action="store_true", help="Skip the confirmation prompt.")
    args = ap.parse_args()

    if args.export:
        export_corpus(chroma_dir)
        return 0

    if args.into:
        if not os.path.exists(BACKUP_PATH):
            export_corpus(chroma_dir)
        n = import_corpus(BACKUP_PATH, target_dir=args.into)
        logging.info(f"Re-embedded {n} chunk(s) into {args.into}")
        verify(args.into)
        logging.info(f"Now set CHROMA_DIR={args.into} (or update config.py) and restart the app.")
        return 0

    if args.verify:
        verify(chroma_dir)
        return 0

    if not args.migrate:
        ap.print_help()
        return 1

    if not os.path.exists(chroma_dir):
        logging.info(f"{chroma_dir} does not exist — nothing to migrate. Just run the indexer.")
        return 0

    total = export_corpus(chroma_dir)
    if total == 0:
        logging.info("Corpus is empty; removing the old store and stopping.")
        shutil.rmtree(chroma_dir, ignore_errors=True)
        return 0

    if not args.yes:
        print(f"\nAbout to DELETE {chroma_dir} and rebuild it from {BACKUP_PATH}.")
        print(f"{total} chunks are backed up there and will be re-embedded.")
        if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            logging.info("Aborted. The backup is kept.")
            return 1

    archived = f"{chroma_dir}.old-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    shutil.move(chroma_dir, archived)
    logging.info(f"Old store moved to {archived}")

    try:
        n = import_corpus()
        logging.info(f"Re-embedded {n} chunk(s).")
        verify(chroma_dir)
        logging.info(f"Done. Delete {archived} once you are satisfied.")
        return 0
    except Exception as e:
        logging.error(f"Migration failed: {e}")
        logging.error(f"Restore with:  rmdir /s {chroma_dir}  &&  ren {archived} "
                      f"{os.path.basename(chroma_dir)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
