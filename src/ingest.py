"""
ingest.py - Run the document-processing pipeline (part A).

    python src/ingest.py                 # ingest everything in data/raw
    python src/ingest.py path/to/file    # ingest one new file (incremental)

Steps per file:
  hash -> skip if stored -> load -> chunk -> near-duplicate check ->
  classify -> entities + relations -> save
"""

import re
import sys
import time
import warnings
from pathlib import Path

from bs4 import XMLParsedAsHTMLWarning

from chunking import chunk_pages
from classify import classify_document
from dedup import NearDupIndex, make_minhash
from extract import extract
from loaders import LOADERS, load_document
from store import add_document, connect, doc_exists, file_hash

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

RAW = Path("data/raw")


def parse_filename(path):
    """'AAPL_10K_FY2025.html' -> company 'AAPL', fiscal_year '2025'."""
    name = Path(path).stem
    company = name.split("_")[0].upper()
    m = re.search(r"(20\d\d)", name)
    return company, (m.group(1) if m else None)


def ingest_file(con, dedup_index, path):
    path = Path(path)
    doc_id = file_hash(path)
    if doc_exists(con, doc_id):
        print(f"skip (already stored): {path.name}")
        return

    t0 = time.time()
    pages = load_document(path)
    chunks = chunk_pages(pages)
    for c in chunks:
        c["chunk_id"] = f"{doc_id[:12]}_{c['chunk_no']}"

    company, year = parse_filename(path)
    fmt = path.suffix.lower().lstrip(".")

    # Near-duplicate check against all documents already stored.
    full_text = "\n".join(p["text"] for p in pages)
    mh, n_shingles = make_minhash(full_text)
    dup_of, dup_score, closest, closest_score = dedup_index.check(mh, n_shingles)

    # Hybrid classification: structured files get a rule, the rest the NLI model.
    # (Zero-shot alone labelled all 5 CSVs as press releases: 21/26 correct.)
    if fmt == "csv":
        doc_type, type_score = "financial_data", 1.0
    else:
        doc_type, type_score = classify_document(chunks)

    # NER + relations (skip CSV: it is numbers we generated ourselves).
    entities, relations = ([], []) if fmt == "csv" else extract(chunks, company)

    meta = {
        "doc_id": doc_id, "name": path.name, "path": str(path), "format": fmt,
        "company": company, "fiscal_year": year, "doc_type": doc_type,
        "doc_type_score": type_score, "n_pages": len(pages),
        "near_dup_of": dup_of, "dup_score": dup_score if dup_of else None,
        "closest_doc": closest, "closest_score": closest_score,
    }
    add_document(con, meta, chunks, entities, relations)
    dedup_index.add(path.name, mh, n_shingles)

    dup_note = f" | NEAR-DUPLICATE of {dup_of} ({dup_score})" if dup_of else ""
    print(f"added {path.name}: {len(chunks)} chunks | type={doc_type} ({type_score}) | "
          f"closest={closest} ({closest_score}) | {len(entities)} ents, "
          f"{len(relations)} rels | {time.time() - t0:.1f}s{dup_note}")


def main():
    con = connect()
    dedup_index = NearDupIndex()
    targets = [Path(p) for p in sys.argv[1:]] or \
              sorted(p for p in RAW.rglob("*") if p.suffix.lower() in LOADERS)
    for path in targets:
        ingest_file(con, dedup_index, path)
    dedup_index.save()

    for table in ["documents", "chunks", "entities", "relations"]:
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table:10s}: {n}")


if __name__ == "__main__":
    main()
