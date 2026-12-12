"""
chunk_size_experiment.py - Exam part G: effect of chunk size on retrieval.

For each chunk size the documents are re-read and re-chunked IN MEMORY (the database
is untouched), a BM25 index and a bge embedding index are built, and BM25, dense and
hybrid (RRF with a company filter) are scored on the DEV questions.

Not included: the graph retriever (its edges point to chunk ids of the main index) and
the router. So 'hybrid' here is BM25 + dense only: the effect of chunk size on text
retrieval, not the full system.

Fixed rule: overlap = 16% of the chunk size (40 of 250 words).
CSV facts are always one chunk each (chunk size does not apply to them).

Run:  python experiments/chunk_size_experiment.py            (about 5-10 minutes on a GPU)
Output: experiments/results/chunk_size_experiment.csv
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import XMLParsedAsHTMLWarning

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from bm25 import BM25  # noqa: E402
from check_queries import load_queries, score  # noqa: E402
from chunking import chunk_pages  # noqa: E402
from dense import QUERY_PREFIX, DenseIndex  # noqa: E402
from loaders import load_document  # noqa: E402
from retrieve import parse_query, rrf  # noqa: E402
from store import connect  # noqa: E402

SIZES = [100, 150, 250, 400]
DEV_FILES = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
             "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
K = 10
POOL = 50


def build_chunks(docs, size):
    chunks = []
    for d in docs:
        pages = load_document(d["path"])
        if d["format"] == "csv":
            pieces = [{"text": p["text"], "page": p["page"]} for p in pages]
        else:
            pieces = chunk_pages(pages, chunk_words=size, overlap_words=round(size * 0.16))
        for i, c in enumerate(pieces):
            chunks.append({"chunk_id": f"{d['name']}_{i}", "text": c["text"], "page": c["page"],
                           "doc": d["name"], "company": d["company"],
                           "fiscal_year": d["fiscal_year"], "doc_type": d["doc_type"]})
    return chunks


def ranked(items, scores, k, company, chunks):
    order = np.argsort(-scores)
    out = []
    for i in order:
        if company and chunks[i]["company"] != company:
            continue
        out.append({**chunks[i], "rank": len(out) + 1})
        if len(out) == k:
            break
    return out


def main():
    con = connect()
    docs = [dict(zip(["name", "path", "format", "company", "fiscal_year", "doc_type"], r))
            for r in con.execute("SELECT name, path, format, company, fiscal_year, doc_type "
                                 "FROM documents WHERE near_dup_of IS NULL")]
    queries = [q for q in load_queries(DEV_FILES) if q["groups"]]
    enc = DenseIndex()
    rows = []
    for size in SIZES:
        t0 = time.time()
        chunks = build_chunks(docs, size)
        bm = BM25().fit(chunks)
        vecs = enc.encode([c["text"] for c in chunks])
        res = {"bm25": [], "dense": [], "hybrid": []}
        for q in queries:
            p = parse_query(q["question"])
            company = p["companies"][0] if len(p["companies"]) == 1 else None
            bm_hits = bm.search(q["question"], POOL, company)
            qv = enc.encode([QUERY_PREFIX + q["question"]])[0]
            dn_hits = ranked(None, vecs @ qv, POOL, company, chunks)
            hy_hits = rrf({"bm25": bm_hits, "dense": dn_hits}, k=K)
            hy_hits = [{**h, "rank": i + 1} for i, h in enumerate(hy_hits)]
            for m, hits in (("bm25", bm_hits[:K]), ("dense", dn_hits[:K]), ("hybrid", hy_hits)):
                res[m].append(score(hits, q["groups"]) + (len(q["groups"]),))
        n = len(queries)
        for m, r in res.items():
            rows.append({
                "chunk_words": size, "method": m, "n_chunks": len(chunks), "n_queries": n,
                "Hit@1": round(sum(1 for f, _, _ in r if f == 1) / n, 3),
                "Hit@5": round(sum(1 for f, _, _ in r if f and f <= 5) / n, 3),
                "MRR@10": round(sum(1 / f for f, _, _ in r if f) / n, 3),
                "Recall@10": round(sum(fd / tot for _, fd, tot in r) / n, 3),
            })
        print(f"size {size}: {len(chunks)} chunks, {time.time() - t0:.0f}s")
    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))
    out = Path("experiments/results/chunk_size_experiment.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
