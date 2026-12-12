"""
embedding_experiment.py - Part G: which embedding model for the dense retriever?

Three models, same chunks, same DEV questions, same company filter and fusion as the real system:
  bge-small-en-v1.5   384 dims, 512 tokens   (the current choice)
  all-MiniLM-L6-v2    384 dims, 256 tokens   (smaller context window: chunks will be cut)
  bge-base-en-v1.5    768 dims, 512 tokens   (about 3x the parameters)

For each model we report quality (dense alone, and fused with BM25 as in 'hybrid') AND cost
(build time, query latency, index size, peak GPU memory, truncated chunks).

Selection rule, fixed BEFORE looking at results:
  1. Rank by hybrid MRR@10 (the system always fuses dense with BM25).
  2. A larger model replaces the current one (bge-small) only if it is better by MORE than 0.02 MRR@10;
     smaller differences count as a tie and the cheaper model wins.
Caveat: only dev questions are used (they were also used to build the system), and ties within about
0.02 are inside the noise for this many questions. The held-out test is NOT used here.

Run:  python experiments/embedding_experiment.py
Output: experiments/results/embedding_results.csv  and  embedding_by_group.csv
The first run downloads the models (about 90 MB and 420 MB besides the one you already have).
"""

import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from bm25 import BM25  # noqa: E402
from check_queries import load_queries, score  # noqa: E402
from retrieve import RRF_K, parse_query, rrf  # noqa: E402

DEV_FILES = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
             "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
MODELS = [
    ("bge-small", "BAAI/bge-small-en-v1.5", BGE_PREFIX),
    ("minilm-l6", "sentence-transformers/all-MiniLM-L6-v2", ""),
    ("bge-base", "BAAI/bge-base-en-v1.5", BGE_PREFIX),
]
K = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MARGIN = 0.02

bm25 = BM25.load()
chunks = bm25.chunks                                   # exactly the chunks the system searches
texts = [c["text"] for c in chunks]
files = [f for f in DEV_FILES if Path(f).exists()]
queries = [q for q in load_queries(files) if q["groups"]]
print(f"{len(chunks)} chunks, {len(queries)} dev questions from {len(files)} files, device {DEVICE}")


def company_of(query):
    p = parse_query(query)
    return p["companies"][0] if len(p["companies"]) == 1 else None


def metrics(per_query):
    n = len(per_query)
    return {"Hit@1": sum(1 for f, _, _ in per_query if f == 1) / n,
            "Hit@5": sum(1 for f, _, _ in per_query if f and f <= 5) / n,
            "MRR@10": sum(1 / f for f, _, _ in per_query if f) / n,
            "Recall@10": sum(fd / t for _, fd, t in per_query) / n}


rows, group_rows = [], []
for tag, name, prefix in MODELS:
    print(f"\n== {tag} ({name})")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = SentenceTransformer(name, device=DEVICE)
    tok = model.tokenizer
    limit = model.max_seq_length
    lengths = [len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts]
    truncated = sum(n > limit for n in lengths) / len(lengths)

    t0 = time.perf_counter()
    vecs = model.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=False).astype("float32")
    build_s = time.perf_counter() - t0
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    def dense_search(query, k, company=None):
        q = model.encode([prefix + query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        n = min(index.ntotal, k * 30 if company else k)
        scores, ids = index.search(q, n)
        hits = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = chunks[i]
            if company and c["company"] != company:
                continue
            hits.append({**c, "score": float(s), "rank": len(hits) + 1})
            if len(hits) == k:
                break
        return hits

    dense_res, hybrid_res, latencies = [], [], []
    for qi, q in enumerate(queries):
        comp = company_of(q["question"])
        t1 = time.perf_counter()
        d = dense_search(q["question"], K * 10, comp)
        latencies.append((time.perf_counter() - t1) * 1000)
        b = bm25.search(q["question"], K * 10, comp)
        fused = rrf({"bm25": b, "dense": d}, k=K)
        dense_res.append((*score(d[:K], q["groups"]), len(q["groups"])))
        hybrid_res.append((*score(fused, q["groups"]), len(q["groups"])))
    md, mh = metrics(dense_res), metrics(hybrid_res)
    peak = torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else float("nan")
    rows.append({"model": tag, "dims": vecs.shape[1], "max_tokens": limit,
                 "truncated_chunks": round(truncated, 3), "build_s": round(build_s, 1),
                 "chunks_per_s": round(len(texts) / build_s), "query_ms_median": round(float(np.median(latencies)), 1),
                 "index_MB": round(vecs.nbytes / 1e6, 1), "peak_gpu_MB": round(peak),
                 **{f"dense_{k_}": round(v, 3) for k_, v in md.items()},
                 **{f"hybrid_{k_}": round(v, 3) for k_, v in mh.items()}})
    # per question-group breakdown (id prefix: n numeric, r relationship, s semantic, other)
    for g in sorted({q["id"][0] for q in queries}):
        idx = [i for i, q in enumerate(queries) if q["id"][0] == g]
        group_rows.append({"model": tag, "group": g, "n": len(idx),
                           "dense_MRR@10": round(metrics([dense_res[i] for i in idx])["MRR@10"], 3),
                           "hybrid_MRR@10": round(metrics([hybrid_res[i] for i in idx])["MRR@10"], 3)})
    del model, index, vecs
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("\n", df.T.to_string(header=False))
groups = pd.DataFrame(group_rows)
print("\nby question group (id prefix):\n", groups.pivot(index="group", columns="model",
                                                          values=["dense_MRR@10", "hybrid_MRR@10"]).to_string())
out = Path("experiments/results")
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "embedding_results.csv", index=False)
groups.to_csv(out / "embedding_by_group.csv", index=False)

base = df[df.model == "bge-small"].iloc[0]
better = df[(df.model != "bge-small") & (df["hybrid_MRR@10"] > base["hybrid_MRR@10"] + MARGIN)]
if better.empty:
    print(f"\nrule: no model beats bge-small by more than {MARGIN} hybrid MRR@10 -> keep bge-small")
else:
    best = better.sort_values("hybrid_MRR@10", ascending=False).iloc[0]
    print(f"\nrule: {best['model']} beats bge-small by {best['hybrid_MRR@10'] - base['hybrid_MRR@10']:.3f} -> switch")
