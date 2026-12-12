"""
faiss_experiment.py - Part G: exact search (IndexFlatIP) or approximate search (HNSW)?

Exact search compares the query with every chunk. HNSW walks a graph of neighbours: faster on big
collections, but it can miss the true nearest chunks and it needs more memory and build time.

Part 1 - REAL data (our 4,833 chunks): neighbour recall@10 of HNSW against exact search, search time,
         build time, index size, and dense-only MRR@10 on the dev questions.
Part 2 - SCALE test (synthetic): the real vectors are copied with small random noise up to 50k and 200k
         vectors, to see where HNSW starts to pay off. Noisy copies are NOT a real corpus (they form tight
         clusters), so read part 2 as a rough guide to the speed trend, not as a recall guarantee.

Rule, fixed BEFORE running: use HNSW only if, at neighbour recall@10 >= 0.99 on the real data, it is at
least 2x faster than exact search. Otherwise keep exact (simpler and always correct).
HNSW settings: M=32, efConstruction=100 (build) and efSearch in {16, 64, 128} (search).

Run:  python experiments/faiss_experiment.py
Output: experiments/results/faiss_results.csv
"""

import pickle
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import load_queries, score  # noqa: E402
from dense import DenseIndex  # noqa: E402

faiss.omp_set_num_threads(1)                    # one thread: timings are per query on a laptop, and comparable
rng = np.random.default_rng(0)
DEV = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
       "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
EF = [16, 64, 128]
M, EF_CONSTRUCTION, K = 32, 100, 10


def hnsw(vecs):
    idx = faiss.IndexHNSWFlat(vecs.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = EF_CONSTRUCTION
    t = time.perf_counter()
    idx.add(vecs)
    return idx, time.perf_counter() - t


def size_mb(idx):
    return len(faiss.serialize_index(idx)) / 1e6


def timed_search(idx, queries):
    times, ids = [], []
    for q in queries:
        t = time.perf_counter()
        _, i = idx.search(q[None, :], K)
        times.append((time.perf_counter() - t) * 1000)
        ids.append(set(i[0].tolist()))
    return float(np.median(times)), ids


def neighbour_recall(ids, truth):
    return float(np.mean([len(a & b) / K for a, b in zip(ids, truth)]))


def compare(vecs, queries, label, rows):
    exact = faiss.IndexFlatIP(vecs.shape[1])
    exact.add(vecs)
    ms_e, truth = timed_search(exact, queries)
    rows.append({"set": label, "n_vectors": len(vecs), "index": "exact", "efSearch": "", "build_s": 0.0,
                 "size_MB": round(size_mb(exact), 1), "search_ms_median": round(ms_e, 3), "neighbour_recall@10": 1.0})
    idx, build_s = hnsw(vecs)
    for ef in EF:
        idx.hnsw.efSearch = ef
        ms, ids = timed_search(idx, queries)
        rows.append({"set": label, "n_vectors": len(vecs), "index": "hnsw", "efSearch": ef,
                     "build_s": round(build_s, 1), "size_MB": round(size_mb(idx), 1),
                     "search_ms_median": round(ms, 3), "neighbour_recall@10": round(neighbour_recall(ids, truth), 3)})
    return exact, idx


# ---------------------------------------------------------------- part 1: real data
d = DenseIndex.load()
vecs = d.index.reconstruct_n(0, d.index.ntotal).astype("float32")
dev = [q for q in load_queries([f for f in DEV if Path(f).exists()]) if q["groups"]]
q_dev = d.encode([f"Represent this sentence for searching relevant passages: {q['question']}" for q in dev])
# plus 300 pseudo-questions: the first 20 words of random chunks (a harder, bigger query set)
picks = rng.choice(len(d.chunks), 300, replace=False)
q_extra = d.encode([" ".join(d.chunks[i]["text"].split()[:20]) for i in picks])
queries = np.vstack([q_dev, q_extra]).astype("float32")
print(f"real data: {len(vecs)} vectors, {len(queries)} queries ({len(dev)} dev questions + 300 chunk snippets)")

rows = []
exact, idx = compare(vecs, queries, "real", rows)

# dense-only MRR@10 on the dev questions, exact vs each efSearch (real search code, company filter and all)
def mrr(index):
    d.index = index
    res = [score(d.search(q["question"], 10), q["groups"]) for q in dev]
    return round(sum(1 / f for f, _ in res if f) / len(dev), 3)

mrr_exact = mrr(exact)
for r in rows:
    if r["set"] == "real" and r["index"] == "exact":
        r["dev_MRR@10"] = mrr_exact
for r in rows:
    if r["set"] == "real" and r["index"] == "hnsw":
        idx.hnsw.efSearch = r["efSearch"]
        r["dev_MRR@10"] = mrr(idx)

# ---------------------------------------------------------------- part 2: scale (synthetic)
for n in (50_000, 200_000):
    reps = -(-n // len(vecs))
    big = np.tile(vecs, (reps, 1))[:n] + rng.normal(0, 0.02, (n, vecs.shape[1])).astype("float32")
    big /= np.linalg.norm(big, axis=1, keepdims=True)
    compare(big.astype("float32"), queries[:100], f"synthetic {n // 1000}k", rows)
    print(f"done {n}")

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("\n", df.to_string(index=False))
Path("experiments/results").mkdir(parents=True, exist_ok=True)
df.to_csv("experiments/results/faiss_results.csv", index=False)

real = df[df.set == "real"]
t_exact = real[real["index"] == "exact"].search_ms_median.iloc[0]
ok = real[(real["index"] == "hnsw") & (real["neighbour_recall@10"] >= 0.99) & (real.search_ms_median * 2 <= t_exact)]
print("\nrule ->", "USE HNSW" if len(ok) else "KEEP exact search")
