"""
embedding_end_to_end.py - Part G, step 2: does the better embedding model help the REAL pipeline?

embedding_experiment.py compared the models with plain BM25 + dense fusion. The real system also uses
the router, the graph (relationship questions) and the asked-year-first rule. This runs the full
'auto' search on the DEV questions with bge-small (the current index) and with bge-base (built in memory,
nothing on disk changes).

Rule, fixed BEFORE running (a safety gate added after the first result said 'switch'):
  switch to bge-base only if end-to-end MRR@10 is higher by MORE than 0.02 AND Recall@10 is not lower.
  Otherwise keep bge-small. (Only the safe direction is allowed to override the first rule.)

Also reports the median time of one full search (warm, time.perf_counter). The latency column in
embedding_results.csv is NOT valid: the Windows clock was too coarse for millisecond timings.

Run:  python experiments/embedding_end_to_end.py
Output: experiments/results/embedding_end_to_end.csv
"""

import statistics
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import load_queries, score  # noqa: E402
from dense import DenseIndex  # noqa: E402
from retrieve import Retriever  # noqa: E402

DEV = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
       "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
queries = [q for q in load_queries([f for f in DEV if Path(f).exists()]) if q["groups"]]
R = Retriever()
small = R.dense
print(f"{len(queries)} dev questions. Building bge-base in memory (about a minute)...")
base = DenseIndex("BAAI/bge-base-en-v1.5").build(R.bm25.chunks)


def run(dense):
    R.dense = dense
    R.search(queries[0]["question"], k=10)                 # warm-up
    res, times = {}, []
    for q in queries:
        t = time.perf_counter()
        out = R.search(q["question"], k=10, method="auto")
        times.append((time.perf_counter() - t) * 1000)
        first, found = score(out["hits"], q["groups"])
        res[q["id"]] = (first, found, len(q["groups"]), out["route"])
    return res, statistics.median(times)


def summary(res, ms, label):
    n = len(res)
    v = list(res.values())
    return {"dense_model": label, "Hit@1": round(sum(1 for f, *_ in v if f == 1) / n, 3),
            "Hit@5": round(sum(1 for f, *_ in v if f and f <= 5) / n, 3),
            "MRR@10": round(sum(1 / f for f, *_ in v if f) / n, 3),
            "Recall@10": round(sum(fd / t for _, fd, t, _ in v) / n, 3),
            "search_ms_median": round(ms, 1)}


res_s, ms_s = run(small)
res_b, ms_b = run(base)
df = pd.DataFrame([summary(res_s, ms_s, "bge-small"), summary(res_b, ms_b, "bge-base")])
print("\n", df.to_string(index=False))

print("\nquestions whose first-hit rank changed (small -> base):")
for qid in res_s:
    a, b = res_s[qid][0], res_b[qid][0]
    if a != b:
        print(f"  {qid:5s} route={res_s[qid][3]:12s} {a or '-'} -> {b or '-'}")
print("by route (MRR@10):")
for route in sorted({r[3] for r in res_s.values()}):
    ids = [i for i, r in res_s.items() if r[3] == route]
    f = lambda res: sum(1 / res[i][0] for i in ids if res[i][0]) / len(ids)
    print(f"  {route:12s} n={len(ids):2d}  small {f(res_s):.3f}  base {f(res_b):.3f}")

Path("experiments/results").mkdir(parents=True, exist_ok=True)
df.to_csv("experiments/results/embedding_end_to_end.csv", index=False)
s, b = df.iloc[0], df.iloc[1]
if b["MRR@10"] > s["MRR@10"] + 0.02 and b["Recall@10"] >= s["Recall@10"]:
    print("\nrule -> SWITCH to bge-base")
else:
    print("\nrule -> KEEP bge-small")
