"""
graph_weight_sweep.py - How much should the graph count in rank fusion?

On relationship routes the graph's result list is fused with BM25 and dense using a
weight (retrieve.py). 2.0 was a first guess. This runs the full 'auto' pipeline on the
DEV questions for several weights. Weight 0 = graph switched off.

Selection rule, fixed BEFORE looking at results: pick the weight with the best MRR@10;
on a tie take the smaller weight (simpler system).

Run:  python experiments/graph_weight_sweep.py
Output: experiments/results/graph_weight_sweep.csv
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import load_queries, score  # noqa: E402
from retrieve import Retriever  # noqa: E402

DEV = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
       "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
WEIGHTS = [0, 0.5, 1, 2, 3, 5]

R = Retriever()
queries = [q for q in load_queries(DEV) if q["groups"]]
rows = []
for w in WEIGHTS:
    R.graph_weight = w
    res, graph_qs = [], []
    for q in queries:
        out = R.search(q["question"], k=10, method="auto")
        first, found = score(out["hits"], q["groups"])
        res.append((first, found, len(q["groups"])))
        if out["route"] == "relationship":
            graph_qs.append((q["id"], first))
    n = len(queries)
    rows.append({"graph_weight": w, "Hit@1": round(sum(1 for f, _, _ in res if f == 1) / n, 3),
                 "Hit@5": round(sum(1 for f, _, _ in res if f and f <= 5) / n, 3),
                 "MRR@10": round(sum(1 / f for f, _, _ in res if f) / n, 3),
                 "Recall@10": round(sum(fd / t for _, fd, t in res) / n, 3),
                 "relationship_route": " ".join(f"{i}={f or '-'}" for i, f in graph_qs)})
df = pd.DataFrame(rows)
print(df.to_string(index=False))
out = Path("experiments/results/graph_weight_sweep.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
best = df.sort_values(["MRR@10", "graph_weight"], ascending=[False, True]).iloc[0]
print(f"\nrule picks graph_weight = {best['graph_weight']} (MRR@10 {best['MRR@10']})")
