"""
check_queries.py - Retrieval evaluation harness (used now to sanity-check the
eval set, later for the report's retrieval table).

A retrieved chunk counts as RELEVANT if it contains any of the query's
'evidence' strings (exact text match, whitespace-normalised).

Metrics per method, over all queries:
  Hit@1  : relevant chunk ranked first
  Hit@5  : a relevant chunk in the top 5   (= Recall@5 with one gold answer)
  MRR@10 : mean of 1/rank of the first relevant chunk (0 if not in top 10)

Run:  python eval/check_queries.py eval/queries_numeric.jsonl
      python eval/check_queries.py eval/queries_numeric.jsonl --show       (print misses)
      python eval/check_queries.py eval/queries_numeric.jsonl --evidence   (text around the
                                       evidence, to verify each answer)
"""

import json
import re
import sys

sys.path.insert(0, "src")
from retrieve import Retriever  # noqa: E402

METHODS = ["bm25", "dense", "hybrid", "auto"]


def norm(s):
    return re.sub(r"\s+", " ", s).lower()


def first_relevant(hits, evidence):
    ev = [norm(e) for e in evidence]
    for h in hits:
        if any(e in norm(h["text"]) for e in ev):
            return h["rank"]
    return None


def evidence_snippet(hits, evidence, width=220):
    """Text around the first evidence match: lets you VERIFY the answer quickly."""
    ev = [norm(e) for e in evidence]
    for h in hits:
        t = norm(h["text"])
        for e in ev:
            i = t.find(e)
            if i >= 0:
                return f"{h['doc']} p{h['page']}: ...{t[max(0, i - width):i + len(e) + width]}..."
    return None


def evaluate(path, show=False, k=10, show_evidence=False):
    queries = [json.loads(line) for line in open(path, encoding="utf8") if line.strip()]
    R = Retriever()
    per_method = {m: [] for m in METHODS}
    for q in queries:
        line = f"{q['id']:4s}"
        for m in METHODS:
            res = R.search(q["question"], k=k, method=m)
            rank = first_relevant(res["hits"], q["evidence"])
            per_method[m].append(rank)
            line += f"  {m}={rank if rank else '-':>2}"
            if show and m == "auto" and (rank is None or rank > 5):
                line += f"\n      route={res['route']} | {res['reason']}"
                for h in res["hits"][:3]:
                    line += f"\n      #{h['rank']} {h['doc']}: {h['text'][:90]!r}"
        print(line + f"   {q['question'][:50]}")
        if show_evidence:
            snip = evidence_snippet(R.search(q["question"], k=k, method="auto")["hits"], q["evidence"])
            print(f"      answer: {q['answer']}\n      evidence: {snip}\n")

    print(f"\n{'method':8s} {'Hit@1':>6s} {'Hit@5':>6s} {'MRR@10':>7s}   (n={len(queries)})")
    for m, ranks in per_method.items():
        n = len(ranks)
        h1 = sum(r == 1 for r in ranks if r) / n
        h5 = sum(r <= 5 for r in ranks if r) / n
        mrr = sum(1 / r for r in ranks if r) / n
        print(f"{m:8s} {h1:6.2f} {h5:6.2f} {mrr:7.3f}")


if __name__ == "__main__":
    evaluate(sys.argv[1], show="--show" in sys.argv, show_evidence="--evidence" in sys.argv)
