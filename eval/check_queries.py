"""
check_queries.py - Retrieval evaluation harness.

A query has 'groups': each group is one piece of required evidence
  {"any": [phrases], "doc": "substring of the document name" (optional)}
A group is FOUND if some retrieved chunk contains one of its phrases
(whitespace/case normalised) and, if given, comes from a matching document.
(Older files with a plain 'evidence' list are read as one group.)

Metrics per method:
  Hit@1, Hit@5 : the first chunk matching ANY group is at rank 1 / within 5
  MRR@10       : mean 1/rank of that first match
  Recall@10    : share of groups found in the top 10  (multi-step questions need several)
  All@10       : share of queries with EVERY group found in the top 10
Unanswerable questions (no groups) are skipped here; they test the verifier (part F).

Run:  python eval/check_queries.py eval/queries_numeric.jsonl eval/queries_relationship.jsonl ...
      add --show to print misses, --evidence to print the text around each match.
"""

import json
import re
import sys

METHODS = ["bm25", "dense", "hybrid", "auto"]


def norm(s):
    return re.sub(r"\s+", " ", s).lower()


def load_queries(paths):
    out = []
    for p in paths:
        for line in open(p, encoding="utf8"):
            if not line.strip():
                continue
            q = json.loads(line)
            if "groups" not in q:
                q["groups"] = [{"any": q.get("evidence", [])}] if q.get("evidence") else []
            out.append(q)
    return out


def chunk_matches(hit, group):
    if group.get("doc") and group["doc"].lower() not in hit["doc"].lower():
        return False
    t = norm(hit["text"])
    return any(norm(p) in t for p in group["any"])


def score(hits, groups):
    """-> (rank of first chunk matching any group or None, number of groups found)"""
    first, found = None, 0
    for g in groups:
        ranks = [h["rank"] for h in hits if chunk_matches(h, g)]
        if ranks:
            found += 1
            first = min(first, min(ranks)) if first else min(ranks)
    return first, found


def evidence_snippet(hits, groups, width=200):
    for h in hits:
        for g in groups:
            if chunk_matches(h, g):
                t = norm(h["text"])
                for p in g["any"]:
                    i = t.find(norm(p))
                    if i >= 0:
                        return f"{h['doc']} p{h['page']}: ...{t[max(0, i - width):i + len(p) + width]}..."
    return None


def evaluate(paths, show=False, show_evidence=False, k=10):
    from retrieve import Retriever
    queries = [q for q in load_queries(paths) if q["groups"]]
    skipped = len(load_queries(paths)) - len(queries)
    R = Retriever()
    res = {m: [] for m in METHODS}
    for q in queries:
        line = f"{q['id']:4s}"
        for m in METHODS:
            out = R.search(q["question"], k=k, method=m)
            first, found = score(out["hits"], q["groups"])
            res[m].append((first, found, len(q["groups"])))
            line += f"  {m}={first if first else '-':>2}({found}/{len(q['groups'])})"
            if show and m == "auto" and (first is None or first > 5):
                line += f"\n      route={out['route']} | {out['reason']}"
                for h in out["hits"][:3]:
                    line += f"\n      #{h['rank']} {h['doc']}: {h['text'][:90]!r}"
        print(line + f"   {q['question'][:46]}")
        if show_evidence:
            out = R.search(q["question"], k=k, method="auto")
            print(f"      answer: {q['answer']}\n      evidence: {evidence_snippet(out['hits'], q['groups'])}\n")

    n = len(queries)
    print(f"\n{'method':8s} {'Hit@1':>6s} {'Hit@5':>6s} {'MRR@10':>7s} {'Rec@10':>7s} {'All@10':>7s}   (n={n}, skipped {skipped} unanswerable)")
    for m, rows in res.items():
        h1 = sum(1 for f, _, _ in rows if f == 1) / n
        h5 = sum(1 for f, _, _ in rows if f and f <= 5) / n
        mrr = sum(1 / f for f, _, _ in rows if f) / n
        rec = sum(fd / tot for _, fd, tot in rows) / n
        al = sum(1 for _, fd, tot in rows if fd == tot) / n
        print(f"{m:8s} {h1:6.2f} {h5:6.2f} {mrr:7.3f} {rec:7.2f} {al:7.2f}")


if __name__ == "__main__":
    sys.path.insert(0, "src")
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    evaluate(files, show="--show" in sys.argv, show_evidence="--evidence" in sys.argv)
