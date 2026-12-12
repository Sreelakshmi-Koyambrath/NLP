"""
diagnose_query.py - Compare retrieval methods on ONE dev question, side by side.

Prints the top 10 for each method with the document, page and a tick on chunks that
contain the evidence. Use it to see WHY a method misses, before changing anything.

Run:  python eval/diagnose_query.py s08
      python eval/diagnose_query.py r06 hybrid auto bm25
"""

import sys

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import chunk_matches, load_queries  # noqa: E402
from retrieve import Retriever  # noqa: E402

qid, methods = sys.argv[1], sys.argv[2:] or ["hybrid", "auto"]
files = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
         "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
q = next(x for x in load_queries(files) if x["id"] == qid)
R = Retriever()
print(f"{q['id']}: {q['question']}\n")
for m in methods:
    out = R.search(q["question"], k=10, method=m)
    print(f"--- {m}  route={out['route']}  ({out['reason']})")
    for h in out["hits"]:
        tick = "✓" if any(chunk_matches(h, g) for g in q["groups"]) else " "
        print(f" {tick} #{h['rank']:2d} {h['doc'][:34]:34s} p{h['page']:<3} {h.get('found_by', '')}  {h['text'][:60]!r}")
    print()
