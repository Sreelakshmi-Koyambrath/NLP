"""
audit_evidence.py - Is each query's evidence actually present in the index?

For every query: count the chunks that contain an evidence string (whitespace and
case normalised, same rule as check_queries.py).
  0 chunks      -> the EVAL is wrong or the text extraction broke the phrase
                   (fix the evidence string, or note an extraction failure)
  >=1 chunks    -> the evidence exists; a retrieval miss is a real retrieval miss
Also prints the closest partial match for zero-chunk cases (first 4 words).

Run:  python eval/audit_evidence.py eval/queries_semantic.jsonl
"""

import json
import re
import sys

sys.path.insert(0, "src")
from store import connect, load_chunks  # noqa: E402


def norm(s):
    return re.sub(r"\s+", " ", s).lower()


chunks = load_chunks(connect())
texts = [(c, norm(c["text"])) for c in chunks]
for line in open(sys.argv[1], encoding="utf8"):
    if not line.strip():
        continue
    q = json.loads(line)
    found = [c for c, t in texts if any(norm(e) in t for e in q["evidence"])]
    docs = sorted({c["doc"] for c in found})
    status = "OK " if found else "MISSING"
    print(f"{q['id']:4s} {status} {len(found):3d} chunks  {docs[:3]}")
    if not found:
        for e in q["evidence"]:
            head = " ".join(norm(e).split()[:4])
            near = [(c["doc"], c["page"]) for c, t in texts if head in t][:3]
            print(f"      '{e[:50]}' | first 4 words '{head}' found in: {near}")
