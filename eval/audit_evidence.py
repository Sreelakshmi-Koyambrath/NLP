"""
audit_evidence.py - Is each query's evidence actually present in the index?

For every evidence group: count the chunks that contain one of its phrases (and
match its 'doc' filter). 0 chunks -> the phrase is wrong or text extraction broke it.

Run:  python eval/audit_evidence.py eval/queries_test.jsonl
"""

import re
import sys

sys.path.insert(0, "src")
from check_queries import load_queries, chunk_matches  # noqa: E402
from store import connect, load_chunks  # noqa: E402

chunks = load_chunks(connect())
bad = 0
for q in load_queries([a for a in sys.argv[1:] if not a.startswith("--")]):
    if not q["groups"]:
        print(f"{q['id']:4s} (no evidence needed: {q.get('type')})")
        continue
    for i, g in enumerate(q["groups"]):
        hits = [c for c in chunks if chunk_matches(c, g)]
        docs = sorted({c["doc"] for c in hits})
        status = "OK     " if hits else "MISSING"
        bad += not hits
        print(f"{q['id']:4s} g{i + 1} {status} {len(hits):3d} chunks {docs[:3]}  {g['any'][0][:45]!r}")
        if not hits:
            head = " ".join(re.sub(r"\s+", " ", g["any"][0]).lower().split()[:4])
            near = [(c["doc"], c["page"]) for c in chunks if head in re.sub(r"\s+", " ", c["text"]).lower()][:3]
            print(f"        first 4 words {head!r} found in: {near}")
print(f"\n{bad} evidence groups missing")
