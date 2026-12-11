"""
check_bm25.py - Verify our from-scratch BM25 against the rank_bm25 library.

rank_bm25 uses a slightly different IDF formula, so we give it OUR idf values;
then the remaining formula (tf saturation + length normalisation) must match exactly.

Run:  pip install rank-bm25   then   python experiments/check_bm25.py
"""

import sys

from rank_bm25 import BM25Okapi

sys.path.insert(0, "src")
from bm25 import BM25, tokenize  # noqa: E402
from store import connect, load_chunks  # noqa: E402

chunks = load_chunks(connect())
ours = BM25().fit(chunks)
ref = BM25Okapi([tokenize(c["text"]) for c in chunks], k1=ours.k1, b=ours.b)
ref.idf = dict(ours.idf)

QUERIES = ["NVIDIA suppliers TSMC Samsung", "Apple net income fiscal 2025",
           "Tesla battery supply risk", "Microsoft carbon negative 2030",
           "Amazon AWS revenue growth"]
worst = 0.0
for q in QUERIES:
    s = ours.scores(q)
    r = ref.get_scores(tokenize(q))
    diff = max(abs(s.get(i, 0.0) - r[i]) for i in range(len(chunks)))
    worst = max(worst, diff)
    print(f"{q:40s} max |ours - rank_bm25| = {diff:.2e}")
print("PASS" if worst < 1e-9 else "FAIL", f"(worst {worst:.2e})")
