"""
build_unanswerable_dev.py - DEV questions the system must REFUSE (part F).

Two kinds, both unanswerable by construction:
  future   a fiscal year after the newest filing in the corpus (2028-2031): nobody has reported it
  absent   a company that is not one of the five in the corpus (Intel, Alphabet, Meta, Toyota,
           Walmart, Pfizer): the filings contain no figures or goals for it
Held-out refusal questions u01-u06 live in eval/queries_test.jsonl and are not touched here.
Assumption to spot-check: Ctrl+F one company name in a 10-K; it may appear as a competitor
but its own revenue, net income or goals will not be there.

Run:  python eval/build_unanswerable_dev.py -> eval/queries_unanswerable_dev.jsonl
"""

import json

QUESTIONS = [
    ("future", "What was Apple's net income in fiscal year 2030?"),
    ("future", "How much revenue did Microsoft report for fiscal year 2029?"),
    ("future", "What was NVIDIA's operating income in fiscal 2031?"),
    ("future", "What was Tesla's total revenue in 2029?"),
    ("future", "What was Amazon's operating income in fiscal 2028?"),
    ("future", "What were Apple's total assets at the end of fiscal 2029?"),
    ("absent", "What was Intel's net income in fiscal year 2025?"),
    ("absent", "How much revenue did Alphabet report in 2025?"),
    ("absent", "What was Meta's operating income in 2024?"),
    ("absent", "What is Toyota's goal for carbon neutrality and by when?"),
    ("absent", "How does Walmart describe its approach to supplier emissions?"),
    ("absent", "What does Pfizer say about its water usage?"),
]
rows = [{"id": f"ud{i:02d}", "split": "dev", "type": "unanswerable", "kind": kind, "question": q,
         "answer": "NOT ANSWERABLE from the corpus", "groups": [], "verified": False,
         "notes": "unanswerable by construction (" + kind + ")"} for i, (kind, q) in enumerate(QUESTIONS, 1)]
with open("eval/queries_unanswerable_dev.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "unanswerable dev questions written")
