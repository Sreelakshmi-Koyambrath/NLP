"""
make_intent_labels.py - Gold route labels for the 50 evaluation questions.

The intent classifier is TESTED on these real questions (never trained on them).
Labels = the route the question SHOULD take, decided by reading the question, NOT by
running the router or any model. n/r/s questions take the label of their file; the
mixed questions (m, t, u) are labelled below by hand.

Run:  python eval/make_intent_labels.py   -> eval/intent_labels.csv
THEN open the CSV and fix any label you disagree with BEFORE training anything.
Changing labels after seeing model results is not allowed.
"""

import csv
import glob
import json

PREFIX = {"n": "numeric", "r": "relationship", "s": "semantic"}
HAND = {  # question id -> label (a judgment call; see 'note')
    "m01": "numeric", "m02": "numeric", "m03": "numeric", "m04": "semantic", "m05": "numeric",
    "m06": "numeric", "t01": "semantic", "t02": "numeric", "t03": "semantic", "t04": "semantic",
    "t05": "numeric", "t06": "semantic", "t07": "semantic", "t08": "relationship",
    "u01": "numeric", "u02": "numeric", "u03": "semantic", "u04": "semantic", "u05": "semantic",
    "u06": "numeric",
}
HARD = {"t05": "compares a number across two filings", "t08": "asks about named manufacturers in two documents",
        "u06": "revenue wording but the company is not in the corpus", "m04": "compares two goals in text"}

rows = []
for f in sorted(glob.glob("eval/queries_*.jsonl")):
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        qid = d["id"]
        label = HAND.get(qid) or PREFIX.get(qid[0])
        if label is None:
            raise SystemExit(f"no label rule for {qid}")
        rows.append({"id": qid, "question": d["question"], "label": label, "note": HARD.get(qid, "")})

with open("eval/intent_labels.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["id", "question", "label", "note"])
    w.writeheader()
    w.writerows(rows)

from collections import Counter
print(len(rows), "questions", dict(Counter(r["label"] for r in rows)))
