"""
heldout_run.py - Run the whole system ONCE on the held-out test questions and record every answer.

For each question in eval/queries_test.jsonl (19): pipeline.ask(question) with the default settings
(qwen2.5:7b, soft wording check). Written to experiments/results/heldout_answers.jsonl and
heldout_summary.csv, and printed.

Automatic aids (a human grade against the gold answer is still the real grade):
  auto_hit    any number in the gold answer appears in the system answer (0.5% tolerance, millions allowed)
  unanswerable questions: 'answered' = status is not 'refused'

Run it ONCE, after eval/heldout_predictions.md was written, with no code changes in between.
A crash on one question is recorded and does not stop the run.

Run:  python experiments/heldout_run.py
"""

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from pipeline import Pipeline  # noqa: E402

FILE = "eval/queries_test.jsonl"
OUT = Path("experiments/results")
OUT.mkdir(parents=True, exist_ok=True)
queries = [json.loads(l) for l in open(FILE, encoding="utf-8") if l.strip()]


def numbers(text):
    out = []
    for m in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            out.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def auto_hit(gold, answer):
    g = [x for x in numbers(gold) if x >= 10 and not 1990 <= x <= 2100]
    a = numbers(answer)
    if not g:
        return None
    return any(abs(x - y) <= 0.005 * y or abs(x - y * 1e6) <= 0.005 * y * 1e6 for y in g for x in a)


pipe = Pipeline()
rows, records = [], []
for q in queries:
    t = time.perf_counter()
    try:
        res = pipe.ask(q["question"])
        err = None
    except Exception as e:                                   # record and go on; this is not a tuning step
        res, err = None, f"{type(e).__name__}: {e}"
    secs = round(time.perf_counter() - t, 1)
    unans = q["type"] == "unanswerable"
    status = res["status"] if res else "error"
    ans = res["answer_text"] if res else ""
    row = {"id": q["id"], "type": q["type"], "status": status, "mode": res["mode"] if res else "",
           "route": res["route"] if res else "", "seconds": secs,
           "answered_but_should_not": (status not in ("refused", "error")) if unans else None,
           "auto_hit": None if unans else auto_hit(q["answer"], ans),
           "answer": ans.replace("\n", " ")[:400], "reasons": "; ".join(res["reasons"])[:200] if res else err}
    rows.append(row)
    records.append({"id": q["id"], "question": q["question"], "gold": q["answer"], "result": res, "error": err})
    print(f"{q['id']:4s} {status:11s} {row['mode']:11s} hit={row['auto_hit']!s:5s} {secs:5.1f}s  {row['answer'][:150]}")
    if row["reasons"]:
        print(f"       reasons: {row['reasons'][:150]}")

with open(OUT / "heldout_answers.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
df = pd.DataFrame(rows)
df.to_csv(OUT / "heldout_summary.csv", index=False)

un = df[df.type == "unanswerable"]
print(f"\nunanswerable: {int(un.answered_but_should_not.sum())} of {len(un)} answered when they should refuse")
ans = df[df.type != "unanswerable"]
print(f"answerable: {int((ans.status != 'refused').sum())} of {len(ans)} answered; auto_hit true for "
      f"{int(ans.auto_hit.fillna(False).sum())} (a hand grade against the gold answers is still needed)")
print("saved experiments/results/heldout_answers.jsonl and heldout_summary.csv")
