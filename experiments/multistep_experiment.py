"""
multistep_experiment.py - Part D: does decomposing a question into sub-queries help?

Compared on the multi-step questions:
  single_shot  one search for the whole question, top 10 chunks
  multi_step   decomposed (src/multistep.py): sub-queries, same total budget of 10 chunks
Measured:
  All@10      share of questions where EVERY needed fact is among the returned chunks
  Recall@10   share of needed facts found
  plan_ok     decomposer found the right operation AND the right (company, metric, year) facts
  answer_ok   the computed answer is right (percent: +-0.05 points; winner: same company;
              differences: within 0.5%)
Default file: the DEV set (we may tune on it). For the held-out test file see the end of the
project: python experiments/multistep_experiment.py eval/queries_test.jsonl  (run ONCE).
Test file ids m01..: those without computed 'expected' only get the retrieval metrics.

Run:  python experiments/multistep_experiment.py [file.jsonl] [--show]
Output: experiments/results/multistep_results.csv
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import load_queries, score  # noqa: E402
from multistep import MultiStep  # noqa: E402
from retrieve import Retriever  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else "eval/queries_multistep_dev.jsonl"
SHOW = "--show" in sys.argv
queries = [q for q in load_queries([path]) if q["groups"]]
R = Retriever()
MS = MultiStep(R)


def gold_facts(q):
    m, e = q.get("meta", {}), q.get("expected", {})
    k = q.get("kind")
    if k == "growth":
        return {(m["tk"], m["met"], str(m["y1"])), (m["tk"], m["met"], str(m["y2"]))}
    if k == "compare":
        return {(m["a"], m["met"], str(m["y"])), (m["b"], m["met"], str(m["y"]))}
    if k == "ratio":
        return {(m["tk"], m["met1"], str(m["y"])), (m["tk"], m["met2"], str(m["y"]))}
    if k == "argmax5":
        return {(c, m["met"], str(m["y"])) for c in ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]}
    if k == "latest":
        return {(m["a"], m["met"], str(e["years"][m["a"]])), (m["b"], m["met"], str(e["years"][m["b"]]))}
    return None


def answer_ok(pred, exp):
    if not pred or not exp:
        return False
    if "value" in exp:
        return abs(pred.get("value", 1e9) - exp["value"]) <= 0.05
    ok = pred.get("winner") == exp.get("winner")
    if "difference_million" in exp and "difference_million" in pred:
        ok = ok and abs(pred["difference_million"] - exp["difference_million"]) <= 0.005 * exp["difference_million"] + 1
    return ok


rows, shown = [], 0
for q in queries:
    n = len(q["groups"])
    base = R.search(q["question"], k=10, method="auto")["hits"]
    _, base_found = score(base, q["groups"])
    r = MS.answer(q["question"])
    _, ms_found = score(r["evidence"], q["groups"])
    gf = gold_facts(q)
    pf = {s["fact"] for s in r["steps"]}
    plan_ok = (gf is not None) and r["plan"]["kind"] == q.get("kind") and pf == {(c, m, str(y)) for c, m, y in gf}
    a_ok = answer_ok(r["answer"], q.get("expected")) if "expected" in q else None
    rows.append({"id": q["id"], "kind": q.get("kind", "?"), "n_facts": n,
                 "single_found": base_found, "multi_found": ms_found,
                 "single_all": base_found == n, "multi_all": ms_found == n,
                 "plan_ok": plan_ok if gf is not None else None, "answer_ok": a_ok})
    if SHOW and not (a_ok and plan_ok):
        print(f"\n{q['id']} {q['question']}\n  plan {r['plan']}\n  got  {r['answer']}  expected {q.get('expected')}")
        for s in r["steps"]:
            print("   ", s["sub_query"], "->", s["value"])

df = pd.DataFrame(rows)
tot = {"kind": "ALL", "n": len(df), "single_All@10": round(df.single_all.mean(), 2),
       "multi_All@10": round(df.multi_all.mean(), 2),
       "single_Recall@10": round((df.single_found / df.n_facts).mean(), 2),
       "multi_Recall@10": round((df.multi_found / df.n_facts).mean(), 2)}
if df.plan_ok.notna().any():
    tot["plan_ok"] = round(df.plan_ok.dropna().astype(float).mean(), 2)
if df.answer_ok.notna().any():
    tot["answer_ok"] = round(df.answer_ok.dropna().astype(float).mean(), 2)
by = []
for kind, g in df.groupby("kind"):
    d = {"kind": kind, "n": len(g), "single_All@10": round(g.single_all.mean(), 2),
         "multi_All@10": round(g.multi_all.mean(), 2),
         "single_Recall@10": round((g.single_found / g.n_facts).mean(), 2),
         "multi_Recall@10": round((g.multi_found / g.n_facts).mean(), 2)}
    if g.plan_ok.notna().any():
        d["plan_ok"] = round(g.plan_ok.dropna().astype(float).mean(), 2)
    if g.answer_ok.notna().any():
        d["answer_ok"] = round(g.answer_ok.dropna().astype(float).mean(), 2)
    by.append(d)
res = pd.DataFrame(by + [tot])
print(res.to_string(index=False))
Path("experiments/results").mkdir(parents=True, exist_ok=True)
res.to_csv("experiments/results/multistep_results.csv", index=False)
