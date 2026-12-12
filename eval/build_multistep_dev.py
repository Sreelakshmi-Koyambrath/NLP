"""
build_multistep_dev.py - DEV questions for part D (multi-step retrieval).

Every question needs SEVERAL facts, then a calculation. Answers are computed from the
cleaned XBRL data (same cleaning as the pipeline), so they are exact. Each required fact
is one evidence group; the question is fully answered only if ALL groups are retrieved.

Kinds:
  growth   one company, one metric, two years      -> % change
  compare  two companies, one metric, one year     -> which is larger, by how much
  ratio    one company, two metrics, one year      -> metric1 as % of metric2
  argmax5  all five companies, one metric, one year-> which is highest
  latest   two companies, "most recent fiscal year" -> must first find each latest year

These are DEV questions: the decomposer may be tuned on them. The held-out test questions
(m01-m06 etc. in eval/queries_test.jsonl) are run once at the end.
Honest limit: the wording below is ours (2 phrasings per kind), so the dev score is optimistic.

Run:  python eval/build_multistep_dev.py  -> eval/queries_multistep_dev.jsonl
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from loaders import clean_facts  # noqa: E402

TAGS = {"revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"],
        "net_income": ["NetIncomeLoss"], "operating_income": ["OperatingIncomeLoss"],
        "rnd": ["ResearchAndDevelopmentExpense"]}
WORDS = {"revenue": "revenue", "net_income": "net income", "operating_income": "operating income",
         "rnd": "research and development expense"}
NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "TSLA": "Tesla", "AMZN": "Amazon"}
ALL = list(NAMES)

_cache = {}


def facts(tk):
    if tk not in _cache:
        p = Path(f"data/raw/csv/{tk}_financials.csv")
        _cache[tk] = clean_facts(pd.read_csv(p)) if p.exists() else None
    return _cache[tk]


def get(tk, metric, fy):
    df = facts(tk)
    if df is None:
        return None
    for tag in TAGS[metric]:
        r = df[(df["metric"] == tag) & (df["fiscal_year"] == fy) & df["period_start"].notna()]
        if len(r):
            return float(r.iloc[0]["value"])
    return None


def latest_year(tk, metric):
    df = facts(tk)
    yrs = [int(y) for tag in TAGS[metric]
           for y in df[(df["metric"] == tag) & df["period_start"].notna()]["fiscal_year"]]
    return max(yrs) if yrs else None


def group(v):
    return {"any": [f"{v:,.2f}"]}


def m(v):
    return f"{v / 1e6:,.0f}"


SPEC = []
for i, (tk, met, y1, y2) in enumerate([("AAPL", "net_income", 2024, 2025), ("MSFT", "revenue", 2025, 2026),
                                       ("NVDA", "rnd", 2025, 2026), ("TSLA", "revenue", 2023, 2024),
                                       ("AMZN", "operating_income", 2024, 2025)]):
    q = (f"By what percentage did {NAMES[tk]}'s {WORDS[met]} change from fiscal {y1} to fiscal {y2}?" if i % 2 == 0
         else f"How much did {NAMES[tk]}'s {WORDS[met]} grow between {y1} and {y2}, in percent?")
    SPEC.append(("growth", q, dict(tk=tk, met=met, y1=y1, y2=y2)))
for i, (a, b, met, y) in enumerate([("AAPL", "MSFT", "net_income", 2025), ("NVDA", "AAPL", "revenue", 2025),
                                    ("TSLA", "AMZN", "net_income", 2024), ("MSFT", "NVDA", "operating_income", 2025),
                                    ("MSFT", "NVDA", "rnd", 2025)]):
    q = (f"Which company had higher {WORDS[met]} in fiscal {y}, {NAMES[a]} or {NAMES[b]}?" if i % 2 == 0
         else f"Compare {NAMES[a]} and {NAMES[b]}: who reported more {WORDS[met]} in {y}, and by how much?")
    SPEC.append(("compare", q, dict(a=a, b=b, met=met, y=y)))
for i, (tk, y) in enumerate([("AAPL", 2025), ("MSFT", 2025), ("NVDA", 2026)]):
    q = (f"What was {NAMES[tk]}'s research and development expense as a percentage of its revenue in fiscal {y}?"
         if i % 2 == 0 else f"What is the ratio of {NAMES[tk]}'s R&D spending to its revenue for {y}, in percent?")
    SPEC.append(("ratio", q, dict(tk=tk, met1="rnd", met2="revenue", y=y)))
for met, y in [("net_income", 2025), ("revenue", 2024), ("operating_income", 2025)]:
    SPEC.append(("argmax5", f"Which of the five companies had the highest {WORDS[met]} in fiscal {y}?",
                 dict(met=met, y=y)))
for i, (a, b, met) in enumerate([("MSFT", "AAPL", "rnd"), ("NVDA", "TSLA", "net_income"), ("AAPL", "NVDA", "revenue")]):
    q = (f"Which company reported the higher {WORDS[met]} in its most recent fiscal year, {NAMES[a]} or {NAMES[b]}?"
         if i % 2 == 0 else f"Comparing latest fiscal years, did {NAMES[a]} or {NAMES[b]} report more {WORDS[met]}?")
    SPEC.append(("latest", q, dict(a=a, b=b, met=met)))

out, missing = [], []
for n, (kind, question, p) in enumerate(SPEC, 1):
    qid, g, ans, plan = f"d{n:02d}", [], None, None
    if kind == "growth":
        v1, v2 = get(p["tk"], p["met"], p["y1"]), get(p["tk"], p["met"], p["y2"])
        if None in (v1, v2):
            missing.append(qid); continue
        pct = (v2 - v1) / abs(v1) * 100
        ans, g = {"value": round(pct, 2), "unit": "percent"}, [group(v1), group(v2)]
        text = f"{pct:+.2f}% ({m(v1)} -> {m(v2)} million USD)"
    elif kind == "compare":
        va, vb = get(p["a"], p["met"], p["y"]), get(p["b"], p["met"], p["y"])
        if None in (va, vb):
            missing.append(qid); continue
        win = p["a"] if va > vb else p["b"]
        ans, g = {"winner": win, "difference_million": round(abs(va - vb) / 1e6)}, [group(va), group(vb)]
        text = f"{NAMES[win]} ({m(va)} vs {m(vb)} million; difference {m(abs(va - vb))} million USD)"
    elif kind == "ratio":
        v1, v2 = get(p["tk"], p["met1"], p["y"]), get(p["tk"], p["met2"], p["y"])
        if None in (v1, v2):
            missing.append(qid); continue
        pct = v1 / v2 * 100
        ans, g = {"value": round(pct, 2), "unit": "percent"}, [group(v1), group(v2)]
        text = f"{pct:.2f}% ({m(v1)} / {m(v2)} million USD)"
    elif kind == "argmax5":
        vals = {tk: get(tk, p["met"], p["y"]) for tk in ALL}
        if None in vals.values():
            missing.append(qid); continue
        win = max(vals, key=vals.get)
        ans, g = {"winner": win}, [group(v) for v in vals.values()]
        text = f"{NAMES[win]} ({m(vals[win])} million USD); all five: " + ", ".join(f"{t} {m(v)}" for t, v in vals.items())
    else:  # latest
        ya, yb = latest_year(p["a"], p["met"]), latest_year(p["b"], p["met"])
        va, vb = get(p["a"], p["met"], ya), get(p["b"], p["met"], yb)
        if None in (va, vb):
            missing.append(qid); continue
        win = p["a"] if va > vb else p["b"]
        ans, g = {"winner": win, "years": {p["a"]: ya, p["b"]: yb}}, [group(va), group(vb)]
        text = f"{NAMES[win]} ({p['a']} FY{ya}: {m(va)}, {p['b']} FY{yb}: {m(vb)} million USD)"
    out.append({"id": qid, "split": "dev", "type": "multistep", "kind": kind, "question": question,
                "answer": text, "expected": ans, "groups": g, "sources": ["XBRL financials CSV"],
                "meta": p, "verified": False,
                "notes": "Computed from cleaned XBRL data; spot-check 2-3 against the 10-K."})

Path("eval/queries_multistep_dev.jsonl").write_text("\n".join(json.dumps(q) for q in out) + "\n", encoding="utf8")
for q in out:
    print(f"{q['id']} [{q['kind']:7s}] {q['question'][:70]:70s} -> {q['answer'][:60]}")
print(f"\nwrote {len(out)} questions" + (f"; MISSING facts for {missing}" if missing else ""))
