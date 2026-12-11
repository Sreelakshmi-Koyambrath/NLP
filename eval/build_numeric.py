"""
build_numeric.py - Eval batch 1: numeric questions with answers taken from
SEC XBRL facts (official, machine-readable values filed with the 10-K).

For each question spec, the answer is looked up in data/raw/csv/{TICKER}_financials.csv
after the same cleaning the pipeline uses (annual periods, latest filing,
fiscal year = period end year). Evidence strings = the number as written in the
fact sentence AND in the 10-K tables (in millions), so retrieval can be judged
on either source.

YOU still spot-check a few answers in the 10-K itself before marking them verified.

Run:  python eval/build_numeric.py   ->  eval/queries_numeric.jsonl
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from loaders import clean_facts  # noqa: E402

# Some companies tag revenue under a different XBRL name: try in this order.
METRICS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "rnd": ["ResearchAndDevelopmentExpense"],
    "eps": ["EarningsPerShareDiluted"],
    "assets": ["Assets"],
}

# (id, ticker, metric, fiscal_year, question)  - wording is varied on purpose:
# some questions avoid the router's metric words (tests the rule router).
SPECS = [
    ("n01", "AAPL", "net_income", 2025, "What was Apple's net income in fiscal year 2025?"),
    ("n02", "AAPL", "revenue", 2024, "What were Apple's total net sales in fiscal 2024?"),
    ("n03", "MSFT", "revenue", 2026, "How much revenue did Microsoft report for fiscal year 2026?"),
    ("n04", "MSFT", "rnd", 2025, "How much did Microsoft spend on research and development in fiscal 2025?"),
    ("n05", "NVDA", "revenue", 2026, "What was NVIDIA's revenue in fiscal year 2026?"),
    ("n06", "NVDA", "net_income", 2025, "How much profit did NVIDIA make in fiscal 2025?"),
    ("n07", "TSLA", "revenue", 2024, "What were Tesla's total revenues in 2024?"),
    ("n08", "TSLA", "net_income", 2023, "What was Tesla's net income in 2023?"),
    ("n09", "AMZN", "operating_income", 2025, "How much did Amazon earn from its operations in 2025?"),
    ("n10", "AMZN", "net_income", 2024, "What was Amazon's net income for 2024?"),
    ("n11", "AAPL", "eps", 2026, "What were Apple's diluted earnings per share in fiscal 2026?"),
    ("n12", "NVDA", "assets", 2026, "What were NVIDIA's total assets at the end of fiscal 2026?"),
]


# Checked by hand against the 10-K HTML (Ctrl+F), 11 Dec 2026.
VERIFIED = {"n01": "Checked in AAPL_10K_FY2025.html: 112,010 (net income, 2025 column).",
            "n06": "Checked in NVDA_10K_FY2025.html: 72,880 (net income).",
            "n08": "Checked in TSLA_10K_FY2023.html: 14,997 (net income)."}


def lookup(ticker, metric, fy):
    path = Path(f"data/raw/csv/{ticker}_financials.csv")
    if not path.exists():
        return None
    df = clean_facts(pd.read_csv(path))
    for tag in METRICS[metric]:
        row = df[(df["metric"] == tag) & (df["fiscal_year"] == fy)]
        if len(row):
            return row.iloc[0]
    return None


def evidence_strings(value, metric):
    if metric == "eps":
        return [f"{value:,.2f}"]
    return [f"{value:,.2f}",                 # fact sentence: 112,010,000,000.00
            f"{value / 1e6:,.0f}"]           # 10-K table (in millions): 112,010


out, missing = [], []
for qid, tk, metric, fy, question in SPECS:
    r = lookup(tk, metric, fy)
    if r is None:
        missing.append((qid, tk, metric, fy))
        continue
    v = float(r["value"])
    # Millions, as printed in the 10-K tables: 14,997 not "15.00 billion" (rounding hid the exact figure).
    answer = (f"{v:,.2f} {r['unit']}" if metric == "eps"
              else f"{v / 1e6:,.0f} million {r['unit']}")
    out.append({
        "id": qid, "type": "numeric", "question": question, "answer": answer,
        "evidence": evidence_strings(v, metric),
        "sources": [f"{tk}_financials.csv", f"{tk}_10K_FY{fy}.html"],
        "meta": {"company": tk, "metric": r["metric"], "fiscal_year": fy,
                 "period": f"{r['period_start']} to {r['period_end']}"},
        "verified": qid in VERIFIED, "notes": VERIFIED.get(qid, ""),
    })

path = Path("eval/queries_numeric.jsonl")
path.write_text("\n".join(json.dumps(q) for q in out) + "\n", encoding="utf8")
for q in out:
    print(f"{q['id']}  {q['question'][:62]:62s} -> {q['answer']:>22s}  ({q['meta']['period']})")
print(f"\nwrote {len(out)} questions to {path}")
if missing:
    print("MISSING (no fact found, tell Claude):", missing)
