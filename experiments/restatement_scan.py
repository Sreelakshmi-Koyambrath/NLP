"""
restatement_scan.py - Part E, real evidence conflicts: which facts did a company report
DIFFERENTLY in a later filing?

Uses the raw XBRL CSVs (every filing, before our de-duplication). For each fact filed in
two or more 10-Ks, the scope gate confirms it is the same fact, then the number rule
compares first vs last filing. No model involved; the filings are the ground truth.

Run:  python experiments/restatement_scan.py
Output: experiments/results/restatements.csv (every multi-filing fact)
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from evidence import restatement_scan  # noqa: E402

frames = [pd.read_csv(p) for p in sorted(Path("data/raw/csv").glob("*.csv"))]
scan = restatement_scan(pd.concat(frames, ignore_index=True))
Path("experiments/results").mkdir(parents=True, exist_ok=True)
scan.to_csv("experiments/results/restatements.csv", index=False)

print(f"facts reported in >= 2 filings: {len(scan)}")
print(scan.verdict.value_counts().to_string())
print("\nby company:")
print(scan.groupby("company").verdict.value_counts().unstack(fill_value=0).to_string())
conf = scan[scan.verdict == "conflict"].copy()
conf["abs"] = conf.change_pct.abs()
print("\nconflicts by metric (after the stock-split check):")
print(conf.metric.value_counts().to_string() if len(conf) else "  none")
print(f"\nall remaining conflicts, newest period first ({len(conf)} total):")
for r in conf.sort_values("period_end", ascending=False).itertuples():
    print(f"  {r.company} {r.metric[:22]:22s} period end {r.period_end}: "
          f"{r.first_value:,.2f} (filed {r.first_filed}) -> {r.last_value:,.2f} (filed {r.last_filed})  {r.change_pct:+.2f}%")
recent = conf[conf.period_end >= "2022-01-01"]
print(f"\nconflicts for periods ending 2022 or later (the years our 10-K documents cover): {len(recent)}")
sp = scan[scan.verdict == "split_adjusted"]
print(f"\nexplained as stock splits: {len(sp)}  (companies: {sorted(sp.company.unique())})")
