"""
make_nli_pairs.py - Labelled premise/hypothesis pairs for testing NLI on financial facts.

Premise = a real sentence from our corpus (XBRL fact). Hypothesis = a claim about it.
The label comes from CONSTRUCTION (we know the true value), never from a model:

  entail_exact    same number, written in millions
  entail_rounded  same number, rounded to 3 significant figures in billions ("about $15.0 billion")
  contra_big      number changed by 10-40%
  contra_small    number changed by 2-5%  (hard)
  neutral_year    same company+metric, a DIFFERENT fiscal year with its real value (scope trap)
  neutral_metric  same company+year, a DIFFERENT metric with its real value
  neutral_company same metric+year, a DIFFERENT company with its real value

Fixed seed -> same file every run. Run:  python eval/make_nli_pairs.py -> eval/nli_pairs.jsonl
"""

import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from loaders import COMPANY_NAMES, METRIC_NAMES, clean_facts  # noqa: E402

random.seed(11)
N = 40

df = pd.concat([clean_facts(pd.read_csv(p)) for p in sorted(Path("data/raw/csv").glob("*.csv"))],
               ignore_index=True)
# money facts over a period (flows) only; skip per-share values and balance-sheet instants
df = df[df.metric.isin(METRIC_NAMES) & (df.unit == "USD") & df.period_start.notna() & (df.value.abs() >= 1e9)]
df = df.reset_index(drop=True)
facts = df.to_dict("records")


def sentence(r):
    name = COMPANY_NAMES.get(r["company"], r["company"])
    return (f"{name} ({r['company']}) reported {METRIC_NAMES[r['metric']]} of {r['value']:,.2f} {r['unit']} "
            f"in fiscal year {r['fiscal_year']} (period {r['period_start']} to {r['period_end']}), "
            f"source: form {r['form']}.")


def hyp(r, amount):
    name = COMPANY_NAMES.get(r["company"], r["company"])
    m, fy = METRIC_NAMES[r["metric"]], r["fiscal_year"]
    return random.choice([f"{name}'s {m} in fiscal year {fy} was {amount}.",
                          f"In fiscal {fy}, {name} reported {m} of {amount}.",
                          f"{name} had {m} of {amount} for fiscal year {fy}."])


def millions(v):
    return f"${v / 1e6:,.0f} million"


def rounded(v):
    return f"about ${v / 1e9:.3g} billion"


def is_rev(m):
    return "revenue" in METRIC_NAMES[m].lower()


rows = []


def add(kind, label, premise_fact, hypothesis):
    rows.append({"id": f"{kind}_{sum(r['type'] == kind for r in rows) + 1:02d}", "type": kind,
                 "label": label, "premise": sentence(premise_fact), "hypothesis": hypothesis})


for kind in ("entail_exact", "entail_rounded", "contra_big", "contra_small"):
    for r in random.sample(facts, min(N, len(facts))):
        v = r["value"]
        if kind == "entail_exact":
            add(kind, "entailment", r, hyp(r, millions(v)))
        elif kind == "entail_rounded":
            add(kind, "entailment", r, hyp(r, rounded(v)))
        else:
            lo, hi = (0.10, 0.40) if kind == "contra_big" else (0.02, 0.05)
            v2 = v * (1 + random.choice([-1, 1]) * random.uniform(lo, hi))
            add(kind, "contradiction", r, hyp(r, millions(v2)))

for kind in ("neutral_year", "neutral_metric", "neutral_company"):
    made, pool = 0, facts[:]
    random.shuffle(pool)
    for r in pool:
        if made >= N:
            break
        if kind == "neutral_year":
            sib = [s for s in facts if s["company"] == r["company"] and s["metric"] == r["metric"]
                   and s["fiscal_year"] != r["fiscal_year"]]
        elif kind == "neutral_metric":
            sib = [s for s in facts if s["company"] == r["company"] and s["fiscal_year"] == r["fiscal_year"]
                   and s["metric"] != r["metric"] and not (is_rev(s["metric"]) and is_rev(r["metric"]))
                   and abs(s["value"] - r["value"]) > 0.01 * abs(r["value"])]
        else:
            sib = [s for s in facts if s["company"] != r["company"] and s["metric"] == r["metric"]
                   and s["fiscal_year"] == r["fiscal_year"]]
        if sib:
            s = random.choice(sib)
            add(kind, "neutral", r, hyp(s, millions(s["value"])))
            made += 1

with open("eval/nli_pairs.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
from collections import Counter
print(len(rows), "pairs", dict(Counter(r["type"] for r in rows)))
for kind in ("entail_exact", "contra_small", "neutral_year"):
    r = next(x for x in rows if x["type"] == kind)
    print(f"\n[{kind}] {r['label']}\n  premise:    {r['premise']}\n  hypothesis: {r['hypothesis']}")
