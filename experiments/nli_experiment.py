"""
nli_experiment.py - Exam part C, task 2: can an NLI model check financial claims?

Test set: eval/nli_pairs.jsonl (premise = corpus sentence, hypothesis = claim, label by
construction). Seven pair types: see eval/make_nli_pairs.py.
Systems:
  nli_small   cross-encoder/nli-deberta-v3-small (our NLI model, no fine-tuning)
  nli_base    cross-encoder/nli-deberta-v3-base  (bigger; only with --base; part G size test)
  number_rule a simple rule that parses the number and compares it (baseline)
Nothing is tuned on this set: the models are used as downloaded.

Run:  python experiments/nli_experiment.py          (small model + rule)
      python experiments/nli_experiment.py --pairs eval/nli_text_pairs.jsonl --base   (real text sentences)
      python experiments/nli_experiment.py --base   (also the base model, ~700 MB download)
Output: experiments/results/nli_results.csv, nli_errors.csv
"""

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, "src")
from loaders import COMPANY_NAMES, METRIC_NAMES  # noqa: E402
from nli import NLI  # noqa: E402

LABELS = ["entailment", "contradiction", "neutral"]
PAIRS_FILE = sys.argv[sys.argv.index("--pairs") + 1] if "--pairs" in sys.argv else "eval/nli_pairs.jsonl"
TEXT = PAIRS_FILE != "eval/nli_pairs.jsonl"          # text-claim pairs: the number rule does not apply
SUFFIX = "_text" if TEXT else ""
pairs = [json.loads(l) for l in open(PAIRS_FILE, encoding="utf-8") if l.strip()]
gold = [p["label"] for p in pairs]
PAIRS = [(p["premise"], p["hypothesis"]) for p in pairs]


# ------------------------------------------------------------------ baseline rule
def facts_of(text):
    """company name, metric name, fiscal year, value in USD found in a sentence (or None)."""
    company = next((n for n in COMPANY_NAMES.values() if n in text), None)
    metric = next((m for m in sorted(METRIC_NAMES.values(), key=len, reverse=True) if m in text), None)
    year = re.search(r"fiscal(?: year)? (\d{4})", text)
    m = re.search(r"\$([\d,\.]+) (million|billion)", text)
    if m:
        value = float(m.group(1).replace(",", "")) * (1e6 if m.group(2) == "million" else 1e9)
    else:
        m = re.search(r"of ([\d,]+\.\d+) USD", text)
        value = float(m.group(1).replace(",", "")) if m else None
    return company, metric, year.group(1) if year else None, value


def number_rule(premise, hypothesis):
    pc, pm, py, pv = facts_of(premise)
    hc, hm, hy, hv = facts_of(hypothesis)
    if (pc, pm, py) != (hc, hm, hy) or pv is None or hv is None:
        return "neutral"                       # different company / metric / year -> says nothing
    return "entailment" if abs(pv - hv) / abs(pv) < 0.005 else "contradiction"


# ------------------------------------------------------------------ run
systems = {} if TEXT else {"number_rule": [number_rule(p, h) for p, h in PAIRS]}
timing = {} if TEXT else {"number_rule": 0.0}
names = {"nli_small": "cross-encoder/nli-deberta-v3-small"}
if "--base" in sys.argv:
    names["nli_base"] = "cross-encoder/nli-deberta-v3-base"
probs = {}
for key, model_name in names.items():
    t0 = time.time()
    model = NLI(model_name)
    out = model.predict(PAIRS)
    timing[key] = round(time.time() - t0, 1)
    systems[key] = [o["label"] for o in out]
    probs[key] = out
    print(f"{key}: label order {model.labels}")

rows = []
for system, pred in systems.items():
    df = pd.DataFrame({"type": [p["type"] for p in pairs], "ok": [a == b for a, b in zip(gold, pred)]})
    by_type = df.groupby("type")["ok"].mean().round(2)
    print(f"\n=== {system}: overall accuracy {df.ok.mean():.3f} (n={len(df)}), {timing[system]} s")
    print(by_type.to_string())
    cm = confusion_matrix(gold, pred, labels=LABELS)
    print(pd.DataFrame(cm, index=[f"true_{l[:5]}" for l in LABELS],
                       columns=[f"pred_{l[:5]}" for l in LABELS]).to_string())
    rows.append({"system": system, "overall": round(df.ok.mean(), 3), "seconds": timing[system],
                 **by_type.to_dict()})
res = pd.DataFrame(rows)
Path("experiments/results").mkdir(parents=True, exist_ok=True)
res.to_csv(f"experiments/results/nli_results{SUFFIX}.csv", index=False)
print("\n", res.to_string(index=False))

err = []
for key in probs:
    for p, pred, o in zip(pairs, systems[key], probs[key]):
        if pred != p["label"]:
            err.append({"system": key, "type": p["type"], "gold": p["label"], "pred": pred,
                        "p_pred": round(o["probs"][pred], 2), "premise": p["premise"],
                        "hypothesis": p["hypothesis"]})
pd.DataFrame(err).to_csv(f"experiments/results/nli_errors{SUFFIX}.csv", index=False)
print(f"\n{len(err)} model errors saved to experiments/results/nli_errors{SUFFIX}.csv")
