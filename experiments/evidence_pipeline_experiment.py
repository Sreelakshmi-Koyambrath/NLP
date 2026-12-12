"""
evidence_pipeline_experiment.py - Part E: does gate + rule + NLI beat NLI alone?

Same 420 labelled pairs as part C:  eval/nli_pairs.jsonl (280 numeric-fact claims)
                                    eval/nli_text_pairs.jsonl (140 real sentences)
Systems:
  nli_small   NLI small alone, on every pair
  nli_base    NLI base alone (with --base)
  pipeline    src/evidence.py check_claim: numeric claims -> scope gate + number rule,
              text claims -> NLI small
Gold labels map: entailment=agree, contradiction=conflict, neutral=not_comparable.
Honest limit: the numeric pairs follow the template the parser was written for, so the
pipeline's numeric score is a ceiling, not a forecast for arbitrary wording.

Run:  python experiments/evidence_pipeline_experiment.py [--base]
Output: experiments/results/evidence_pipeline.csv
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from evidence import check_claim  # noqa: E402
from nli import NLI  # noqa: E402

TO_VERDICT = {"entailment": "agree", "contradiction": "conflict", "neutral": "not_comparable"}
pairs = []
for f, kind in (("eval/nli_pairs.jsonl", "numeric"), ("eval/nli_text_pairs.jsonl", "text")):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            p["kind"], p["gold"] = kind, TO_VERDICT[p["label"]]
            pairs.append(p)
PAIRS = [(p["premise"], p["hypothesis"]) for p in pairs]

small = NLI("cross-encoder/nli-deberta-v3-small")
preds = {"nli_small": [TO_VERDICT[o["label"]] for o in small.predict(PAIRS)]}
if "--base" in sys.argv:
    base = NLI("cross-encoder/nli-deberta-v3-base")
    preds["nli_base"] = [TO_VERDICT[o["label"]] for o in base.predict(PAIRS)]
preds["pipeline"] = [check_claim(a, b, small)["verdict"] for a, b in PAIRS]

rows = []
for name, pred in preds.items():
    df = pd.DataFrame({"type": [p["type"] for p in pairs], "kind": [p["kind"] for p in pairs],
                       "ok": [a == b["gold"] for a, b in zip(pred, pairs)]})
    row = {"system": name, "overall": round(df.ok.mean(), 3),
           "numeric_pairs": round(df[df.kind == "numeric"].ok.mean(), 3),
           "text_pairs": round(df[df.kind == "text"].ok.mean(), 3)}
    row.update(df.groupby("type").ok.mean().round(2).to_dict())
    rows.append(row)
res = pd.DataFrame(rows)
print(res.to_string(index=False))
Path("experiments/results").mkdir(parents=True, exist_ok=True)
res.to_csv("experiments/results/evidence_pipeline.csv", index=False)
