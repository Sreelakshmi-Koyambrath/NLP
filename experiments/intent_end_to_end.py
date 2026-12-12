"""
intent_end_to_end.py - Does a better route classifier give better RETRIEVAL?

Classifier accuracy is only a proxy. What matters is whether the right chunks are found.
This plugs each router into the full pipeline and runs the DEV questions:
  rule      the keyword router in retrieve.py
  tfidf     TF-IDF + LogReg route classifier
  distilbert fine-tuned DistilBERT route classifier
Only the route decision changes; everything else is identical.

Decision rule, fixed BEFORE running: switch away from the rule router only if a
classifier gets a strictly higher MRR@10 on dev. Otherwise keep the rule router
(it is explainable and needs no model).

Needs the models saved by experiments/intent_experiment.py (run that first).
Run:  python experiments/intent_end_to_end.py
"""

import pickle
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import load_queries, score  # noqa: E402
from retrieve import Retriever, parse_query  # noqa: E402

DEV = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
       "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
LABELS = ["numeric", "relationship", "semantic"]

tfidf, logreg = pickle.load(open("models/intent_tfidf.pkl", "rb"))
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("models/intent_distilbert")
bert = AutoModelForSequenceClassification.from_pretrained("models/intent_distilbert").to(device).eval()


def route_tfidf(q):
    return logreg.predict(tfidf.transform([q]))[0]


def route_bert(q):
    enc = {k: v.to(device) for k, v in tok([q], return_tensors="pt", truncation=True, max_length=48).items()}
    with torch.no_grad():
        return LABELS[bert(**enc).logits.argmax(-1).item()]


R = Retriever()
rule_route = R.route                      # keep the original method
queries = [q for q in load_queries(DEV) if q["groups"]]
rows, route_of = [], {}
for name, fn in [("rule", None), ("tfidf", route_tfidf), ("distilbert", route_bert)]:
    if fn is None:
        R.route = rule_route
    else:
        R.route = lambda q, fn=fn: (fn(q), parse_query(q), f"classifier route")
    res, routes = [], {}
    for q in queries:
        out = R.search(q["question"], k=10, method="auto")
        first, found = score(out["hits"], q["groups"])
        res.append((first, found, len(q["groups"])))
        routes[q["id"]] = (out["route"], first)
    n = len(queries)
    route_of[name] = routes
    rows.append({"router": name, "Hit@1": round(sum(1 for f, _, _ in res if f == 1) / n, 3),
                 "Hit@5": round(sum(1 for f, _, _ in res if f and f <= 5) / n, 3),
                 "MRR@10": round(sum(1 / f for f, _, _ in res if f) / n, 3),
                 "Recall@10": round(sum(fd / t for _, fd, t in res) / n, 3)})
df = pd.DataFrame(rows)
print(df.to_string(index=False))

print("\nquestions where a classifier chose a different route than the rule router:")
for qid, (rr, rf) in route_of["rule"].items():
    for name in ("tfidf", "distilbert"):
        cr, cf = route_of[name][qid]
        if cr != rr:
            print(f"  {qid}: rule={rr} (rank {rf or '-'})  {name}={cr} (rank {cf or '-'})")

Path("experiments/results").mkdir(parents=True, exist_ok=True)
df.to_csv("experiments/results/intent_end_to_end.csv", index=False)
best = df.sort_values(["MRR@10"], ascending=False).iloc[0]
rule = df[df.router == "rule"].iloc[0]
print("\nrule:", "SWITCH to " + best["router"] if best["MRR@10"] > rule["MRR@10"] else "KEEP the rule router",
      f"(rule MRR {rule['MRR@10']}, best {best['router']} {best['MRR@10']})")
