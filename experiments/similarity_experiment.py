"""
similarity_experiment.py - Exam part C, task 3: semantic similarity.

Two tests, three systems (TF-IDF cosine baseline, bge-small = our embedding model,
all-MiniLM-L6-v2 = another small model; --base adds bge-base for the size test).

Test 1  STS-B (public benchmark, test split, 1,379 sentence pairs with human scores 0-5).
        Metric: Spearman correlation between model similarity and human score.
        Question: is our model a good general similarity model?
Test 2  Our financial pairs (eval/nli_pairs.jsonl; labels by construction).
        a) 'same scope' AUC: pairs about the same company+metric+year (entail + contra)
           vs pairs about something else (neutral). Can similarity tell comparable from not?
        b) 'same value' AUC: entailment vs contradiction (same fact, right or wrong number).
        Can similarity tell a true claim from a false one?
        AUC 1.0 = perfect, 0.5 = coin flip.
Nothing is trained or tuned. TF-IDF is fitted on the test sentences themselves (no labels).

Run:  pip install datasets          (once, for STS-B)
      python experiments/similarity_experiment.py [--base]
Output: experiments/results/similarity_results.csv, similarity_by_type.csv
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

MODELS = {"bge_small": "BAAI/bge-small-en-v1.5", "minilm": "sentence-transformers/all-MiniLM-L6-v2"}
if "--base" in sys.argv:
    MODELS["bge_base"] = "BAAI/bge-base-en-v1.5"


def load_stsb():
    try:
        from datasets import load_dataset
        ds = load_dataset("sentence-transformers/stsb", split="test")
        return list(ds["sentence1"]), list(ds["sentence2"]), list(ds["score"])
    except Exception as e:                                   # keep going without STS-B
        print("STS-B not available -> run: pip install datasets   |", repr(e)[:120])
        return None


def tfidf_sims(a, b):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(a + b)
    return np.asarray(v.transform(a).multiply(v.transform(b)).sum(axis=1)).ravel()  # rows L2-normalised


def model_sims(model, a, b):
    ea = model.encode(a, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    eb = model.encode(b, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return (ea * eb).sum(axis=1)


stsb = load_stsb()
pairs = [json.loads(l) for l in open("eval/nli_pairs.jsonl", encoding="utf-8") if l.strip()]
P, H = [p["premise"] for p in pairs], [p["hypothesis"] for p in pairs]
types = np.array([p["type"] for p in pairs])
labels = np.array([p["label"] for p in pairs])
scope = (labels != "neutral").astype(int)                    # 1 = same company+metric+year
non_neutral = labels != "neutral"
value = (labels[non_neutral] == "entailment").astype(int)    # 1 = number is right

rows, by_type = [], {}


def evaluate(name, sim_fn, seconds_fn):
    row = {"system": name}
    t0 = time.time()
    if stsb:
        row["STSB_spearman"] = round(spearmanr(sim_fn(stsb[0], stsb[1]), stsb[2])[0], 3)
    sims = sim_fn(P, H)
    row["encode_seconds"] = round(time.time() - t0, 1)
    row["AUC_same_scope"] = round(roc_auc_score(scope, sims), 3)
    row["AUC_same_value"] = round(roc_auc_score(value, sims[non_neutral]), 3)
    rows.append(row)
    by_type[name] = {t: round(float(sims[types == t].mean()), 3) for t in sorted(set(types))}


evaluate("tfidf_cosine", tfidf_sims, None)
for key, mname in MODELS.items():
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(mname, device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    except Exception as e:
        print(f"skipped {key}: {repr(e)[:120]}")
        continue
    evaluate(key, lambda a, b, m=m: model_sims(m, a, b), None)

res = pd.DataFrame(rows)
print(res.to_string(index=False))
print("\nmean cosine similarity per pair type (premise vs claim):")
bt = pd.DataFrame(by_type)
print(bt.to_string())
Path("experiments/results").mkdir(parents=True, exist_ok=True)
res.to_csv("experiments/results/similarity_results.csv", index=False)
bt.to_csv("experiments/results/similarity_by_type.csv")
