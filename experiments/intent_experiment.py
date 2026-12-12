"""
intent_experiment.py - Exam part C: fine-tuned transformer vs baseline vs rule router.

Task: predict a question's route: numeric / relationship / semantic.
Three systems, all scored on the SAME two test sets:
  1. TF-IDF + Logistic Regression   (baseline: no transformer)
  2. DistilBERT fine-tuned          (the transformer)
  3. Rule router from retrieve.py   (what we have today; needs no training)
Test sets:
  val   = 198 generated questions (same templates as training -> optimistic)
  real  = 50 real evaluation questions in eval/intent_labels.csv (NEVER trained on)
The best DistilBERT epoch is chosen on val only. The real set is only read for the final score.

Run:  python experiments/intent_experiment.py
Output: experiments/results/intent_results.csv, intent_predictions.csv
"""

import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, "src")

LABELS = ["numeric", "relationship", "semantic"]
L2I = {l: i for i, l in enumerate(LABELS)}
MODEL = "distilbert-base-uncased"
EPOCHS, BATCH, LR, MAXLEN, SEED = 4, 16, 5e-5, 48, 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


train, val = read_jsonl("data/intent/train.jsonl"), read_jsonl("data/intent/val.jsonl")
real = list(csv.DictReader(open("eval/intent_labels.csv", encoding="utf-8")))
sets = {"val": ([r["question"] for r in val], [r["label"] for r in val]),
        "real": ([r["question"] for r in real], [r["label"] for r in real])}
Xtr, ytr = [r["question"] for r in train], [r["label"] for r in train]

results = []
predictions = {name: {} for name in sets}


def report(system, name, y_true, y_pred, seconds=""):
    row = {"system": system, "test_set": name, "n": len(y_true),
           "accuracy": round(accuracy_score(y_true, y_pred), 3),
           "macro_F1": round(f1_score(y_true, y_pred, average="macro", labels=LABELS), 3),
           "train_seconds": seconds}
    results.append(row)
    predictions[name][system] = y_pred
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(f"\n{system} on {name}: accuracy {row['accuracy']}  macro-F1 {row['macro_F1']}")
    print(pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS],
                       columns=[f"pred_{l[:4]}" for l in LABELS]).to_string())


# ------------------------------------------------------------ 1. TF-IDF baseline
t0 = time.time()
tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
logreg = LogisticRegression(max_iter=1000, C=10).fit(tfidf.fit_transform(Xtr), ytr)
secs = round(time.time() - t0, 2)
for name, (X, y) in sets.items():
    report("tfidf_logreg", name, y, list(logreg.predict(tfidf.transform(X))), secs)

# ------------------------------------------------------------ 2. DistilBERT fine-tune
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)


def encode(texts):
    return tok(texts, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")


def predict(texts):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = {k: v.to(device) for k, v in encode(texts[i:i + 64]).items()}
            out += model(**enc).logits.argmax(-1).tolist()
    return [LABELS[i] for i in out]


idx = list(range(len(Xtr)))
best_acc, best_state, t0 = -1, None, time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    random.shuffle(idx)
    total = 0.0
    for i in range(0, len(idx), BATCH):
        b = idx[i:i + BATCH]
        enc = {k: v.to(device) for k, v in encode([Xtr[j] for j in b]).items()}
        labels = torch.tensor([L2I[ytr[j]] for j in b], device=device)
        loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        total += loss.item() * len(b)
    val_acc = accuracy_score(sets["val"][1], predict(sets["val"][0]))
    print(f"epoch {epoch}: train loss {total / len(idx):.4f}  val accuracy {val_acc:.3f}")
    if val_acc > best_acc:                     # choose the epoch on val only
        best_acc = val_acc
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
secs = round(time.time() - t0, 1)
model.load_state_dict(best_state)
Path("models").mkdir(exist_ok=True)                      # saved for intent_end_to_end.py
model.save_pretrained("models/intent_distilbert")
tok.save_pretrained("models/intent_distilbert")
import pickle  # noqa: E402
pickle.dump((tfidf, logreg), open("models/intent_tfidf.pkl", "wb"))
for name, (X, y) in sets.items():
    report("distilbert", name, y, predict(X), secs)

# ------------------------------------------------------------ 3. current rule router
from retrieve import Retriever  # noqa: E402  (loads indexes; takes a moment)
R = Retriever()
for name, (X, y) in sets.items():
    report("rule_router", name, y, [R.route(q)[0] for q in X], 0)

# ------------------------------------------------------------ save
out = Path("experiments/results")
out.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(results)
df.to_csv(out / "intent_results.csv", index=False)
print("\n", df.to_string(index=False))

rows = []
for r, q_pred in zip(real, zip(*[predictions["real"][s] for s in ("tfidf_logreg", "distilbert", "rule_router")])):
    rows.append({"id": r["id"], "question": r["question"], "gold": r["label"],
                 "tfidf_logreg": q_pred[0], "distilbert": q_pred[1], "rule_router": q_pred[2]})
pd.DataFrame(rows).to_csv(out / "intent_predictions.csv", index=False)
wrong = [r for r in rows if len({r["gold"], r["tfidf_logreg"], r["distilbert"], r["rule_router"]}) > 1]
print(f"\nreal questions where at least one system is wrong ({len(wrong)}):")
for r in wrong:
    print(f"  {r['id']} gold={r['gold']:<12} tfidf={r['tfidf_logreg']:<12} bert={r['distilbert']:<12} "
          f"router={r['rule_router']:<12} {r['question'][:60]}")
