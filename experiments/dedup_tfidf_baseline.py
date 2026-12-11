"""
dedup_tfidf_baseline.py - Baseline for near-duplicate detection: TF-IDF + cosine.

Question: can the lecture method (TF-IDF vectors + cosine similarity) separate
  - the TRUE duplicate (same Apple FY2026 10-K as HTML and as PDF)
  - from consecutive years of the same company's 10-K (NOT duplicates)?
Compare with dedup_experiment.py (MinHash shingles + containment).

Run from the project root:  python experiments/dedup_tfidf_baseline.py
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
from bs4 import XMLParsedAsHTMLWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, "src")
from loaders import load_document  # noqa: E402

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

H, P = Path("data/raw/html"), Path("data/raw/pdf")
PAIRS = [
    ("TRUE dup (html vs pdf)", H / "AAPL_10K_FY2026.html", P / "AAPL_10K_FY2026_duplicate.pdf"),
    ("year pair", H / "AAPL_10K_FY2025.html", H / "AAPL_10K_FY2026.html"),
    ("year pair", H / "AMZN_10K_FY2023.html", H / "AMZN_10K_FY2024.html"),
    ("year pair", H / "MSFT_10K_FY2025.html", H / "MSFT_10K_FY2026.html"),
    ("year pair", H / "NVDA_10K_FY2025.html", H / "NVDA_10K_FY2026.html"),
    ("year pair", H / "TSLA_10K_FY2023.html", H / "TSLA_10K_FY2024.html"),
    ("unrelated", H / "AAPL_10K_FY2025.html", H / "MSFT_10K_FY2025.html"),
]

# Fit IDF on all 10-K HTML files + the duplicate PDF (a realistic corpus).
files = sorted(H.glob("*.html")) + [P / "AAPL_10K_FY2026_duplicate.pdf"]
texts = {f: "\n".join(p["text"] for p in load_document(f)) for f in files}

rows = []
for ngram in [(1, 1), (1, 2)]:
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=ngram, sublinear_tf=True)
    X = vec.fit_transform([texts[f] for f in files])
    idx = {f: i for i, f in enumerate(files)}
    for label, a, b in PAIRS:
        cos = cosine_similarity(X[idx[a]], X[idx[b]])[0, 0]
        rows.append({"ngrams": str(ngram), "pair": label,
                     "a": a.name, "b": b.name, "cosine": round(cos, 3)})

df = pd.DataFrame(rows)
print(df.to_string(index=False))
out = Path("experiments/results/dedup_tfidf_baseline.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"\nsaved {out}")
print("Separable if TRUE dup cosine > every year-pair cosine (with a margin).")
