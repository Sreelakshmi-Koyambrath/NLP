"""
dedup_experiment.py - Choose the near-duplicate settings from measurements.

Compares exact Jaccard and containment for:
  - a TRUE duplicate  : the same Apple FY2026 10-K as HTML and as PDF
  - FALSE duplicates  : the same company's 10-K in consecutive years
  - unrelated pairs   : different companies

Settings tested:
  tokens  : 'letters' (numbers dropped) vs 'alnum' (numbers kept)
  k       : shingle size (3, 5, 8 words)

Jaccard     = |A ∩ B| / |A ∪ B|
Containment = |A ∩ B| / min(|A|, |B|)   (share of the smaller doc found in the larger)

Run from the project root:  python experiments/dedup_experiment.py
"""

import re
import sys
import warnings
from pathlib import Path

import pandas as pd
from bs4 import XMLParsedAsHTMLWarning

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
TOKENIZERS = {"letters": r"[a-z]+", "alnum": r"[a-z0-9]+"}
K_VALUES = [3, 5, 8]


def shingle_set(text, pattern, k):
    words = re.findall(pattern, text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


cache = {}


def text_of(path):
    if path not in cache:
        cache[path] = "\n".join(p["text"] for p in load_document(path))
    return cache[path]


rows = []
for kind, a, b in PAIRS:
    ta, tb = text_of(a), text_of(b)
    for tok_name, pattern in TOKENIZERS.items():
        for k in K_VALUES:
            A, B = shingle_set(ta, pattern, k), shingle_set(tb, pattern, k)
            inter = len(A & B)
            rows.append({
                "pair": f"{a.name} vs {b.name}", "kind": kind, "tokens": tok_name, "k": k,
                "jaccard": round(inter / len(A | B), 3),
                "containment": round(inter / min(len(A), len(B)), 3),
            })
    print("done:", a.name, "vs", b.name)

df = pd.DataFrame(rows)
out = Path("experiments/results")
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "dedup_experiment.csv", index=False)

# Compact view: one row per pair, columns = setting.
for metric in ["jaccard", "containment"]:
    print(f"\n=== {metric} ===")
    print(df.pivot_table(index=["kind", "pair"], columns=["tokens", "k"], values=metric)
            .to_string())
