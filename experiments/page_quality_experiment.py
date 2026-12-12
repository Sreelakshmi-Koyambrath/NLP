"""
page_quality_experiment.py - Part G: is the 0.35 'garbled page' threshold a good one?

loaders.page_quality drops a PDF page when more than 35% of its words have 1-2 letters (broken font
encodings eat letters: 'cleaner electricity' -> 'ceaer eectrct'). The 0.35 came from looking at a few pages.
This measures it on EVERY page of every PDF in data/raw.

Second signal (independent of word length): the share of words that are common English stop words
('the', 'of', 'and' ...). Clean prose has plenty; text with eaten letters has few.
  - 'clean' reference pages: short-word ratio < 0.21 (the range measured earlier for clean pages)
  - a page 'looks garbled' if its stop-word share is below the 5th percentile of the clean reference pages
Then for each candidate threshold: false drops (dropped but looks fine) and misses (kept but looks garbled).

Rule, fixed BEFORE running: keep 0.35 unless another threshold has at least 3 fewer errors in total
(false drops + misses). Caveat: the reference is calibrated from the same ratio's extremes, so the check is
partly circular; the pages nearest the threshold are printed so you can judge a few by eye.

Run:  python experiments/page_quality_experiment.py
Output: experiments/results/page_quality_pages.csv, page_quality_thresholds.csv, page_quality_hist.png
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from spacy.lang.en.stop_words import STOP_WORDS

sys.path.insert(0, "src")
from loaders import clean_whitespace  # noqa: E402

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
CURRENT = 0.35
MIN_WORDS = 20                                   # same rule as page_quality: fewer words -> not judged

rows = []
for path in sorted(Path("data/raw").rglob("*.pdf")):
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = clean_whitespace(page.get_text())
            words = re.findall(r"[A-Za-z]+", text)
            n = len(words)
            rows.append({"pdf": path.name, "page": i, "n_words": n,
                         "short_ratio": sum(len(w) <= 2 for w in words) / n if n >= MIN_WORDS else np.nan,
                         "stop_share": sum(w.lower() in STOP_WORDS for w in words) / n if n >= MIN_WORDS else np.nan,
                         "snippet": text[:160].replace("\n", " ")})
df = pd.DataFrame(rows)
if df.empty:
    sys.exit("No PDFs found under data/raw. Download them first (python src/download_data.py).")
judged = df.dropna(subset=["short_ratio"]).copy()
print(f"{len(df)} pages in {df.pdf.nunique()} PDFs; {len(df) - len(judged)} pages have < {MIN_WORDS} words "
      f"(kept without judgement); {len(judged)} judged")

clean_ref = judged[judged.short_ratio < 0.21]
cut = float(np.percentile(clean_ref.stop_share, 5))
judged["looks_garbled"] = judged.stop_share < cut
print(f"clean reference: {len(clean_ref)} pages; stop-word share 5th percentile = {cut:.3f} "
      f"(median {clean_ref.stop_share.median():.3f})")

# text histogram of the short-word ratio
counts, edges = np.histogram(judged.short_ratio, bins=np.arange(0, 0.85, 0.05))
print("\nshort-word ratio per page:")
for c, lo in zip(counts, edges):
    print(f"  {lo:.2f}-{lo + 0.05:.2f} {'#' * min(int(c), 60)} {c}")

out = []
for t in THRESHOLDS:
    dropped = judged.short_ratio >= t
    false_drop = int((dropped & ~judged.looks_garbled).sum())
    miss = int((~dropped & judged.looks_garbled).sum())
    out.append({"threshold": t, "dropped_pages": int(dropped.sum()), "dropped_share": round(dropped.mean(), 3),
                "false_drops": false_drop, "misses": miss, "errors": false_drop + miss})
res = pd.DataFrame(out)
print("\n", res.to_string(index=False))

best = res.sort_values(["errors", "threshold"]).iloc[0]
cur = res[res.threshold == CURRENT].iloc[0]
if best.threshold != CURRENT and best.errors + 3 <= cur.errors:
    print(f"\nrule -> CHANGE threshold to {best.threshold} ({int(best.errors)} errors vs {int(cur.errors)})")
else:
    print(f"\nrule -> KEEP {CURRENT} ({int(cur.errors)} errors; best alternative {best.threshold} has {int(best.errors)})")

near = judged.assign(dist=(judged.short_ratio - CURRENT).abs()).sort_values("dist").head(12)
print("\n12 pages nearest the threshold (judge by eye: is the text readable?):")
for _, r in near.iterrows():
    print(f"  {r.pdf} p{int(r.page)}  short={r.short_ratio:.2f} stop={r.stop_share:.2f}  {r.snippet[:110]!r}")

out_dir = Path("experiments/results")
out_dir.mkdir(parents=True, exist_ok=True)
df.merge(judged[["pdf", "page", "looks_garbled"]], how="left", on=["pdf", "page"]).to_csv(out_dir / "page_quality_pages.csv", index=False)
res.to_csv(out_dir / "page_quality_thresholds.csv", index=False)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 3.5))
    plt.hist(judged.short_ratio, bins=np.arange(0, 0.85, 0.025), color="#4a6fa5")
    plt.axvline(CURRENT, color="red", linestyle="--", label=f"threshold {CURRENT}")
    plt.xlabel("share of 1-2 letter words on the page")
    plt.ylabel("pages")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "page_quality_hist.png", dpi=150)
except Exception as e:                           # the table is enough if plotting fails
    print("no plot:", e)
