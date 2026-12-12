"""
nli_timing.py - Part G: what does the bigger NLI model cost?  (small vs base)

Accuracy was measured in nli_experiment.py (small 0.979 vs base 0.936 on text pairs; base is better on
number pairs, but those are handled by the number rule). The 'seconds' column there included the model
download, so it said nothing about cost. This measures only the work:
  load time (files already cached), parameters, peak GPU memory, throughput (batch of 32),
  and latency of ONE pair (batch 1), which is how the verifier uses it:
  about 6 windows are scored one by one for every answer sentence.

No decision rule: this is a measurement for the resource table. The model choice was made on accuracy.

Run:  python experiments/nli_timing.py        (first run downloads nli-deberta-v3-base, about 700 MB)
Output: experiments/results/nli_timing.csv
"""

import json
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, "src")
from nli import NLI  # noqa: E402

MODELS = [("nli_small", "cross-encoder/nli-deberta-v3-small"), ("nli_base", "cross-encoder/nli-deberta-v3-base")]
FILE = "eval/nli_text_pairs.jsonl"
pairs = [json.loads(l) for l in open(FILE, encoding="utf-8") if l.strip()]
PAIRS = [(p["premise"], p["hypothesis"]) for p in pairs]
SINGLE = PAIRS[:100]
cuda = torch.cuda.is_available()


def sync():
    if cuda:
        torch.cuda.synchronize()


rows = []
for key, name in MODELS:
    NLI(name)                                              # makes sure the files are downloaded and cached
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    model = NLI(name)
    sync()
    load_s = time.perf_counter() - t
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    model.predict(PAIRS[:32])                              # warm-up
    sync()
    t = time.perf_counter()
    model.predict(PAIRS, batch=32)
    sync()
    throughput = len(PAIRS) / (time.perf_counter() - t)
    single = []
    for pair in SINGLE:
        t = time.perf_counter()
        model.predict([pair], batch=1)
        sync()
        single.append((time.perf_counter() - t) * 1000)
    peak = torch.cuda.max_memory_allocated() / 1e6 if cuda else float("nan")
    rows.append({"model": key, "params_M": round(params), "load_s": round(load_s, 1),
                 "peak_gpu_MB": round(peak), "pairs_per_s_batch32": round(throughput),
                 "ms_per_pair_single_median": round(statistics.median(single), 1),
                 "ms_per_answer_sentence_6_windows": round(6 * statistics.median(single))})
    del model

df = pd.DataFrame(rows)
print(f"{len(PAIRS)} text pairs, device {'cuda' if cuda else 'cpu'}\n")
print(df.T.to_string(header=False))
Path("experiments/results").mkdir(parents=True, exist_ok=True)
df.to_csv("experiments/results/nli_timing.csv", index=False)
