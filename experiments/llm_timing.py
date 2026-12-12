"""
llm_timing.py - Part G (resource constraints): how much do the language models cost?

For each model, answers the same 10 dev questions with the SAME retrieved evidence and measures
the time of the language-model call only (retrieval excluded; one warm-up call first so that the
model load is not counted). Compare with experiments/verifier_experiment.py --model <name> for quality.

Run:  python experiments/llm_timing.py gemma3:1b qwen2.5:3b gemma4:26b
      (while a model runs, open a second terminal and run:  ollama ps   -> it shows size and the GPU/CPU split)
Output: experiments/results/llm_timing.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import load_queries  # noqa: E402
from generate import SYSTEM, OllamaLLM, build_prompt  # noqa: E402
from retrieve import Retriever  # noqa: E402

models = [a for a in sys.argv[1:] if not a.startswith("--")] or ["gemma3:1b", "qwen2.5:3b"]
N = 10

qs = load_queries(["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
                   "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"])
qs = [q for q in qs if q["groups"]]
step = max(1, len(qs) // N)
sample = qs[::step][:N]                                   # spread over numeric / relationship / semantic
R = Retriever()
prompts = [build_prompt(q["question"], R.search(q["question"], k=5, method="auto")["hits"]) for q in sample]

rows = []
for m in models:
    llm = OllamaLLM(m)
    print(f"\n{m}: warm-up (loads the model) ...")
    llm.chat(SYSTEM, prompts[0])
    times, words = [], []
    for q, pr in zip(sample, prompts):
        t0 = time.perf_counter()
        a = llm.chat(SYSTEM, pr)
        times.append(time.perf_counter() - t0)
        words.append(len(a.split()))
        print(f"  {q['id']}: {times[-1]:.1f}s, {words[-1]} words")
    rows.append({"model": m, "questions": len(times), "mean_s": round(sum(times) / len(times), 1),
                 "median_s": round(sorted(times)[len(times) // 2], 1), "max_s": round(max(times), 1),
                 "mean_answer_words": round(sum(words) / len(words), 1)})
res = pd.DataFrame(rows)
print("\n" + res.to_string(index=False))
Path("experiments/results").mkdir(parents=True, exist_ok=True)
old = Path("experiments/results/llm_timing.csv")
if old.exists():                                          # keep earlier models when run one at a time
    res = pd.concat([pd.read_csv(old), res]).drop_duplicates("model", keep="last")
res.to_csv(old, index=False)
