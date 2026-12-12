"""
print_cases.py - Print the answers of one or more models (text questions r*, s*, t*) with the gold answer,
the verifier decision ('all_fact') and the reason, so they can be hand-graded.

Run:  python experiments/print_cases.py qwen2.5_7b gemma3_1b
"""
import sys

import pandas as pd

for tag in sys.argv[1:]:
    d = pd.read_csv(f"experiments/results/verifier_cases_{tag}.csv")
    d = d[(d.setting == "all_fact") & d.answerable & ~d.id.str.startswith("n")]
    print(f"\n##### {tag}")
    print(d[["id", "answered", "gold_answer", "model_answer", "reasons"]].fillna("").to_csv(index=False))
