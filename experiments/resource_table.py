"""
resource_table.py - Part G: one resource table for the report, built from the saved result files.

Nothing is re-measured here. It reads the CSVs the experiments wrote and writes reports/resource_table.md.
A section is skipped (with a note) if its CSV is missing, so you can run it at any time.

Run:  python experiments/resource_table.py
"""

from pathlib import Path

import pandas as pd

RES = Path("experiments/results")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

# Disk size and GPU use of the language models: copied from `ollama list` and `ollama ps` on the project laptop.
LLM_SIZE = {"gemma3:1b": "806 MB", "qwen2.5:3b": "1.9 GB", "qwen2.5:7b": "4.7 GB (4.8 GB loaded, 100% GPU)",
            "gemma4:26b": "18 GB (crashed under Ollama: CUDA error)"}


def load(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


parts = ["# Resource table (Part G)", "",
         "Laptop: Lenovo Legion Pro 5 16, Ryzen 9, 32 GB RAM, RTX 5070 laptop GPU, Windows 11. "
         "All numbers are from one machine and one run; small samples are noted. Dev questions only.", ""]


def section(title, df, note=""):
    parts.append(f"## {title}")
    parts.append(md(df) if df is not None else "_(result file not found; run the experiment)_")
    if note:
        parts.extend(["", note])
    parts.append("")


t = load("llm_timing.csv")
if t is not None:
    t["disk_size"] = t["model"].map(LLM_SIZE)
section("Language model (answer generation)", t,
        "Time covers the model call only (10 fixed dev questions, warm model, retrieval excluded). "
        f"gemma4:26b ({LLM_SIZE['gemma4:26b']}) could not be run.")

e = load("embedding_results.csv")
if e is not None:
    e = e.drop(columns=["query_ms_median"], errors="ignore")      # that column was invalid (coarse Windows clock)
section("Embedding models (plain BM25 + dense fusion)", e,
        "Query latency was dropped from this table: the first run used a clock that was too coarse. "
        "MiniLM truncates most chunks (256-token limit).")
section("Embedding models in the full pipeline (router, graph, year rule)", load("embedding_end_to_end.csv"),
        "Decision: keep bge-small. bge-base gained less than the 0.02 MRR@10 bar set in advance.")
section("FAISS exact vs HNSW", load("faiss_results.csv"),
        "'synthetic' rows are the real vectors copied with noise: a speed trend, not a recall guarantee. "
        "Decision: exact search at this size.")
section("NLI model size", load("nli_timing.csv"), "140 text pairs; throughput is rough.")
section("PDF page-quality threshold", load("page_quality_thresholds.csv"),
        "Only 'false_drops' is informative; 'misses' is inflated by the way the reference was built.")

(OUT / "resource_table.md").write_text("\n".join(parts), encoding="utf-8")
print("wrote reports/resource_table.md")
