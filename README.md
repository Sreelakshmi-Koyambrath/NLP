# Intelligent Multi-Document Investigation System

Ask questions about company filings. The system finds the evidence, answers, and checks its own answer.
Domain: SEC EDGAR filings of five companies (Apple, Microsoft, NVIDIA, Tesla, Amazon).
Everything runs locally: no hosted AI service is called.


## What it does

- **Documents:** 10-K filings (HTML), company sustainability and impact reports (PDF), and XBRL financial facts (CSV).
- **Questions it handles:** one fact ("What was Apple's net income in FY2025?"), calculations over several facts
  ("By what percentage did it change from FY2024 to FY2025?"), and text questions ("Who supplies battery cells to Tesla?").
- **Every answer carries a status:** `computed` (numbers read from filing facts, arithmetic by code), `verified`,
  `unconfirmed` (shown with a warning) or `refused` (with the reasons). The status is **not** a probability.

## Requirements to parts

| Part | What | Where |
|---|---|---|
| A | Loaders (HTML, PDF, CSV), chunking, document classifier, MinHash near-duplicates, entities and relations, SQLite store, incremental add | `src/loaders.py`, `chunking.py`, `classify.py`, `dedup.py`, `extract.py`, `store.py`, `ingest.py` |
| B | BM25 from scratch, dense (bge-small + FAISS), entity graph, rule-based router, rank fusion | `src/bm25.py`, `dense.py`, `graph.py`, `retrieve.py` |
| C | Intent classifier (fine-tuned DistilBERT vs TF-IDF baseline), NLI (DeBERTa, compared with a number rule), similarity models | `experiments/intent_experiment.py`, `nli_experiment.py`, `similarity_experiment.py` |
| D | Multi-step retrieval (decomposer, one search per fact, arithmetic by code) | `src/multistep.py` |
| E | Contradiction and evidence: restatement scan, scope gate, number rule + NLI | `src/evidence.py` |
| F | Answer generation with a verifier (scope, numbers, fact, wording) | `src/generate.py`, `src/verify.py`, `src/pipeline.py` |
| G | Resource experiments: embeddings, FAISS, NLI size, page quality, language models | `experiments/`, `reports/resource_table.md` |
| App | Streamlit: ask, inspect evidence, compare retrievers, upload documents | `app.py` |

Architecture diagram: `reports/architecture.md`.

## Install

Tested on Windows 11, Python 3.12, NVIDIA RTX 5070 laptop GPU. Fresh-install test passed on 12 Dec 2026: new clone, new venv, pip install -r requirements.txt, then ingest, index build and app. It ran on CPU only (dense index build about 2.5 minutes). GPU users: install the CUDA build of PyTorch from pytorch.org first; without it everything still runs on the CPU. The Ask, Compare retrievers and Documents tabs were all tested on 12 Dec 2026.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt          
python -m spacy download en_core_web_sm
```

Install PyTorch with CUDA from pytorch.org if you want the GPU (the code also runs on CPU, slower).
Install [Ollama](https://ollama.com), then pull the answer model:

```powershell
ollama pull qwen2.5:7b          # default (4.7 GB). Smaller: qwen2.5:3b, gemma3:1b
```

## Get the data and build the indexes

```powershell
python src/download_data.py     # SEC filings + XBRL CSVs. Put your name and email in USER_AGENT first (SEC rule).
python src/ingest.py            # load, chunk, classify, dedupe, extract
python src/bm25.py build
python src/dense.py build
```

The PDFs (sustainability and impact reports) are **not redistributed** in this repo.
Download them from the companies' websites into `data/raw/pdf/` .
The filings and CSVs come from SEC EDGAR (public domain).

## Run

```powershell
python src/pipeline.py "What was Apple's net income in fiscal year 2025?"
streamlit run app.py            # run from the repo root
```

## Evaluate

```powershell
python eval/check_queries.py eval/queries_semantic.jsonl eval/queries_relationship.jsonl   # retrieval, dev
python experiments/multistep_experiment.py                      # multi-step, dev
python experiments/verifier_experiment.py --model qwen2.5:7b    # verifier ablation, dev
```

The **held-out test** (`eval/queries_test.jsonl`) is run once, after all tuning, and is never used to choose settings.

## Dev results (not held-out; read the caveats)

- **Retrieval (full pipeline, 31 dev questions):** Hit@1 0.71, Hit@5 0.81, MRR@10 0.752, Recall@10 0.871.
- **Multi-step:** 0.53 (single search) vs 1.0 (multi-step) on dev. Optimistic: the rules and the wording are mine.
- **Verifier, qwen2.5:7b:** numeric answers 12 of 12 correct; no unanswerable question was answered;
  synthetic wrong-number, wrong-metric and wrong-question answers were never shown without a warning.
- **Wording (NLI) check:** weak. It refused correct 7B answers and caught none of its bad ones, so it is now a warning.
- **Part G decisions:** keep bge-small (bge-base gained 0.009 MRR@10); keep exact FAISS search (HNSW helps beyond about 50k chunks);
  keep the 0.35 page threshold; keep nli-deberta-v3-small; qwen2.5:7b is the default answer model.

Held-out test (19 questions, run once on 12 Dec 2026, after the predictions were written down). Retrieval on the 13 answerable questions: Hit@1 0.46, Hit@5 0.77, MRR@10 0.590, Recall@10 0.67 (dev: 0.71 / 0.81 / 0.752 / 0.87). End to end: 4 fully correct, 3 partial, 6 refused, and no wrong answer shown in the first run; all 6 unanswerable questions were refused. After a scope-check fix made post-test (so tuned on test), question t05 became a wrong answer shown with an Unconfirmed warning. The system is cautious, not complete. Details are in reports/report.md, section 6.7.

## Limitations

- Dev sets are built from templates and were used to build the system, so dev numbers are optimistic. n = 31.
- The metric list is hard-coded (net income, operating income, revenue, R&D; assets and EPS only for lookups).
- The code is tuned to five companies (a name map and a stock-split rule).
- The wording check measures support, not whether the answer addresses the question.
- Stray symbols in some PDF text (for example `˘25` for a year) are not repaired.
- gemma4:26b crashed under Ollama on this GPU and was not used.
- A newly uploaded company has no number lookup until its XBRL CSV is added.

## Layout

```
src/          the system            eval/         question sets and checkers
experiments/  experiments + results app.py        Streamlit app
reports/      architecture, resource table, report    AI_USAGE.md   how AI was used
```

