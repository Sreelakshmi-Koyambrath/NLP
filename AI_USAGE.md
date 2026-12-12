# AI usage

DRAFT for the student to read and correct. Lines marked **[CONFIRM]** are things the draft cannot know.

## Summary

I built this project with an AI assistant (Claude, by Anthropic, used in a claude.ai Project called "NLP Learning").
Claude wrote most of the code and the experiment scripts and explained them. I ran everything on my own laptop,
pasted the results back, decided what to keep, and checked the results against the filings. The system itself also
uses pretrained models (listed below); none of them is a hosted chat API at run time.

## 1. AI used to build the project

| What | AI role | My role |
|---|---|---|
| Architecture and plan (parts A-G) | Proposed the structure and the order of work | Chose the domain (SEC filings, 5 companies), set the deadline plan **[CONFIRM]** |
| Code in `src/` (loaders, chunking, dedup, classify, extract, store, BM25, dense, graph, retrieve, nli, evidence, multistep, generate, verify, pipeline) and `app.py` | Wrote it, explained it file by file | Ran it, reported errors, asked for explanations, kept or rejected changes |
| Experiment scripts in `experiments/` | Wrote them, with the selection rule fixed before each run | Ran them on my laptop and pasted the output |
| Dev questions, gold answers and gold evidence in `eval/` | Helped build templates and checkers | Verified answers against the filings **[CONFIRM: say which ones you wrote or checked yourself]** |
| Held-out test file `eval/queries_test.jsonl` | Kept apart from tuning; run once at the end | **[CONFIRM: who wrote the questions]** |
| Hand grades of model answers (`experiments/results/verifier_hand_grades*.csv`) | Graded the text answers against my gold answers | Gold answers are mine **[CONFIRM]** |
| README, report, this file | Drafted | I review and correct before submitting |

Honest note on control: most of my messages were "next" or pasted program output. Claude proposed each next step
from the project plan, and I accepted it. The design choices below were Claude's proposals that I accepted.

## 2. Pretrained models inside the system

| Model | Used for |
|---|---|
| BAAI/bge-small-en-v1.5 | Dense retrieval (compared with MiniLM and bge-base) |
| cross-encoder/nli-deberta-v3-small (and -base, tested) | Entailment checks, zero-shot document type, claim checking |
| DistilBERT (fine-tuned by me) | Query intent classifier (compared with TF-IDF + logistic regression) |
| spaCy `en_core_web_sm` | Sentence splitting, named entities |
| qwen2.5 (3b, 7b) and gemma3:1b via Ollama | Answer generation, run locally. gemma4:26b failed to run |

BM25 is written from scratch in `src/bm25.py`.

## 3. How I checked AI output

- Everything was run on my machine. Claude's sandbox has no GPU and cannot download models, so model behaviour was
  only ever tested on my laptop.
- Before each experiment the rule for choosing a winner was written down first.
- The held-out test set is run once, at the end, and not used for tuning.
- Synthetic wrong-answer sets test the verifier (wrong number, wrong question, wrong metric).
- Model answers were hand-graded against my gold answers.
- Still to verify by hand against the filings: NVIDIA R&D FY2023 to FY2024, Microsoft FY2026 R&D, and the cause of
  the Apple and Microsoft restatements **[CONFIRM when done]**.

## 4. Where the AI was wrong or misleading (and how it was caught)

1. **Verifier sentence splitting.** spaCy cut "[1]" into pieces, so every numeric answer was refused. Claude's fake
   NLI test had hidden it; a real run exposed it.
2. **Fact check read the wrong year.** Facts from the CSVs have no `fiscal_year` field, so correct answers were refused.
   Found from real output.
3. **Fact-check loophole.** A wrong number that also appeared in an ordinary text chunk was accepted. Found from
   gemma's wrong answers, then closed.
4. **The NLI wording check was weak.** Hand grading showed it refused correct answers from the 7B model and caught
   none of its bad ones. It was changed from a refusal to a warning.
5. **Embedding test 1 said "switch to bge-base".** The full-pipeline test, which includes the graph and year rules,
   showed a gain of only 0.009 MRR@10, so bge-small stayed.
6. **FAISS rule had no absolute floor.** The rule said "use HNSW", but the saving was 0.1 ms. I kept exact search and said so.
7. **Page-quality reference was partly circular.** Only the false-drop column is informative.
8. **Invalid timing column.** The first embedding run used a clock too coarse on Windows (a 0.0 ms result). Dropped.
9. **A broken script was sent once** (`resource_table.py`, a scoping bug) and was fixed after a test.
10. **gemma4:26b crashed under Ollama** (CUDA error); documented, not fixed.

## 5. Prompt log

The exact wording of every prompt was not saved. This table lists the phases, from the conversation history.
**[CONFIRM: add dates and any prompt you remember writing yourself.]**

| Phase | What I asked for | What Claude produced | What I checked or changed |
|---|---|---|---|
| Setup and plan | Plan for the exam project | Build plan, architecture diagram | **[CONFIRM]** |
| A + B | Document processing and retrieval | Loaders, chunking, dedup, NER, store, BM25, FAISS, graph, router | Ran ingest; looked at retrieval results |
| C | Three transformer tasks | Intent classifier, NLI comparison, similarity comparison | Ran the experiments; kept the rule router because end-to-end results were identical |
| D | Multi-step retrieval | Rule-based decomposer and evaluation | Wrote multi-step questions in my own words **[CONFIRM]** |
| E | Contradiction and evidence | Number rule + NLI, restatement scan | Reviewed the 17 conflicts it found |
| F | Self-evaluating generation | Generator, verifier, ablation, soft NLI mode | Ran it for 3 models; graded answers |
| UI | Streamlit app | `app.py` | Tested the Ask tab on my machine **[CONFIRM: Compare and Documents tabs]** |
| G | Resource-constrained experiments | Embedding, FAISS, page-quality and NLI-timing scripts, resource table | Ran them and pasted the output |
