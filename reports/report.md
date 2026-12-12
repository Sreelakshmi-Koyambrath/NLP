# Technical report: Intelligent Multi-Document Investigation System

DRAFT. **[FILL]** marks a number I do not have in this conversation (copy it from the named file).
**[CONFIRM]** marks a statement only you can confirm. Held-out results are blank until the test is run once.

## 1. Summary

The system answers questions about SEC filings of five companies (Apple, Microsoft, NVIDIA, Tesla, Amazon): 15 annual
reports (10-K, HTML), 5 XBRL fact tables (CSV) and 6 company reports (PDF). It retrieves evidence, answers, and checks
its own answer. Everything runs locally on one laptop (RTX 5070 laptop GPU, 32 GB RAM).

Main findings (all on dev sets unless stated):
- Numbers should not come from a language model. A rule-based planner reads each number from a filing fact and does the
  arithmetic in code. Multi-step questions: 0.53 (one search) vs 1.0 (multi-step) on dev.
- A rule check on numbers, metric, company and year removed every synthetic wrong numeric answer. The NLI wording check
  was the weakest part: it refused correct answers from the best model and caught none of its bad ones, so it only warns.
- Larger is not always better: bge-base, the 26B model and HNSW were measured and not adopted (section 7).

## 2. Requirements and where they are met

| Part | Requirement | Implementation |
|---|---|---|
| A | Document processing | Loaders for HTML, PDF, CSV; chunking (250 words, 40 overlap); zero-shot NLI document classifier; MinHash/LSH near-duplicates; spaCy entities + relation rules; SQLite store; incremental add |
| B | Adaptive retrieval | BM25 from scratch; dense (bge-small + FAISS); entity graph; rule-based router (numeric, relationship, semantic); weighted reciprocal rank fusion |
| C | Transformer tasks | Intent classifier (fine-tuned DistilBERT vs TF-IDF baseline), NLI, sentence similarity |
| D | Multi-step retrieval | Rule-based decomposer; one search per fact; arithmetic by code |
| E | Contradiction and evidence | Restatement scan, scope gate, number rule + NLI |
| F | Self-evaluating generation | LLM answer + verifier (scope, numbers, fact, wording) with refusal |
| G | Resource-constrained experiments | Embeddings, FAISS, NLI size, page quality, language models |

## 3. Data

See `data/README.md`. After chunking and removing near-duplicates the indexes hold 4,833 chunks. XBRL fact chunks read like
"Apple (AAPL) reported net income of 112,010,000,000.00 USD in fiscal year 2025 ...". The restatement scan found 17
conflicting facts between filings, all for Apple FY2008-09 and Microsoft FY2015-17 and none for periods ending 2022 or later.

## 4. Method

**Retrieval (B).** The router sends a question to one of three routes by rules: numeric (a financial metric is named),
relationship (relation words and known entities) or semantic (everything else). Numeric and semantic questions fuse BM25 and
dense results; relationship questions add the entity graph with weight 2.0. Rank fusion: reciprocal rank, K = 60. When a
single company is named, results are filtered to it; for numeric questions the asked fiscal year goes first.

**Multi-step (D).** `decompose` classifies a question as growth, ratio, argmax over five companies, compare, latest, or single.
Each needed fact is searched separately, the number is read from the fact chunk, and code does the arithmetic.
Status `computed`: no language model touched a number.

**Evidence (E).** For a pair of statements a scope gate checks that company, metric and period match; a number rule compares
values (0.5% tolerance); NLI judges text claims.

**Generation and verification (F).** The model sees numbered evidence and answers with citations. The verifier then checks:
1. *scope*: named companies, years and proper nouns appear in the evidence;
2. *numbers*: every number in the answer appears in the evidence (scale-aware: units, thousands, millions);
3. *fact*: a number taken from a fact chunk must match the question's metric, company and fiscal year, and if the question
   names one company, one metric and one year, the answer must contain that fact's value;
4. *wording (NLI)*: each non-numeric sentence must be entailed by one of the best-matching 40-word windows of the evidence.
Statuses: `computed`, `verified`, `unconfirmed` (rule checks passed; wording check warns), `refused` (with reasons).
A status is not a probability.

## 5. Evaluation design

- **Dev sets** (used to build and tune): retrieval questions (31 with gold evidence), unanswerable questions (12),
  multi-step questions (19). Built from templates plus my own wording **[CONFIRM]**.
- **Held-out test** `eval/queries_test.jsonl` (m01-m06, t01-t06, t08, u01-u06): run **once**, after all tuning.
- **Total question count:** 81 questions: 62 dev and 19 held-out. 63 have a verified answer and a source
  (31 retrieval + 19 multi-step + 13 answerable held-out); the other 18 are unanswerable by design.
  **[CONFIRM against the brief: the requirement is at least 50 test queries with verified answers and sources. Only 19 are held-out.]**
- **Metrics:** Hit@1, Hit@5, MRR@10, Recall@10 for retrieval; accuracy for classification and NLI; answered / refused / wrong-accepted
  rates for the verifier; time and memory for resources.
- **Synthetic wrong answers** test the verifier because the dev refusal set is too easy: wrong number (+10%), wrong question
  (answer to a different company's question), wrong metric (another fact's value).
- **Selection rules were written down before each run**; where a result departed from its rule, this is stated.

## 6. Results

### 6.1 Retrieval (dev, 31 questions, full pipeline)

| | Hit@1 | Hit@5 | MRR@10 | Recall@10 |
|---|---|---|---|---|
| Router + fusion (bge-small) | 0.71 | 0.806 | 0.752 | 0.871 |

By route (MRR@10): numeric 1.000 (n=10), relationship 0.833 (n=6), semantic 0.554 (n=15).
Each retriever on its own, and combined (dev, 31 questions; `python eval/check_queries.py ...`):

| Method | Hit@1 | Hit@5 | MRR@10 | Recall@10 | All evidence found |
|---|---|---|---|---|---|
| BM25 (from scratch) | 0.45 | 0.68 | 0.537 | 0.71 | 0.71 |
| Dense (bge-small + FAISS) | 0.52 | 0.74 | 0.614 | 0.81 | 0.81 |
| Hybrid (BM25 + dense, rank fusion) | 0.65 | 0.74 | 0.696 | 0.87 | 0.87 |
| Auto (router, graph on relationship questions) | 0.71 | 0.81 | 0.752 | 0.87 | 0.87 |

Each step up helps: fusion beats either retriever alone, and routing plus the graph beats plain fusion. The graph's clearest win is r07
("What media company did Amazon acquire?"): BM25, dense and hybrid all miss it; the router finds it at rank 1. It also lifts r05 from rank 8 to 1.
Three questions are missed by every method (s05, s07, s10); these are also the ones the language model answers badly (failure 1).

Graph weight in rank fusion (dev, 31 questions; weight 0 = graph switched off):

| Weight | Hit@1 | Hit@5 | MRR@10 | Recall@10 |
|---|---|---|---|---|
| 0 | 0.645 | 0.742 | 0.696 | 0.871 |
| 0.5 | 0.677 | 0.774 | 0.720 | 0.839 |
| 1 | 0.677 | 0.774 | 0.725 | 0.871 |
| 2 (chosen) | 0.710 | 0.806 | 0.752 | 0.871 |
| 3 and 5 | 0.710 | 0.806 | 0.752 | 0.871 |

The rule fixed in advance (best MRR@10, smaller weight on a tie) picks 2. The graph helps relationship questions (r05, r07) but
costs one (r06): see failure 2.

### 6.2 Transformer tasks (C)

| Task | Result |
|---|---|
| Intent (numeric / relationship / semantic), accuracy on 50 real questions | TF-IDF + logistic regression **0.94** (macro-F1 0.941); fine-tuned DistilBERT 0.90 (0.894); rule router 0.90 (0.879). On 198 template validation questions both learned models score 1.0 (too easy; the real set is the fair test). Training time: 0.03 s vs 42.7 s. End-to-end retrieval was identical for all three (0.71 / 0.806 / 0.752 / 0.871), so the rule router was kept |
| NLI, numeric pairs | number rule 0.993; nli-deberta-v3-small 0.582; nli-deberta-v3-base 0.771 |
| NLI, text pairs | small 0.979; base 0.936 |
| Similarity (STS-B Spearman, AUC same scope, AUC same value) | bge-small 0.859 / 0.923 / 0.776; MiniLM 0.820 / 0.855 / 0.540; TF-IDF cosine 0.612 / 0.898 / 0.849. Embeddings find related text, but TF-IDF separates "same value" better: similarity is not truth |

Reading: a fine-tuned transformer did not beat the simple baseline on real questions (n = 50, so a 0.04 gap is two questions).
NLI models are poor at comparing numbers, so numbers go through a rule; NLI is kept for text.

Disclosure: the 50 real intent questions include the 19 held-out questions. They were used only to score the classifiers; nothing
in the system was changed because of those scores.

### 6.3 Multi-step (D)

Dev (19 questions): single search All@10 0.53 vs multi-step 1.0. This is optimistic (the rules and wording are mine).

| Kind | n | Single search All@10 | Multi-step All@10 | Plan correct | Answer correct |
|---|---|---|---|---|---|
| growth | 5 | 0.00 | 1.0 | 1.0 | 1.0 |
| latest | 3 | 0.00 | 1.0 | 1.0 | 1.0 |
| argmax over 5 companies | 3 | 0.67 | 1.0 | 1.0 | 1.0 |
| compare | 5 | 1.00 | 1.0 | 1.0 | 1.0 |
| ratio | 3 | 1.00 | 1.0 | 1.0 | 1.0 |
| **all** | 19 | 0.53 | 1.0 | 1.0 | 1.0 |

Single search already works for compare and ratio questions (both facts sit in one search result); it fails when the question needs
facts from different years or companies.
Pre-registered predictions for the held-out test, written before the run: m01 (argmax plus latest combination), m06 (total
assets, metric not supported) and m04 (text question) will fail. Decision: do not fix before the test; run once, fix, report before and after.
Held-out result: see section 6.7. The decomposer answered all 4 questions of kinds it supports (m02, m03, m05, t02) and none of the others;
it did not handle m01 (argmax plus latest year) or m06 (total assets), as predicted. Retrieval-only comparison on the held-out file
(13 questions, all kinds mixed): single search All@10 0.46 vs multi-step 0.31 (recall 0.67 vs 0.35). Multi-step only helps where the
decomposer applies; for the traps and text questions it adds nothing, so this number mixes supported and unsupported questions.

### 6.4 Evidence (E)

Accuracy on evidence pairs (same-scope or conflicting statements): NLI alone 0.714; scope gate + number rule + NLI **0.993**.

| Pair type | NLI alone | Pipeline |
|---|---|---|
| numeric pairs | 0.582 | 1.00 |
| text pairs | 0.979 | 0.979 |
| contradiction, big difference | 0.98 | 1.00 |
| contradiction, small difference | 0.48 | 1.00 |
| contradiction, different year | 0.98 | 0.98 |
| entailment, exact or copied | 1.00 | 1.00 |

17 restatement conflicts found in real filings (section 3). The small-difference case is where NLI fails (it cannot see a 1% gap),
and where the number rule matters.

### 6.5 Verifier ablation (F), qwen2.5:7b, dev

31 answerable, 12 unanswerable, synthetic wrong answers: 18 number, 90 question-swap, 23 metric. Cells: share of answers shown.

| Setting | Answerable answered | Unanswerable answered | Wrong number accepted | Wrong swap accepted | Wrong metric accepted |
|---|---|---|---|---|---|
| none | 0.97 | 0.00 | 1.00 | 1.00 | 1.00 |
| scope | 0.97 | 0.00 | 1.00 | 1.00 | 1.00 |
| numbers | 0.94 | 0.00 | 0.00 | 1.00 | 0.00 |
| NLI only (named windows) | 0.77 | 0.00 | 0.89 | 0.00 | 1.00 |
| scope + numbers + NLI | 0.77 | 0.00 | 0.06 | 0.00 | 1.00 |
| fact only | 0.97 | 0.00 | 0.33 | 1.00 | 0.00 |
| scope + numbers + fact (no NLI) | 0.97 | 0.00 | 0.00 | 1.00 | 0.00 |
| all four, NLI refuses | 0.77 | 0.00 | 0.00 | 0.00 | 0.00 |
| all four, NLI only warns (default) | 0.97 shown, 0.77 without warning | 0.00 | 0.00 | 0.00 clean, 1.00 shown with warning | 0.00 |
| all four, citation required | 0.74 | 0.00 | 0.00 | 0.00 | 0.00 |

The unanswerable column is 0.00 for the 7B model because it already answers "not enough evidence" itself. For gemma3:1b
without a verifier 0.75 of unanswerable questions were answered; with scope + fact it is 0.00. So the protection does not rest on NLI.

Hand grading of text answers (my grading against my gold answers; `experiments/results/verifier_hand_grades_text.csv`):
qwen2.5:7b gave 13 correct, 4 partial, 1 off-topic out of 18 answered. The NLI check refused 3 correct and 3 partial
answers and no bad one. For gemma3:1b it removed 2 of 6 bad answers and cost 1 decent and 1 partial. Numeric answers: 7B 12 of 12
correct; 1B 8 of 12, and the fact check refused the 4 wrong ones.

**Decision:** rule checks refuse; the NLI wording check only warns. This follows the rule fixed in advance (clean wrong rates
and unanswerable rate at most 0.10 on all three models).

### 6.6 Resource-constrained experiments (G)

Full tables: `reports/resource_table.md`.

| Question | Result | Decision |
|---|---|---|
| Embedding model | MiniLM truncates 79.6% of chunks (256-token limit) and is worst. bge-base beat bge-small by 0.054 hybrid MRR@10 without graph and year rules, but by 0.009 in the full pipeline | Keep bge-small (bar was +0.02) |
| FAISS | Exact search 0.149 ms vs HNSW 0.036 ms at 0.996 neighbour recall (4,833 vectors). At ef=16 dev MRR fell 0.614 to 0.577 | Keep exact (a 0.1 ms saving). HNSW pays beyond about 50k chunks (synthetic test) |
| NLI size | small 142 M parameters, 66 ms per answer sentence; base 184 M, 85 ms | Keep small (more accurate on text) |
| PDF page quality | Only 1 of 416 pages dropped at 0.35; lowering to 0.30 would drop 9, of which 8 look readable | Keep 0.35 |
| Language model | gemma3:1b 806 MB, qwen2.5:3b 1.9 GB, qwen2.5:7b 4.7 GB (100% GPU); median 2.3 / 2.6 / 3.2 s per answer. gemma4:26b crashed under Ollama (CUDA error) | qwen2.5:7b default |

### 6.7 Held-out test

Run once on 12 Dec 2026 (qwen2.5:7b, soft wording check, bge-small, router with graph weight 2), after the predictions in
`eval/heldout_predictions.md` were written. Answers: `experiments/results/heldout_answers.jsonl`; my grades:
`experiments/results/heldout_hand_grades.csv`. No code was changed between the predictions and the run.

**Retrieval (13 questions with gold evidence; 6 unanswerable skipped)**

| Method | Hit@1 | Hit@5 | MRR@10 | Recall@10 | All evidence found |
|---|---|---|---|---|---|
| BM25 | 0.31 | 0.69 | 0.406 | 0.62 | 0.54 |
| Dense | 0.38 | 0.62 | 0.543 | 0.71 | 0.54 |
| Hybrid | 0.38 | 0.77 | 0.539 | 0.75 | 0.62 |
| Auto (router + graph) | 0.46 | 0.77 | 0.590 | 0.67 | 0.46 |

Dev for comparison (auto): 0.71 / 0.81 / 0.752 / 0.87. Every number is lower on held-out, as expected for a system built on the dev
questions. Routing wins on Hit@1 and MRR but loses recall to plain hybrid (0.67 vs 0.75): for m03 the router returned only one of two
needed chunks, because the asked-year-first rule and the company filter favour one fact.

**End-to-end answers (19 questions, my grades against the gold answers and their notes)**

| Outcome | Questions | Count |
|---|---|---|
| Correct | m02, m03, m05, t08 | 4 |
| Partial | t02 (no different year-ends), t05 (did not compare the two filings), t06 (second number unclear) | 3 |
| Refused although answerable | m01, m04, m06, t01, t03, t04 | 6 |
| Wrong answer shown | none | 0 |
| Unanswerable questions: refused | u01-u06 | 6 of 6 |

Headline: no wrong answer was shown with confidence (0 of 13 answerable, 0 of 6 unanswerable answered), but only 4 of 13 answerable
questions were fully correct (31%), 3 partial, and 6 were refused. On dev, 0.97 of answerable questions were answered. The system is cautious, not complete.
All 6 unanswerable refusals came from the model's own "not enough evidence" answer; the verifier was not needed there.
Without t08 (its router label was already known to be wrong): 4 correct of 12 answerable.

**Predictions vs result.** Predicted to fail: m01, m04, m06 (right), t05 (right: the question was not answered), t01 (wrong: the refusal
is a safe outcome and the report's own answer is "not stated"). Predicted to pass: m02, m03, m05, t02, u01, u02, u05, u06: all passed,
though t02 is only partial under the gold note. Uncertain: t03 and t04 were refused (missed), t06 partial, t08 correct, u03 and u04 refused.

**After the scope fix (tuned on test; re-run on 12 Dec 2026, same 19 questions).** 18 of 19 outputs are identical to the first run. Only t05 changed.
Before the fix, the model's answer was blocked by the "Ks" bug and the fact lookup returned the right number but did not answer the question.
After the fix, the model's own answer is shown with status `unconfirmed`: it says the FY2025 net income is *different* in the two filings.
The gold answer is that both filings report 112,010 million and there is no restatement, so this is a **wrong answer shown, with a wording warning**. The full answer also says the FY2026 10-K "does not provide this specific figure", which is a retrieval gap (the FY2026 filing's prior-year column was not in the top 5), and it contradicts the first sentence's own claim of a difference. The wording check flagged both sentences (NLI entailment p=0.01 and p=0.00), so the warning did what it was built for; the status is `unconfirmed`, not `verified`. A stricter rule (refuse when every sentence fails at p<0.05) would have blocked it, but I did not add it, because that would be tuning on the test set; it is listed as future work.
The bug was real, but it was hiding a model error. Count after the fix: correct 4 (m02, m03, m05, t08), partial 2 (t02, t06), wrong with warning 1 (t05),
refused 6, unanswerable 6 of 6 refused. This is worse than the first run on t05; I kept the fix because "Ks" is not a company, and I report the cost.
The first-run answer file was overwritten by the re-run; the first-run results are recorded in the table above and in `heldout_hand_grades.csv`.

## 7. Failure analysis

| # | Failure | Cause | Status |
|---|---|---|---|
| 1 | Off-topic answers pass the wording check (s10: lawsuits, not competition) | Root cause is retrieval: the gold chunk for s10 (and s05, s07) is found by no method, so the model answers from a wrong but related chunk; NLI then confirms that chunk supports the answer, because it measures support, not relevance | Open. Answers are shown with the evidence; the check only warns |
| 2 | The 7B model refused r06 (cloud companies named as competitors) | Retrieval miss. The gold chunk is rank 1 for BM25 alone and rank 7 for plain hybrid, but absent from the top 10 on the relationship route (graph results and fusion push it out). The graph-weight sweep shows the same: r06 is lost at every weight of 0.5 or more. The model correctly said "not enough evidence" | Open. Graph weight 2 gained r05 and r07 and lost r06 |
| 2b | The rule router mislabels some questions (n07, n09, r03, r08, t08 sent to the semantic route) | Rules miss unusual phrasing; accuracy 0.90 on 50 real questions | Documented. No end-to-end effect on dev |
| 2c | Fact-lookup fallback can answer a different question (t05 asked whether two filings agree; it returned one filing's number, status `computed`) | The fallback keys on company, metric and year and ignores the comparison | Found on held-out; open |
| 2d | The scope check treated "Ks" (from "10-Ks") as a proper noun and refused a good answer (t05) | Regex took a fragment of a token | Found on held-out; fixed afterwards (tuned on test; the table above is from before the fix) |
| 2e | t04: the model refused although evidence at rank 2 states the period (2025-01-27 to 2026-01-25); m04: top-5 evidence was all Apple, with nothing on the Climate Pledge 2040 goal; t06: the 119-signatory figure was not in the top-5 evidence; t03: not yet checked | t04 is a 7B model over-abstention; m04 and t06 are retrieval gaps (one fact missing from the top 5) | Open; not fixed |
| 3 | "Profit" mapped to net income in fact lookup | Metric map is hard-coded | Documented |
| 4 | Fact lookup supports 4 metrics only; assets and EPS are not covered by multi-step | Metric lists are hard-coded | Open; m06 predicted to fail |
| 5 | Unitless numbers are accepted as millions | Scale-aware matching | Documented |
| 6 | NLI is brittle on paraphrases and added negations | Model limit | Warning only |
| 7 | Stray symbols in PDF text (`˘25` for a year) | Not repaired; the page filter counts letters only | Open |
| 8 | Code tuned to five companies (name map, split rule) | Hard-coded | Documented |
| 8b | Held-out recall of the router is below plain hybrid (0.67 vs 0.75) | Year-first rule and company filter favour one of two needed facts | Open; multi-step covers the supported kinds |
| 9 | Several fixes came from dev failures (company check, scaled match, year from fact text) | Dev set is small and also tuned on | Held-out test measures it |
| 10 | Wrong-question answers are still shown, with a warning (soft mode) | Chosen trade-off | Documented |

## 8. Limitations

Dev sets are template-built and small (31 answerable), so differences below about 0.05 are noise. Hand grades are mine and use my
gold answers. The wrong-question test is easy (answers about different companies differ in topic) and the wrong-metric set is partly circular.
Timing is from one machine and a few runs. All multi-step questions (dev and held-out) were written with the AI assistant's help, not independently
by me, so the decomposer has not been tested on questions in a stranger's wording. The held-out file has only 13 answerable and 6 unanswerable questions.

## 9. Reproducibility and AI use

See `README.md` for install, data and commands, and `AI_USAGE.md` for how AI was used. Result files are in `experiments/results/`.
