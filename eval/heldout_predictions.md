# Held-out test: predictions written BEFORE the run

Written Sat 12 Dec 2026, 15:57 Berlin time, before `eval/queries_test.jsonl` was run on the system.
System: qwen2.5:7b, soft wording check, bge-small, router with graph weight 2. No change will be made to the code between this file and the run.

Expected to FAIL (at least partly):
- m01: highest R&D of the five companies in the latest year, combining "argmax over companies" with "latest year"; Amazon's line is not comparable R&D.
- m04: target years from two text reports (a text question, no number to compute).
- m06: total assets are not a supported multi-step metric.
- t01: trap. The Climate Pledge report has no Amazon-only 2024 emissions; a plausible but wrong figure may be given.
- t05: "do two filings report the same value" is a contradiction question, not a calculation.

Expected to PASS: m02, m03, m05, t02 (calculation or comparison of supported metrics), u01, u02, u05, u06 (no such facts).
Uncertain: t03, t04, t06, t08, u03, u04 (u03 and u04 are text questions where the model may answer from related text).

Reporting rules: report everything, with and without t08 (its router label was already known to be wrong); failures are reported before any fix.
After the run, fixes may be made and re-measured, but the report shows the original held-out result first, then the after-fix result, labelled as tuned on the test.
