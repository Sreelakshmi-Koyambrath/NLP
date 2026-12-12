"""
verifier_experiment.py - Part F: does the verifier stop wrong answers without refusing good ones?

Questions (DEV only): answerable = the numeric, relationship, semantic and dev-extra questions;
unanswerable = eval/queries_unanswerable_dev.jsonl.
The language model answers each question ONCE (answers are cached in
experiments/results/f_answers_<model>.jsonl, so verifier settings can be compared offline).
  Columns: *_answered = shown to the user (with or without a warning); *_clean = shown WITHOUT a warning;
  wrong_*_accepted = shown without a warning; wrong_swap_shown = shown at all. 'soft' = NLI only warns.
Verifier settings (ablation): none | scope | numbers | nli_* | all_old | all | all_strict
  (all = scope + numbers + NLI on 40-word windows with 'we'->company name + repair of wrong citations)
Synthetic wrong answers (the model's own answers, corrupted): wrong_number = first number +10%,
  wrong_metric = the answer's number replaced by another fact of the retrieved evidence (other metric or year)
  wrong_swap = the text answer of a question about a different company (wrong by construction). A good verifier refuses these: *_accepted should be ~0.

Metrics
  answerable:   answered           = share where the system gave an answer (not refused)
                cites_gold_chunk   = answered AND a cited chunk contains the gold evidence
                answered_without_citation = answered, but the model cited nothing
  unanswerable: answered           = share where the system answered anyway (hallucination)
Neither is 'accuracy': cites_gold_chunk checks the citation, not the answer's wording.
verifier_cases_<model>.csv has the full answers and an empty correct_YN column: hand-grade it.
all = no citation required (checks against everything the model saw); all_strict = must cite.

Run:  python experiments/verifier_experiment.py [--model qwen2.5:3b] [--theta 0.5]
Output: experiments/results/verifier_results_<model>.csv, verifier_cases_<model>.csv
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "eval")
from check_queries import chunk_matches, load_queries  # noqa: E402
from generate import OllamaLLM, answer_question  # noqa: E402
from nli import NLI  # noqa: E402
from retrieve import Retriever, parse_query  # noqa: E402
from verify import corrupt_number, fact_metric, fact_year, numbers_in, question_metrics, verify  # noqa: E402

args = sys.argv[1:]
model = args[args.index("--model") + 1] if "--model" in args else "qwen2.5:3b"
theta = float(args[args.index("--theta") + 1]) if "--theta" in args else 0.5

ANSWERABLE = ["eval/queries_numeric.jsonl", "eval/queries_relationship.jsonl",
              "eval/queries_semantic.jsonl", "eval/queries_dev_extra.jsonl"]
answerable = [q for q in load_queries(ANSWERABLE) if q["groups"]]
unanswerable = load_queries(["eval/queries_unanswerable_dev.jsonl"])
questions = [(q, True) for q in answerable] + [(q, False) for q in unanswerable]

cache = Path(f"experiments/results/f_answers_{model.replace(':', '_')}.jsonl")
outs = {}
if cache.exists():
    for line in open(cache, encoding="utf-8"):
        o = json.loads(line)
        outs[o["id"]] = o
if len(outs) < len(questions):
    R, llm = Retriever(), OllamaLLM(model)
    for q, _ in questions:
        if q["id"] not in outs:
            o = answer_question(q["question"], R, llm)
            o["id"] = q["id"]
            outs[q["id"]] = o
            print(f"{q['id']}: {o['answer'][:90]!r}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        for o in outs.values():
            f.write(json.dumps(o) + "\n")

nli = NLI()
SC, NU, NL = "scope", "numbers", "nli"
# name: (checks, verify() options).  'old' = first version (3 best sentences, no repair)
SETTINGS = {
    "none":        ((), {}),
    "scope":       ((SC,), {}),
    "numbers":     ((NU,), {"repair": False}),
    "nli_best3":   ((NL,), {"premise": "best3", "repair": False}),
    "nli_windows": ((NL,), {"premise": "windows", "repair": False}),
    "nli_named":   ((NL,), {"premise": "windows_named", "repair": False}),
    "all_old":     ((SC, NU, NL), {"premise": "best3", "repair": False}),
    "all":         ((SC, NU, NL), {"premise": "windows_named", "repair": True}),
    "fact":        (("fact",), {}),
    "all_fact":    ((SC, NU, "fact", NL), {"premise": "windows_named", "repair": True}),
    "no_nli":      ((SC, NU, "fact"), {"repair": True}),
    "soft":        ((SC, NU, "fact", NL), {"premise": "windows_named", "repair": True, "nli_mode": "soft"}),
    "all_strict":  ((SC, NU, NL), {"premise": "windows_named", "repair": False, "require_citation": True}),
}

# Synthetic WRONG answers, built from the model's own answers (the dev refusal set is too easy to test the verifier):
#   wrong_number: same answer, first number +10%        -> must be refused
#   wrong_swap:   text answer taken from another question, same evidence and question -> must be refused
good = [(q, outs[q["id"]]) for q, is_ans in questions if is_ans and not outs[q["id"]]["abstained"]]
wrong_number, wrong_swap = [], []
for q, o in good:
    t = corrupt_number(o["answer"])
    if t:
        wrong_number.append({**o, "answer": t})
# swap: the answer to a question about a DIFFERENT company, so it is wrong by construction
comp = lambda q: set(parse_query(q["question"])["companies"])          # noqa: E731
texty = [(q, o) for q, o in good if not numbers_in(o["answer"]) and comp(q)]
for q, o in texty:
    for q2, o2 in texty:
        if comp(q2).isdisjoint(comp(q)):
            wrong_swap.append({**o, "answer": re.sub(r"\[\d+\]", "", o2["answer"]), "from": q2["id"]})


# wrong_metric: the answer's number replaced by the value of ANOTHER fact in the retrieved evidence
# (another metric or another fiscal year) -> the number IS in the evidence, but it answers a different question
wrong_metric = []
FACT_VALUE = re.compile(r"reported .+? of (-?[\d,]+\.\d+) ")
for q, o in good:
    qm, qy = question_metrics(q["question"]), set(parse_query(q["question"])["years"])
    if not numbers_in(o["answer"]) or not qm:
        continue
    for c in o["evidence"]:
        m = FACT_VALUE.search(c["text"])
        if not m or (fact_metric(c["text"]) in qm and (not qy or fact_year(c) in qy)):
            continue                                  # this chunk IS the right fact: skip
        t = corrupt_number(o["answer"], m.group(1))
        if t and m.group(1) not in o["answer"]:
            wrong_metric.append({**o, "answer": t})


def run(o, name, checks, opts, th=None):
    if not checks:
        return "abstain" if o["abstained"] else "accept", [], []
    v = verify(o, nli, checks=checks, theta=theta if th is None else th, **opts)
    return v["decision"], v["reasons"], v["warnings"]


def clean(r):
    """Shown WITHOUT a warning."""
    return r[0] == "accept" and not r[2]


rows, cases = [], []
for name, (checks, opts) in SETTINGS.items():
    a_ans = a_cites_gold = a_uncited = u_ans = a_clean = u_clean = 0
    for q, is_ans in questions:
        o = outs[q["id"]]
        r = run(o, name, checks, opts)
        dec, reasons = r[0], r[1] + [f"(warning) {w}" for w in r[2]]
        answered = dec == "accept"
        if is_ans:
            cites_gold = answered and any(chunk_matches(o["evidence"][n - 1], g)
                                          for n in o["cited"] for g in q["groups"])
            a_ans += answered
            a_clean += clean(r)
            a_cites_gold += cites_gold
            a_uncited += answered and not o["cited"]
        else:
            u_ans += answered
            u_clean += clean(r)
        if name in ("none", "all_fact", "soft"):
            cases.append({"setting": name, "id": q["id"], "answerable": is_ans, "answered": answered,
                          "question": q["question"], "gold_answer": q.get("answer", ""),
                          "model_answer": o["answer"], "cited": len(o["cited"]),
                          "reasons": "; ".join(reasons), "correct_YN": ""})
    wn = sum(clean(run(o, name, checks, opts)) for o in wrong_number)
    wsr = [run(o, name, checks, opts) for o in wrong_swap]
    ws = sum(clean(r_) for r_ in wsr)
    ws_shown = sum(r_[0] == "accept" for r_ in wsr)
    wm = sum(clean(run(o, name, checks, opts)) for o in wrong_metric)
    na, nu = len(answerable), len(unanswerable)
    rows.append({"verifier": name, "answerable_answered": round(a_ans / na, 2), "answerable_clean": round(a_clean / na, 2),
                 "cites_gold_chunk": round(a_cites_gold / na, 2), "answered_without_citation": round(a_uncited / na, 2),
                 "unanswerable_answered": round(u_ans / nu, 2), "unanswerable_clean": round(u_clean / nu, 2),
                 "wrong_number_accepted": round(wn / max(len(wrong_number), 1), 2),
                 "wrong_swap_accepted": round(ws / max(len(wrong_swap), 1), 2),
                 "wrong_swap_shown": round(ws_shown / max(len(wrong_swap), 1), 2),
                 "wrong_metric_accepted": round(wm / max(len(wrong_metric), 1), 2)})
res = pd.DataFrame(rows)
print(f"\nmodel {model}, NLI theta {theta}: {len(answerable)} answerable, {len(unanswerable)} unanswerable, "
      f"{len(wrong_number)} wrong-number, {len(wrong_swap)} wrong-swap and {len(wrong_metric)} wrong-metric synthetic answers")
print(res.to_string(index=False))
tag = model.replace(":", "_")
res.to_csv(f"experiments/results/verifier_results_{tag}.csv", index=False)
pd.DataFrame(cases).to_csv(f"experiments/results/verifier_cases_{tag}.csv", index=False)
bad = [c for c in cases if c["setting"] == "all_fact" and ((not c["answerable"] and c["answered"]) or (c["answerable"] and not c["answered"]))]
print(f"\ncases where the full verifier ('all_fact') is wrong ({len(bad)}):")
for c in bad:
    kind = "ANSWERED an unanswerable" if not c["answerable"] else "REFUSED an answerable"
    print(f"  {c['id']} {kind}: {c['question'][:70]}\n      answer: {c['model_answer'][:90]!r}  reasons: {c['reasons'][:100]}")


def show_accepted(label, items, name="all", n=8):
    checks, opts = SETTINGS[name]
    acc = [o for o in items if run(o, name, checks, opts)[0] == "accept"]
    print(f"\n{label} accepted by '{name}': {len(acc)} of {len(items)}")
    for o in acc[:n]:
        print(f"  {o['id']}{' <- answer of ' + o['from'] if 'from' in o else ''}: {o['question'][:60]}\n"
              f"      wrong answer: {o['answer'][:120]!r}")


show_accepted("wrong_number", wrong_number)
show_accepted("wrong_swap", wrong_swap)
show_accepted("wrong_metric", wrong_metric, "all")
show_accepted("wrong_metric", wrong_metric, "all_fact")

print("\ntheta sweep for 'all_fact' (rule: highest answered with all wrong rates <= 0.10):")
checks, opts = SETTINGS["all_fact"]
na = len(answerable)
for th in (0.3, 0.5, 0.7, 0.9):
    ans = sum(run(outs[q["id"]], "all_fact", checks, opts, th)[0] == "accept" for q, is_ans in questions if is_ans) / na
    wn = sum(run(o, "all_fact", checks, opts, th)[0] == "accept" for o in wrong_number) / max(len(wrong_number), 1)
    ws = sum(run(o, "all_fact", checks, opts, th)[0] == "accept" for o in wrong_swap) / max(len(wrong_swap), 1)
    wm = sum(run(o, "all_fact", checks, opts, th)[0] == "accept" for o in wrong_metric) / max(len(wrong_metric), 1)
    print(f"  theta {th}: answered {ans:.2f}  wrong_number {wn:.2f}  wrong_swap {ws:.2f}  wrong_metric {wm:.2f}")
