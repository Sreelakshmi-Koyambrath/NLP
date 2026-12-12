"""
refusal_diagnosis.py - Why does the verifier refuse answers that look right? (Part F, diagnosis)

Reads the cached model answers (no LLM calls). For every answer the full verifier refuses, it prints
why, and tests three guesses:
  1. NLI cases: is the premise the problem?  It scores the answer against
       - the premise verify.py builds today (3 best 'sentences' per chunk)
       - the best 40-word window of the chunks the answer cites (or all chunks if none cited)
       - the best 40-word window of ALL retrieved chunks
     If the window score is high and today's is low, the premise selection is the bug, not the model.
  2. number cases: is the number in ANY retrieved chunk? (then the model cited the wrong chunk)
  3. scope cases: which companies do the retrieved chunks belong to?

Run:  python experiments/refusal_diagnosis.py [--cache experiments/results/f_answers_qwen2.5_3b.jsonl]
"""

import json
import re
import sys

sys.path.insert(0, "src")
from generate import cited_numbers  # noqa: E402
from nli import NLI  # noqa: E402
from verify import best_sentences, number_supported, numbers_in, sentences_of, verify  # noqa: E402

args = sys.argv[1:]
cache = args[args.index("--cache") + 1] if "--cache" in args else "experiments/results/f_answers_qwen2.5_3b.jsonl"
outs = [json.loads(line) for line in open(cache, encoding="utf-8")]
nli = NLI()


def windows(text, size=40):
    """Sentences; long run-on pieces (PDF bullets, tables) are cut into overlapping 40-word windows."""
    out = []
    for s in sentences_of(re.sub(r"\s+", " ", text)):
        w = s.split()
        if len(w) <= size:
            out.append(s)
        else:
            out += [" ".join(w[i:i + size]) for i in range(0, len(w), size // 2)]
    return out


def best_window(chunks, claim):
    wins = [w for c in chunks for w in windows(c["text"])]
    if not wins:
        return 0.0, ""
    res = nli.predict([(w, claim) for w in wins])
    k = max(range(len(wins)), key=lambda i: res[i]["probs"].get("entailment", 0.0))
    return res[k]["probs"].get("entailment", 0.0), wins[k]


for o in outs:
    if o["abstained"]:
        continue
    v = verify(o, nli)
    if v["decision"] == "accept":
        continue
    ev = o["evidence"]
    used = [ev[n - 1] for n in o["cited"] if 1 <= n <= len(ev)] or ev
    claim = re.sub(r"\[\d+\]", "", o["answer"]).strip()
    print(f"\n{o['id']}  {o['question'][:80]}\n  answer: {claim[:150]!r}\n  reason: {'; '.join(v['reasons'])[:150]}")
    if any(r.startswith("NLI") for r in v["reasons"]):
        premise = " ".join(best_sentences(c["text"], claim) for c in used)
        p_now = nli.predict([(premise, claim)])[0]["probs"].get("entailment", 0.0)
        p_used, w_used = best_window(used, claim)
        p_all, w_all = best_window(ev, claim)
        print(f"  NLI today p={p_now:.2f} (premise {len(premise.split())} words) | best window in used chunks p={p_used:.2f}"
              f" | in all chunks p={p_all:.2f}")
        print(f"  best window: {(w_all if p_all >= p_used else w_used)[:200]!r}")
    if any(r.startswith("number") for r in v["reasons"]):
        for val, pct, _ in numbers_in(claim):
            hits = [i + 1 for i, c in enumerate(ev) if number_supported(val, pct, c["text"])]
            print(f"  number {val:,.2f} is in retrieved chunk(s) {hits or 'NONE'}; model cited {o['cited'] or 'nothing'}")
    if any(r.startswith("scope") for r in v["reasons"]):
        print(f"  retrieved chunk companies: {[c['company'] for c in ev]}, cited: {o['cited'] or 'nothing'}")
