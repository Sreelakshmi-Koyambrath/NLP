"""
make_text_nli_pairs.py - NLI test on REAL sentences from the sustainability reports.

Part C tested numbers in structured facts. Part E needs text claims ("reduced emissions by 55%").
Premise = a real sentence. Hypothesis, label by construction:
  contra_pct    same sentence, ONE percentage changed by >= 15 points            -> contradiction
  contra_year   same sentence, ONE past-year ("in 2024") moved by 3 years        -> contradiction
  neutral       a different sentence from the same company's reports             -> neutral
  entail_copy   the sentence itself (a control: a working model must get this)   -> entailment
Honest limits: the mutation is mechanical, some results read oddly, and a few sentences may
not be strictly contradicted by the change (for example "up to 55%"). Gold labels are
therefore a close approximation, not perfect. The same file is used for every model.

Run:  python eval/make_text_nli_pairs.py -> eval/nli_text_pairs.jsonl
"""

import json
import random
import re
import sys

sys.path.insert(0, "src")

random.seed(5)
N = 40
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
PCT = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s?%")
YEAR = re.compile(r"\b(?:in|since|during|of)\s+((?:19|20)\d\d)\b", re.I)


def sentences(text):
    text = re.sub(r"\s+", " ", text)
    for s in SPLIT.split(text):
        w = len(s.split())
        if 8 <= w <= 55 and "Table of Contents" not in s and sum(c.isdigit() for c in s) < 25:
            yield s.strip()


def mutate_pct(s):
    found = PCT.findall(s)
    if len(found) != 1:
        return None
    v = float(found[0])
    options = [x for x in (v - 30, v + 30, v - 20, v + 20, v - 15, v + 15) if 1 <= x <= 99]
    if not options:
        return None
    new = random.choice(options)
    new_txt = f"{new:.0f}" if "." not in found[0] else f"{new:.1f}"
    return PCT.sub(lambda m: m.group(0).replace(found[0], new_txt), s, count=1)


def mutate_year(s):
    found = YEAR.findall(s)
    if len(found) != 1 or re.search(r"\bby (?:19|20)\d\d\b", s, re.I):
        return None
    y = int(found[0])
    new = y - 3 if y - 3 >= 2000 and random.random() < 0.5 else y + 3
    return s.replace(found[0], str(new), 1)


def build(chunks):
    by_company = {}
    for c in chunks:
        if c["doc_type"] == "sustainability_report":
            by_company.setdefault(c["company"], []).extend(
                (s, c["chunk_id"]) for s in sentences(c["text"]))
    seen = set()                                    # chunks overlap by 40 words: keep each sentence once
    for co in by_company:
        by_company[co] = [(s, cid) for s, cid in by_company[co] if not (s in seen or seen.add(s))]
    pool = [(co, s, cid) for co, items in by_company.items() for s, cid in items]
    random.shuffle(pool)
    rows = []

    def add(kind, label, premise, hyp, company):
        rows.append({"id": f"{kind}_{sum(r['type'] == kind for r in rows) + 1:02d}", "type": kind,
                     "label": label, "premise": premise, "hypothesis": hyp, "company": company})

    for co, s, cid in pool:
        if sum(r["type"] == "contra_pct" for r in rows) < N and (h := mutate_pct(s)):
            add("contra_pct", "contradiction", s, h, co)
        elif sum(r["type"] == "contra_year" for r in rows) < N and (h := mutate_year(s)):
            add("contra_year", "contradiction", s, h, co)
    for co, s, cid in pool:
        if sum(r["type"] == "entail_copy" for r in rows) >= 20 and sum(r["type"] == "neutral" for r in rows) >= N:
            break
        if sum(r["type"] == "entail_copy" for r in rows) < 20:
            add("entail_copy", "entailment", s, s, co)
        others = [(s2, c2) for s2, c2 in by_company[co] if c2 != cid]
        if others and sum(r["type"] == "neutral" for r in rows) < N:
            add("neutral", "neutral", s, random.choice(others)[0], co)
    return rows


if __name__ == "__main__":
    from store import connect, load_chunks
    rows = build(load_chunks(connect()))
    with open("eval/nli_text_pairs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(rows), "pairs", dict(Counter(r["type"] for r in rows)))
    for kind in ("contra_pct", "contra_year", "neutral"):
        r = next((x for x in rows if x["type"] == kind), None)
        if r:
            print(f"\n[{kind}] {r['label']}\n  premise:    {r['premise'][:200]}\n  hypothesis: {r['hypothesis'][:200]}")
