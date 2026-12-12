"""
intent_data.py - Training questions for the intent classifier (exam part C).

Task: read a question, predict its ROUTE: numeric / relationship / semantic.
This is the learned replacement for the rule-based router in retrieve.py.

Why generated data: we need hundreds of labelled questions and must NOT use the
50 evaluation questions for training (that would be cheating on the test).
So questions are built from templates x companies x metrics x topics, with many
different phrasings. The label comes from the template, not from the router.

HONEST LIMIT: templates are written by us, so a model can score ~100% on a split
of this data just by learning our templates. The real test is the 50 real
evaluation questions (eval/intent_labels.csv), which are never used for training.

Run:  python src/intent_data.py        -> data/intent/{train,val}.jsonl
"""

import json
import random
from pathlib import Path

random.seed(7)

COMPANIES = ["Apple", "Microsoft", "NVIDIA", "Tesla", "Amazon", "AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]
YEARS = ["2023", "2024", "2025", "2026", "FY2024", "FY2025", "fiscal 2025", "fiscal year 2026"]
METRICS = ["net income", "revenue", "total revenue", "net sales", "operating income", "R&D expense",
           "research and development spending", "total assets", "diluted EPS", "earnings per share",
           "profit", "operating profit"]
RELS = ["suppliers", "manufacturers", "competitors", "customers", "partners", "investors"]
REL_VERBS = ["supplies", "manufactures chips for", "competes with", "buys from", "partners with",
             "invested in", "acquired", "fabricates for", "sells to"]
TOPICS = ["carbon neutrality goals", "renewable energy use", "water usage in data centers",
          "waste reduction", "recycling of devices", "supplier code of conduct",
          "responsible sourcing of minerals", "energy efficiency of AI hardware",
          "scope 3 emissions", "employee safety programs", "diversity and inclusion",
          "climate risk disclosures", "circular economy efforts", "packaging materials",
          "the risks of supply chain disruption", "export control risks", "competition in its markets",
          "its approach to AI ethics", "human rights due diligence", "its net zero target",
          "battery recycling", "its sustainability strategy", "data privacy practices",
          "environmental impact of its products", "its plans for clean electricity"]


def pick(xs):
    return random.choice(xs)


def numeric():
    c, y, m, c2 = pick(COMPANIES), pick(YEARS), pick(METRICS), pick(COMPANIES)
    t = [f"What was {c}'s {m} in {y}?", f"{c} {m} {y}", f"How much {m} did {c} report for {y}?",
         f"Compare {c} and {c2} {m} in {y}.", f"What is the percentage growth in {c}'s {m} from {pick(YEARS)} to {y}?",
         f"Which company had the highest {m} in {y}?", f"Give me {c}'s {m}.", f"{c} reported {m} of how many dollars in {y}?",
         f"How did {c}'s {m} change between {pick(YEARS)} and {y}?", f"What were {c}'s {m} for {y} in millions?",
         f"Calculate {c}'s {m} divided by revenue for {y}.", f"By how much did {m} rise at {c} in {y}?",
         f"Tell me the {m} of {c} in {y}", f"what is {c} {m} fy{y[-2:]}", f"Was {c}'s {m} higher than {c2}'s in {y}?",
         f"Total {m} for {c}, {y}, in USD?", f"How large was {c}'s {m} last fiscal year?"]
    return pick(t)


def relationship():
    c, c2, r, v = pick(COMPANIES[:5]), pick(COMPANIES[:5]), pick(RELS), pick(REL_VERBS)
    t = [f"Who are {c}'s {r}?", f"Which companies are {c}'s main {r}?", f"Who {v} {c}?",
         f"Which companies does {c} list as {r}?", f"What companies are named as {r} of {c}?",
         f"Name the {r} of {c}.", f"Who supplies chips to {c}?", f"Which firms manufacture {c}'s products?",
         f"What company did {c} acquire?", f"Which media company did {c} buy?",
         f"Who are the competitors of {c}?", f"Which foundries make {c}'s GPUs?",
         f"What companies does {c} compete with in cloud services?", f"Who invested in {c}?",
         f"Which {r} are mentioned for both {c} and {c2}?", f"Who does {c} rely on for manufacturing?",
         f"Which companies partner with {c}?", f"What vendors does {c} depend on?",
         f"Who are the major customers of {c}?", f"which suppliers does {c} name in its annual report"]
    return pick(t)


def semantic():
    c, tp = pick(COMPANIES[:5]), pick(TOPICS)
    t = [f"How does {c} approach {tp}?", f"What does {c} say about {tp}?", f"Describe {c}'s {tp}.",
         f"What is {c}'s goal for {tp} and by when?", f"Explain {tp} at {c}.",
         f"How is {c} addressing {tp}?", f"What commitments has {c} made on {tp}?",
         f"Summarise what {c} reports about {tp}.", f"Why does {c} consider {tp} important?",
         f"What steps is {c} taking regarding {tp}?", f"How does {c} manage {tp} in its operations?",
         f"What are the main points of {c}'s report on {tp}?", f"Does {c} have a policy on {tp}?",
         f"What risks does {c} describe related to {tp}?", f"How does {c} describe {tp}?",
         # hard negatives: contain relation or metric words but ask about meaning
         f"How does {c} ensure responsible sourcing with its suppliers?",
         f"How does {c} describe competition in its markets?",
         f"What does {c} expect from suppliers on emissions?",
         f"How does {c} explain the drivers behind its revenue trend?",
         f"What does {c} say about how it recognises revenue?"]
    return pick(t)


def build(n_per_class=330):
    seen, rows = set(), []
    for label, fn in [("numeric", numeric), ("relationship", relationship), ("semantic", semantic)]:
        tries = 0
        while sum(r["label"] == label for r in rows) < n_per_class and tries < 20000:
            tries += 1
            q = fn()
            if q.lower() in seen:
                continue
            seen.add(q.lower())
            rows.append({"question": q, "label": label})
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = build()
    cut = int(0.8 * len(rows))
    out = Path("data/intent")
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", rows[:cut]), ("val", rows[cut:])]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
        counts = {l: sum(r["label"] == l for r in part) for l in ("numeric", "relationship", "semantic")}
        print(name, len(part), counts)
    for r in rows[:6]:
        print(r)
