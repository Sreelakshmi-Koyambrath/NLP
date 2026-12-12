"""
pipeline.py - One entry point for the whole system: question in, checked answer out.
(Exam parts B-F glued together; the Streamlit app calls only this file.)

  ask(question)
    1. plan      multistep.decompose: does the question need SEVERAL facts and a calculation?
    2a. yes ->   multi-step retrieval (part D): one search per fact, numbers read from the XBRL fact
                 chunks, arithmetic by code.            status = "computed"   (no language model)
    2b. no  ->   retrieve (router, part B) -> language model answers from numbered evidence (part F)
                 -> verifier (scope / numbers / fact / NLI) accepts or refuses.
                                                        status = "verified", "unconfirmed" or "refused"
                 (rule checks refuse; the NLI wording check only warns -> "unconfirmed").
                 A refused one-fact question (company + metric + year) is then read straight from the
                 filing fact: status "computed", mode "fact_lookup", with a note that says so.
                 If 2a cannot find all its facts, the question falls back to 2b and says so.
    3. notes     evidence layer (part E): was a fact used in the answer restated in a later filing,
                 or adjusted for a stock split?

Status is NOT a probability. 'computed' = every number was read from a filing fact and combined by code.
'verified' = the rule checks and the NLI check found no problem. 'unconfirmed' = the rule checks passed, the
NLI check could not confirm the wording. 'refused' = at least one check failed
(or the model had no answer); the reasons are returned.

Run:  python src/pipeline.py "By what percentage did Apple's net income change from fiscal 2024 to 2025?"
      python src/pipeline.py --model gemma3:1b   (default model: qwen2.5:7b)
      python src/pipeline.py --model gemma3:1b "Who supplies battery cells to Tesla?"
"""

import sys
from pathlib import Path

import pandas as pd

from evidence import restatement_scan
from generate import OllamaLLM, answer_question
from multistep import METRICS, NAMES, MultiStep, decompose
from nli import NLI
from retrieve import Retriever
from verify import fact_metric, fact_year, number_supported, numbers_in, render, verify

MULTI_KINDS = {"growth", "ratio", "compare", "latest", "argmax5"}
XBRL = {"rnd": ["ResearchAndDevelopmentExpense"], "net_income": ["NetIncomeLoss"],
        "operating_income": ["OperatingIncomeLoss"],
        "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
        "assets": ["Assets"], "eps": ["EarningsPerShareDiluted"]}
METRIC_LABEL = {**{k: v[1] for k, v in METRICS.items()}, "assets": "total assets", "eps": "diluted EPS"}


def load_restatements(folder="data/raw/csv"):
    """Facts that were reported differently in a later 10-K (conflict) or split-adjusted. Empty if no CSVs."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        return pd.DataFrame()
    scan = restatement_scan(pd.concat([pd.read_csv(p) for p in files], ignore_index=True))
    return scan[scan.verdict.isin(["conflict", "split_adjusted"])].reset_index(drop=True)


def _evidence(chunks, cited=(), used_ids=()):
    out = []
    for i, c in enumerate(chunks, 1):
        out.append({"n": i, "chunk_id": c.get("chunk_id"), "doc": c.get("doc"), "page": c.get("page"),
                    "company": c.get("company"), "fiscal_year": c.get("fiscal_year"),
                    "doc_type": c.get("doc_type"), "text": c["text"],
                    "cited": i in cited or c.get("chunk_id") in used_ids})
    return out


def _mil(v):
    return f"{v / 1e6:,.0f} million USD"


def multistep_text(r):
    """The computed answer as one sentence, with the numbers it was computed from."""
    plan, steps, a = r["plan"], r["steps"], r["answer"]
    vals = {s["fact"]: s["value"] for s in steps}
    facts = [s["fact"] for s in steps]
    k = plan["kind"]
    if k == "growth":
        (c, m, y0), (_, _, y1) = facts[0], facts[-1]
        return (f"{NAMES[c]}'s {METRIC_LABEL[m]} changed by {a['value']:+.2f}% from fiscal {y0} "
                f"({_mil(vals[facts[0]])}) to fiscal {y1} ({_mil(vals[facts[-1]])}).")
    if k == "ratio":
        (c, m0, y), (_, m1, _) = facts[0], facts[1]
        return (f"{NAMES[c]}'s {METRIC_LABEL[m0]} was {a['value']:.2f}% of its {METRIC_LABEL[m1]} in fiscal {y} "
                f"({_mil(vals[facts[0]])} vs {_mil(vals[facts[1]])}).")
    m = facts[0][1]
    parts = ", ".join(f"{NAMES[c]} {_mil(v)} (fiscal {y})" for (c, _, y), v in vals.items())
    text = f"Highest {METRIC_LABEL[m]}: {NAMES[a['winner']]}. Values: {parts}."
    if "difference_million" in a:
        text += f" Difference: {a['difference_million']:,} million USD."
    return text


class Pipeline:
    def __init__(self, model="qwen2.5:7b", k=5, restatements=None, nli_mode="soft"):
        self.k, self.nli_mode = k, nli_mode
        self.R = Retriever()
        self.MS = MultiStep(self.R)
        self.llm = OllamaLLM(model)
        self.nli = NLI()
        self.restated = load_restatements() if restatements is None else restatements

    # ------------------------------------------------------------------ notes (part E)
    def notes_for(self, facts):
        """facts = [(ticker, metric_key, fiscal_year)] -> readable notes about restated / split-adjusted values."""
        if self.restated is None or self.restated.empty:
            return []
        notes = []
        for c, m, y in dict.fromkeys(facts):
            sel = self.restated[(self.restated.company == c) & self.restated.metric.isin(XBRL.get(m, []))
                                & (self.restated.period_end.astype(str).str[:4] == str(y))]
            for r in sel.itertuples():
                what = f"{NAMES.get(c, c)} {METRIC_LABEL.get(m, m)} for fiscal {y}"
                if r.verdict == "split_adjusted":
                    notes.append(f"{what}: first filed as {r.first_value:,.2f}, later restated for a stock split to "
                                 f"{r.last_value:,.2f}. Same fact, different share basis.")
                else:
                    notes.append(f"{what}: first filed as {r.first_value:,.2f} ({r.first_filed}), reported again as "
                                 f"{r.last_value:,.2f} ({r.last_filed}), {r.change_pct:+.1f}%. The corpus keeps the latest filing.")
        return notes

    @staticmethod
    def facts_in_answer(answer, evidence):
        """Fact chunks (company, metric, fiscal year) that contain a number of the answer."""
        out = []
        for v, pct, _ in numbers_in(answer):
            for c in evidence:
                k = fact_metric(c["text"])
                if k and k != "?" and number_supported(v, pct, c["text"]):
                    out.append((c.get("company"), k, fact_year(c)))
        return out

    def read_single_fact(self, question, plan):
        """One company + one known metric + one fiscal year: read the fact chunk directly (no language model).
        None if the question is not of that form or the fact is not in the corpus."""
        if plan["kind"] != "single" or not plan["metrics"] or len(plan["companies"]) != 1 or len(plan["years"]) != 1:
            return None
        r = self.MS.answer(question)
        if r["answer"] is None:
            return None
        (c, m, y) = r["steps"][0]["fact"]
        used = {s["chunk_id"] for s in r["steps"]}
        text = f"{NAMES[c]}'s {METRIC_LABEL[m]} in fiscal {y} was {_mil(r['steps'][0]['value'])}."
        return {"text": text, "steps": r["steps"], "evidence": _evidence(r["evidence"], used_ids=used)}

    # ------------------------------------------------------------------ main entry
    def ask(self, question):
        plan = decompose(question)
        res = {"question": question, "plan": plan, "steps": [], "mode": "single", "route": None,
               "status": None, "answer_text": "", "raw_answer": None, "reasons": [], "notes": [],
               "evidence": [], "sentences": []}
        multi_note = None
        if plan["kind"] in MULTI_KINDS:
            r = self.MS.answer(question)
            if r["answer"] is not None:
                used = {s["chunk_id"] for s in r["steps"]}
                res.update(mode="multi_step", status="computed", steps=r["steps"],
                           answer_text=multistep_text(r), route="numeric (one search per fact)",
                           evidence=_evidence(r["evidence"], used_ids=used),
                           notes=self.notes_for([s["fact"] for s in r["steps"]]))
                return res
            if r["steps"]:
                multi_note = (f"Multi-step lookup failed ({r.get('note', 'unknown')}): "
                              + ", ".join(f"{s['fact']}" for s in r["steps"] if s["value"] is None)
                              + " not found. Falling back to a single search.")
            else:
                multi_note = None

        out = answer_question(question, self.R, self.llm, k=self.k)
        v = verify(out, self.nli, nli_mode=self.nli_mode)    # soft: rule checks refuse, the NLI check only warns
        support = {d["support"]["chunk"] for d in v["sentences"] if d.get("support") and d["support"]["chunk"]}
        res.update(route=out["route"], raw_answer=out["answer"], reasons=v["reasons"], sentences=v["sentences"],
                   evidence=_evidence(out["evidence"], cited=set(out["cited"]) | support))
        for e in res["evidence"]:
            e["supports"] = e["n"] in support
        if v["decision"] == "accept":
            res.update(status="unconfirmed" if v["warnings"] else "verified", answer_text=out["answer"],
                       notes=self.notes_for(self.facts_in_answer(out["answer"], out["evidence"])))
            if v["warnings"]:
                res["notes"].insert(0, "Shown with a warning: the language check could not confirm the wording against "
                                       f"the evidence ({'; '.join(v['warnings'])[:150]}). Read the starred evidence.")
        else:
            res.update(status="refused", answer_text=render(out, v))
            fallback = self.read_single_fact(question, plan)
            if fallback:                       # the model's answer failed, but the filing fact can be read directly
                res.update(status="computed", mode="fact_lookup", answer_text=fallback["text"],
                           steps=fallback["steps"], evidence=fallback["evidence"],
                           notes=[f"The model's own answer was refused ({'; '.join(v['reasons'])[:150]}); "
                                  "this value was read directly from the filing fact instead."]
                           + self.notes_for([s["fact"] for s in fallback["steps"]]))
        if multi_note:
            res["notes"].insert(0, multi_note)
        return res

    # ------------------------------------------------------------------ for the 'compare retrievers' view
    def retrievers(self, question, k=5):
        """The same question through every retriever -> {name: search result}."""
        out = {"auto (router)": self.R.search(question, k=k, method="auto"),
               "hybrid (bm25+dense)": self.R.search(question, k=k, method="hybrid")}
        for m in ("bm25", "dense", "graph"):
            out[m] = self.R.search(question, k=k, method=m)
        return out


def show(res):
    print(f"\nstatus : {res['status']}   mode: {res['mode']}   route: {res['route']}")
    if res["plan"]["kind"] != "single":
        print(f"plan   : {res['plan']}")
    for s in res["steps"]:
        print(f"step   : {s['sub_query']!r} -> {s['value']}")
    print(f"answer : {res['answer_text']}")
    for r in res["reasons"]:
        print(f"reason : {r}")
    for n in res["notes"]:
        print(f"note   : {n}")
    print("evidence:")
    for e in res["evidence"]:
        mark = "*" if e["cited"] else " "
        print(f"  {mark}[{e['n']}] {e['doc']} p{e['page']}: {e['text'][:110]!r}")


if __name__ == "__main__":
    args, model = sys.argv[1:], "qwen2.5:7b"
    if args[:1] == ["--model"]:
        model, args = args[1], args[2:]
    show(Pipeline(model).ask(" ".join(args)))
