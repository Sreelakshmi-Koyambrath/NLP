"""
multistep.py - Multi-step retrieval for questions that need SEVERAL facts. (Exam part D.)

  "By what percentage did Apple's net income change from fiscal 2024 to 2025?"
  needs 2 facts + a calculation. One search for the whole question rarely returns both.

Pipeline:
  1. DECOMPOSE  (rules) question -> plan: operation + list of facts to find
                        fact = (company, metric, fiscal year)
                        "most recent fiscal year" is resolved first from the document
                        metadata (latest 10-K per company): a DEPENDENT step.
  2. RETRIEVE   one sub-query per fact -> the normal Retriever (route: numeric, company filter)
  3. READ       pick the XBRL fact chunk for that company+metric+year, parse the number
  4. COMPUTE    growth / compare / ratio / argmax -> answer
Every step is kept in 'steps' so the UI can show the plan and the evidence.

Limits (also for the report): rules only know 4 metrics and 5 companies; one operation
per question; numbers come from XBRL fact chunks only (10-K tables are not parsed).
"""

import re

from retrieve import parse_query

NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "TSLA": "Tesla", "AMZN": "Amazon"}
ALL = list(NAMES)

# metric key -> regex on the QUESTION, words for the sub-query, regex on the FACT sentence
METRICS = {
    "rnd": (r"research and development|r&d", "research and development (R&D) expense",
            r"research and development"),
    "net_income": (r"net income|net profit|profit|net earnings", "net income", r"net income"),
    "operating_income": (r"operating income|operating profit|income from operations",
                         "operating income", r"operating income"),
    "revenue": (r"revenues?|net sales|sales", "revenue", r"revenue"),
}


def find_metrics(q):
    """Metric keys in order of appearance (each once)."""
    hits = []
    for key, (pat, _, _) in METRICS.items():
        m = re.search(pat, q, re.I)
        if m:
            hits.append((m.start(), key))
    if "net_income" in [k for _, k in hits] and "operating_income" in [k for _, k in hits]:
        pass                                              # both present is legitimate
    return [k for _, k in sorted(hits)]


def decompose(question):
    """-> plan dict: kind, companies, metrics, years, latest"""
    q = question.lower()
    p = parse_query(question)
    companies = p["companies"]
    if re.search(r"\b(five|all|each)\b[^.?]{0,25}compan", q):
        companies = ALL[:]
    metrics = find_metrics(question)
    years = sorted(set(p["years"]))
    latest = bool(re.search(r"most recent|latest|last fiscal", q))

    if len(metrics) >= 2 and len(companies) == 1 and re.search(r"percent|ratio|share of", q):
        kind = "ratio"
    elif len(companies) == 1 and len(years) >= 2:
        kind = "growth"
    elif len(companies) >= 3:
        kind = "argmax5"
    elif len(companies) == 2:
        kind = "latest" if latest else "compare"
    else:
        kind = "single"
    return {"kind": kind, "companies": companies, "metrics": metrics, "years": years, "latest": latest}


def facts_needed(plan, latest_year):
    """plan -> list of (company, metric, fiscal_year). latest_year(company) resolves 'most recent'."""
    k, cs, ms, ys = plan["kind"], plan["companies"], plan["metrics"], plan["years"]
    if not ms:
        return []
    if k == "growth" and len(ys) >= 2:
        return [(cs[0], ms[0], ys[0]), (cs[0], ms[0], ys[-1])]
    if k == "ratio" and ys:
        return [(cs[0], ms[0], ys[0]), (cs[0], ms[1], ys[0])]
    if k in ("compare", "argmax5") and ys:
        return [(c, ms[0], ys[0]) for c in cs]
    if k == "latest":
        return [(c, ms[0], str(latest_year(c))) for c in cs]
    if k == "single" and cs and ys:
        return [(cs[0], ms[0], ys[0])]
    return []


class MultiStep:
    def __init__(self, retriever):
        self.R = retriever

    def latest_year(self, company):
        """Dependent step 1: newest fiscal year of a 10-K for this company in the corpus."""
        yrs = [c["fiscal_year"] for c in self.R.bm25.chunks
               if c["company"] == company and c["doc_type"] == "10-K" and c["fiscal_year"]]
        return max(yrs) if yrs else None

    def read_fact(self, hits, company, metric, year):
        """First XBRL fact chunk that is this company + metric + fiscal year -> (hit, value)."""
        mpat = METRICS[metric][2]
        for h in hits:
            if (h["doc_type"] == "financial_data" and h["company"] == company
                    and re.search(rf"in fiscal year {year} \(", h["text"])
                    and re.search(mpat, h["text"], re.I)):
                m = re.search(r" of (-?[\d,]+\.\d+) USD", h["text"])
                if m:
                    return h, float(m.group(1).replace(",", ""))
        return None, None

    def answer(self, question, k=30, budget=10):
        plan = decompose(question)
        facts = facts_needed(plan, self.latest_year)
        steps, values, evidence = [], {}, []
        per = max(1, budget // max(1, len(facts)))
        for c, m, y in facts:
            sub = f"{NAMES[c]} {METRICS[m][1]} fiscal year {y}"
            res = self.R.search(sub, k=k, method="auto")
            hit, value = self.read_fact(res["hits"], c, m, y)
            steps.append({"sub_query": sub, "fact": (c, m, y), "route": res["route"],
                          "value": value, "chunk_id": hit["chunk_id"] if hit else None})
            values[(c, m, y)] = value
            evidence += res["hits"][:per]
        out = {"question": question, "plan": plan, "steps": steps, "answer": None,
               "evidence": _dedupe(evidence)}
        if not facts or any(v is None for v in values.values()):
            out["note"] = "missing fact" if facts else "question type not supported"
            return out
        vs = list(values.values())
        k_ = plan["kind"]
        if k_ == "growth":
            out["answer"] = {"value": round((vs[1] - vs[0]) / abs(vs[0]) * 100, 2), "unit": "percent"}
        elif k_ == "ratio":
            out["answer"] = {"value": round(vs[0] / vs[1] * 100, 2), "unit": "percent"}
        elif k_ in ("compare", "latest", "argmax5"):
            by = {f[0]: v for f, v in values.items()}
            win = max(by, key=by.get)
            out["answer"] = {"winner": win}
            if len(by) == 2:
                out["answer"]["difference_million"] = round(abs(vs[0] - vs[1]) / 1e6)
            if k_ == "latest":
                out["answer"]["years"] = {f[0]: int(f[2]) for f in values}
        elif k_ == "single":
            out["answer"] = {"value_million": round(vs[0] / 1e6)}
        return out


def _dedupe(hits):
    seen, out = set(), []
    for h in hits:
        if h["chunk_id"] not in seen:
            seen.add(h["chunk_id"])
            out.append({**h, "rank": len(out) + 1})
    return out


if __name__ == "__main__":
    import sys
    from retrieve import Retriever
    r = MultiStep(Retriever()).answer(" ".join(sys.argv[1:]))
    print("plan  :", r["plan"])
    for s in r["steps"]:
        print("step  :", s)
    print("answer:", r["answer"], r.get("note", ""))
