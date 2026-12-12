"""
verify.py - Check a generated answer against its evidence, or ABSTAIN. (Exam part F, step 2.)

The generator (generate.py) can still make things up. This verifier looks at the answer
sentence by sentence and accepts it only if three checks pass:

  scope    the question's company, fiscal year and named entities appear in the cited evidence
           (catches: asked FY2026, evidence only has FY2025; asked about a firm not in the corpus)
  numbers  every number in the answer is found in a cited chunk (scale-aware: 112,010 million
           = 112,010,000,000.00; years are checked by 'scope')   -> rule, no model
  fact     (optional) a number must come from the fact about the question's metric and fiscal year,
           not from another metric or year that happens to have the same value
  nli      every sentence WITHOUT numbers is entailed by the best-matching sentences of the
           cited chunk (small NLI model; threshold theta). nli_mode="hard": a failure refuses the answer;
           nli_mode="soft": a failure only adds a warning (the answer is shown as 'unconfirmed')

Each check can be switched off by name, so the experiment can show what each one adds.
"""

import re

from generate import NO_ANSWER, cited_numbers
from retrieve import parse_query

SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
NUMBER = re.compile(r"(-?)\$?\s?(\d[\d,]*(?:\.\d+)?)(\s?%|\s+(?:thousand|million|billion|trillion))?", re.I)
QUESTION_WORDS = {"What", "Which", "Who", "Whom", "How", "When", "Where", "Why", "Does", "Do", "Did", "Is",
                  "Are", "Was", "Were", "Compare", "Name", "List", "Give", "Tell", "FY", "Fiscal", "In",
                  "The", "A", "An", "Of", "By", "From", "For", "Between", "Describe", "Explain"}

_sentencizer = None


def sentences_of(text):
    """Rule-based sentence split; keeps 'USD.' from splitting inside 112,010.00. Citation-only
    pieces are merged into the previous sentence."""
    global _sentencizer
    # "... USD. [1]" would be cut inside the marker ("[" | "1]"): move markers before the full stop
    text = re.sub(r"\s*([.!?])\s*((?:\[\d+\]\s*)+)", lambda m: " " + m.group(2).strip() + m.group(1) + " ", text)
    if _sentencizer is None:
        import spacy
        _sentencizer = spacy.blank("en")
        _sentencizer.add_pipe("sentencizer")
    pieces = [s.text.strip() for s in _sentencizer(text).sents if s.text.strip()]
    out = []
    for p in pieces:
        if re.fullmatch(r"(\[\d+\]\s*)+\.?", p) and out:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def numbers_in(text):
    """-> [(value, is_percent, is_year)] with scale words applied ('112,010 million' -> 1.1201e11)."""
    out = []
    for m in NUMBER.finditer(re.sub(r"\[\d+\]", " ", text)):
        raw, tail = m.group(2), (m.group(3) or "").strip().lower()
        v = float(raw.replace(",", "")) * SCALE.get(tail, 1)
        v = -v if m.group(1) else v
        pct = tail == "%"
        year = not pct and not tail and "," not in raw and "." not in raw and 1990 <= v <= 2100
        small = not pct and not tail and v == int(v) and abs(v) <= 10          # "top 5", "3 sentences"
        if not year and not small:
            out.append((v, pct, year))
    return out


def number_supported(value, pct, chunk_text):
    """The answer's number appears in the chunk, directly or as a table value in thousands/millions/billions."""
    for c, c_pct, _ in numbers_in(chunk_text):
        if pct and c_pct and abs(value - c) <= 0.05:
            return True
        if not pct:
            for s in (1, 1e3, 1e6, 1e9):
                if abs(value - c * s) <= 0.005 * abs(value) + 1e-9:
                    return True
    return False


def scaled_match(value, chunk_text):
    """The answer gives the number in thousands or millions without saying so ('391,035' for 391,035,000,000)."""
    for c, c_pct, _ in numbers_in(chunk_text):
        if not c_pct and any(abs(value * s - c) <= 0.005 * abs(c) for s in (1e3, 1e6)):
            return True
    return False


def proper_nouns(question):
    """Capitalised words in the question that are not question words ('Intel', 'Climate Pledge')."""
    names = []
    for i, w in enumerate(re.findall(r"(?<![A-Za-z0-9\-])[A-Za-z][A-Za-z&\-]*(?:'s)?", question)):  # skip fragments of tokens like "10-Ks"
        w = re.sub(r"'s$", "", w)
        if w[:1].isupper() and w not in QUESTION_WORDS and not (len(w) == 4 and w.startswith("FY")):
            names.append(w)
    return names


def best_sentences(chunk_text, claim, n=3):
    """The n sentences of the chunk that share most words with the claim (NLI input stays short)."""
    claim_words = set(re.findall(r"[a-z0-9]+", claim.lower()))
    sents = sentences_of(re.sub(r"\s+", " ", chunk_text))
    ranked = sorted(sents, key=lambda s: -len(claim_words & set(re.findall(r"[a-z0-9]+", s.lower()))))
    return " ".join(ranked[:n])


NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "TSLA": "Tesla", "AMZN": "Amazon"}   # the 5 corpus companies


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


def name_it(text, ticker):
    """'we/our/us' -> the company name (10-K and reports say 'we'; the answer says 'Microsoft')."""
    n = NAMES.get(ticker)
    if not n:
        return text
    text = re.sub(r"\b[Ww]e\b", n, text)
    text = re.sub(r"\b[Oo]ur\b", n + "'s", text)
    return re.sub(r"\bus\b", n, text)


def entailment(claim, chunks, nli, mode="windows_named", k=6, detail=False):
    """Highest entailment probability of the claim against the chunks.
    best3:         the 3 best-overlap 'sentences' per chunk joined into one premise (first version)
    windows:       the k best-overlap windows, each scored alone, take the max
    windows_named: same, with 'we/our/us' replaced by the company name"""
    if mode == "best3":
        premise = " ".join(best_sentences(c["text"], claim) for c in chunks)
        p = nli.predict([(premise, claim)])[0]["probs"].get("entailment", 0.0)
        return (p, premise, None) if detail else p
    cw = set(re.findall(r"[a-z0-9]+", claim.lower()))
    cands = []
    for c in chunks:
        for w in windows(c["text"]):
            if mode == "windows_named":
                w = name_it(w, c.get("company"))
            cands.append((len(cw & set(re.findall(r"[a-z0-9]+", w.lower()))), w, c))
    cands.sort(key=lambda x: -x[0])
    top = cands[:k]
    if not top:
        return (0.0, "", None) if detail else 0.0
    res = nli.predict([(w, claim) for _, w, _ in top])
    j = max(range(len(top)), key=lambda i: res[i]["probs"].get("entailment", 0.0))
    p = res[j]["probs"].get("entailment", 0.0)
    return (p, top[j][1], top[j][2]) if detail else p


def corrupt_number(text, new_raw=None):
    """For experiments: make a wrong version of an answer by changing its first real number by +10%
    (or by putting new_raw in its place)."""
    for m in NUMBER.finditer(text):
        raw, tail = m.group(2), (m.group(3) or "").strip()
        v = float(raw.replace(",", ""))
        if (not tail and "," not in raw and "." not in raw and 1990 <= v <= 2100) or \
           (not tail and v == int(v) and abs(v) <= 10):
            continue
        if new_raw is not None:
            return text[:m.start(2)] + new_raw + text[m.end(2):]
        dec = len(raw.split(".")[1]) if "." in raw else 0
        new = f"{v * 1.10:,.{dec}f}" if "," in raw else f"{v * 1.10:.{dec}f}"
        return text[:m.start(2)] + new + text[m.end(2):]
    return None


# --- 'fact' check: a number must come from the fact about the question's metric and year -----------------
QUESTION_METRICS = {                      # metric key -> regex on the QUESTION (same idea as multistep.METRICS)
    "rnd": r"research and development|r&d",
    "net_income": r"net income|net profit|(?<!operating )profit|net earnings",
    "operating_income": r"operating income|operating profit|income from operations|earn(?:ed|s)? from (?:its |their )?operations",
    "revenue": r"revenues?|net sales|sales",
    "assets": r"total assets|assets",
    "eps": r"earnings per share|\beps\b",
}
FACT_VALUE = re.compile(r"reported .+? of (-?[\d,]+\.\d+) ")
FACT_RE = re.compile(r"reported (.+?) of -?[\d,]+\.\d+ ")          # the XBRL fact sentence written by loaders.py
FACT_KEYS = [("research", "rnd"), ("net income", "net_income"), ("operating income", "operating_income"),
             ("revenue", "revenue"), ("total assets", "assets"), ("earnings per share", "eps")]


def question_metrics(question):
    return {k for k, pat in QUESTION_METRICS.items() if re.search(pat, question, re.I)}


def fact_metric(text):
    """Metric key of an XBRL fact chunk, '?' for a fact chunk with an unknown metric, None for ordinary text."""
    m = FACT_RE.search(text)
    if not m:
        return None
    return next((k for w, k in FACT_KEYS if w in m.group(1).lower()), "?")


def fact_year(c):
    """Fiscal year of a fact chunk: read it from the fact sentence ('in fiscal year 2025'); the chunk's own
    fiscal_year field is empty for CSV facts."""
    m = re.search(r"fiscal(?: year)? (\d{4})", c["text"])
    return m.group(1) if m else str(c.get("fiscal_year"))


def expected_facts(question, evidence):
    """The fact chunks that answer a one-company, one-metric, one-year question (those retrieved; [] if none)."""
    p = parse_query(question)
    qm = question_metrics(question)
    if len(p["companies"]) != 1 or len(p["years"]) != 1 or len(qm) != 1:
        return []
    c, y, m = p["companies"][0], p["years"][0], next(iter(qm))
    return [e for e in evidence if e.get("company") == c and fact_metric(e["text"]) == m and fact_year(e) == y]


def fact_problem(question, years, supporters):
    """supporters = chunks that contain the answer's number. '' if fine, else the reason."""
    facts = [(fact_metric(c["text"]), c) for c in supporters]
    if not facts or any(k is None for k, _ in facts):
        return ""                                   # some ordinary text chunk supports the number: nothing to compare
    qc = set(parse_query(question)["companies"])
    if not any(c.get("company") in qc for _, c in facts):
        who = sorted({c.get("company") for _, c in facts})
        return (f"the number belongs to {who}, the question names "
                f"{sorted(qc) if qc else 'no company of the corpus'}")
    qm = question_metrics(question)
    ok = [(k, c) for k, c in facts
          if (not qm or k in qm) and (not years or fact_year(c) in years)]
    if ok:
        return ""
    k, c = facts[0]
    why = []
    if qm and not any(k in qm for k, _ in facts):
        why.append(f"the number is the fact '{facts[0][0]}', the question asks about {sorted(qm)}")
    if years and not any(fact_year(c) in years for _, c in facts):
        why.append(f"the number is from fiscal year {fact_year(c)}, the question asks about {years}")
    return "; ".join(why) or "metric or year mismatch"


ALL_CHECKS = ("scope", "numbers", "fact", "nli")


def verify(out, nli=None, checks=ALL_CHECKS, theta=0.5, require_citation=False, premise="windows_named", repair=True,
           nli_mode="hard"):
    """
    out: result of generate.answer_question.  Returns
      {'decision': 'accept' | 'abstain', 'reasons': [...], 'sentences': [...]}
    """
    reasons, warnings, details = [], [], []
    if out["abstained"]:
        return {"decision": "abstain", "reasons": ["model answered NOT ENOUGH EVIDENCE"], "warnings": [], "sentences": []}
    evidence = out["evidence"]
    cited = [evidence[n - 1] for n in out["cited"]]
    if not cited:
        if require_citation:
            return {"decision": "abstain", "reasons": ["no citation"], "warnings": [], "sentences": []}
        cited = list(evidence)       # small models forget [n]: check support against everything shown to them

    if "scope" in checks:
        p = parse_query(out["question"])
        blob = " ".join(c["text"] for c in cited).lower()
        for tk in p["companies"]:
            if not any(c["company"] == tk for c in cited):
                reasons.append(f"scope: no cited evidence about {tk}")
        for y in p["years"]:
            if not any(str(c.get("fiscal_year")) == y or f"fiscal year {y}" in c["text"].lower()
                       or y in c["text"] for c in cited):
                reasons.append(f"scope: no cited evidence for year {y}")
        for name in proper_nouns(out["question"]):
            if parse_query(name)["companies"]:
                continue                  # a known company: already checked above through the chunk's company field
            if name.lower() not in blob and name.lower() not in {c["company"].lower() for c in cited}:
                reasons.append(f"scope: '{name}' not in the cited evidence")

    for s in sentences_of(out["answer"]):
        own = [n for n in cited_numbers(s) if 1 <= n <= len(evidence)]
        chunks = [evidence[n - 1] for n in own] or cited          # no marker: any cited (or shown) chunk may support it
        nums = numbers_in(s)
        d = {"sentence": s, "kind": "numeric" if nums else "text", "ok": True, "why": ""}
        if nums and "numbers" in checks:
            for v, pct, _ in nums:
                # repair: the model cited the wrong chunk, the number is elsewhere (cited chunks are looked at first)
                pool = chunks + [e for e in evidence if all(e is not c for c in chunks)] if repair else chunks
                src = next((c for c in pool if number_supported(v, pct, c["text"])), None)
                if src is not None and "support" not in d:
                    d["support"] = {"chunk": next((i + 1 for i, e in enumerate(evidence) if e is src), None),
                                    "text": src["text"][:300], "p": None}
                if src is None:
                    d["ok"], d["why"] = False, f"number {v:,.2f} not in cited evidence"
                    break
        elif not nums and "nli" in checks:
            if nli is None:
                raise ValueError("nli check needs an NLI model")
            claim = re.sub(r"\[\d+\]", "", s).strip()
            pe, win, src = entailment(claim, chunks, nli, premise, detail=True)
            if pe < theta and repair and premise != "best3" and len(chunks) < len(evidence):
                pe2, win2, src2 = entailment(claim, evidence, nli, premise, detail=True)   # support in an uncited chunk
                if pe2 > pe:
                    pe, win, src = pe2, win2, src2
            idx = next((i + 1 for i, e in enumerate(evidence) if e is src), None)
            d["support"] = {"chunk": idx, "text": win[:300], "p": round(pe, 3)}
            if pe < theta:
                msg = f"NLI not entailed (p={pe:.2f} < {theta})"
                if nli_mode == "soft":          # the language check is advisory: show the answer, with a warning
                    d["warn"] = msg
                else:
                    d["ok"], d["why"] = False, msg
        if nums and "fact" in checks and d["ok"]:
            pool = evidence if repair else chunks
            for v, pct, _ in nums:
                problem = fact_problem(out["question"], parse_query(out["question"])["years"],
                                       [c for c in pool if number_supported(v, pct, c["text"])])
                if problem:
                    d["ok"], d["why"] = False, f"fact: {problem}"
                    break
        if nums and "fact" in checks and d["ok"]:
            efs = expected_facts(out["question"], evidence)     # the filing's own value for this question
            if efs and not any(number_supported(v, pct, e["text"]) or (not pct and scaled_match(v, e["text"]))
                               for v, pct, _ in nums for e in efs):
                shown = ", ".join(sorted({FACT_VALUE.search(e["text"]).group(1) for e in efs if FACT_VALUE.search(e["text"])}))
                d["ok"], d["why"] = False, (f"fact: the filing gives {shown} for this company, metric and year; "
                                            "the answer says something else")
        details.append(d)
        if not d["ok"]:
            reasons.append(d["why"])
        if d.get("warn"):
            warnings.append(d["warn"])
    return {"decision": "abstain" if reasons else "accept", "reasons": reasons, "warnings": warnings,
            "sentences": details}


def render(out, v):
    """What the user sees: the answer, or a refusal with the reasons."""
    if v["decision"] == "accept":
        return out["answer"]
    return "I can't give a reliable answer to this. Reasons: " + "; ".join(v["reasons"])
