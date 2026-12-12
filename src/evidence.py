"""
evidence.py - Evidence intelligence: do two pieces of evidence AGREE, CONFLICT, or just
describe DIFFERENT things? (Exam part E.)

Lesson from part C: an NLI model calls "Apple FY2025 revenue" vs "Apple FY2024 revenue" a
contradiction. They are not comparable. So every comparison goes through three steps:

  1. SCOPE GATE   same company, metric, period (and unit)?   no -> 'not_comparable' + the reason
  2. NUMBER RULE  both numbers? compare with a tolerance     -> 'agree' or 'conflict'
  3. NLI          text claims in the same scope              -> entailment / contradiction / neutral
                  (step 3 is added in a later file; this file holds steps 1-2 and the
                   restatement scan that uses them on real filings)
"""

import pandas as pd

TOL = 0.005          # 0.5 %: rounding in 10-K tables ("in millions") stays below this


def scope_of(fact):
    """The identity of a fact: what it is about. Two facts are comparable only if equal."""
    return (fact["company"], fact["metric"], fact.get("period_start") or None, fact["period_end"], fact["unit"])


def scope_gap(a, b):
    """-> None if comparable, else a plain-English reason why not."""
    names = ["company", "metric", "period start", "period end", "unit"]
    for n, x, y in zip(names, scope_of(a), scope_of(b)):
        if x != y:
            return f"different {n} ({x} vs {y})"
    return None


def compare(a, b, tol=TOL):
    """Two numeric facts -> {'verdict': agree|conflict|not_comparable, 'reason', 'change_pct'}."""
    gap = scope_gap(a, b)
    if gap:
        return {"verdict": "not_comparable", "reason": gap, "change_pct": None}
    va, vb = float(a["value"]), float(b["value"])
    change = (vb - va) / abs(va) * 100 if va else float("inf")
    if abs(change) <= tol * 100:
        return {"verdict": "agree", "reason": "same scope, same value", "change_pct": round(change, 3)}
    return {"verdict": "conflict", "reason": "same scope, different value", "change_pct": round(change, 3)}


def split_ratio(a, b, max_n=20, tol=0.02):
    """
    Per-share values (EPS) change when a company splits its stock, and later filings restate
    the old years on the new share count. 20 old shares -> 1 gives EPS / 20. That is the SAME
    fact in new units, not a contradiction. If first/last is close to a whole number n >= 2,
    return n, else None. (Only meaningful for per-share units.)
    """
    va, vb = float(a["value"]), float(b["value"])
    if "share" not in str(a["unit"]).lower() or not va or not vb or (va < 0) != (vb < 0):
        return None
    n = round(abs(va / vb))
    if not 2 <= n <= max_n:
        return None
    # EPS is printed to the cent, so the small (split-adjusted) value can be off by half a cent,
    # and times n that is n/2 cents: 1.74 vs 0.17 x 10 = 1.70 is a 10-for-1 split, not a conflict.
    allowed = max(tol * abs(va), n * 0.005 + 0.005)
    return n if abs(abs(va) - n * abs(vb)) <= allowed else None


def annual_rows(raw):
    """Raw XBRL rows -> 10-K annual periods and balance-sheet instants, NOT de-duplicated.
    (loaders.clean_facts keeps the latest filing; here we keep all of them to compare.)"""
    df = raw.copy()
    start = pd.to_datetime(df["period_start"], errors="coerce")
    end = pd.to_datetime(df["period_end"], errors="coerce")
    days = (end - start).dt.days
    df = df[((days.between(350, 380)) | start.isna()) & (df["form"] == "10-K")]
    return df


def restatement_scan(raw):
    """
    The same fact (company, metric, period) is often reported in several 10-Ks: first as the
    current year, then again as a comparative. Compare the FIRST filing with the LAST.
    Returns one row per fact that appears in >= 2 filings.
    """
    df = annual_rows(raw).sort_values("filed")
    rows = []
    for key, g in df.groupby(["company", "metric", "period_start", "period_end", "unit"], dropna=False):
        g = g.drop_duplicates(subset=["filed", "value"])
        if g["filed"].nunique() < 2:
            continue
        first, last = g.iloc[0].to_dict(), g.iloc[-1].to_dict()
        first["period_start"] = last["period_start"] = key[2] if isinstance(key[2], str) else None
        res = compare(first, last)
        n = split_ratio(first, last) if res["verdict"] == "conflict" else None
        if n:
            res = {"verdict": "split_adjusted", "reason": f"per-share value divided by {n} (stock split)",
                   "change_pct": res["change_pct"]}
        rows.append({"company": key[0], "metric": key[1], "period_end": key[3],
                     "first_filed": first["filed"], "first_value": first["value"],
                     "last_filed": last["filed"], "last_value": last["value"],
                     "n_filings": int(g["filed"].nunique()), "verdict": res["verdict"],
                     "change_pct": res["change_pct"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- claim checking (steps 1-3 together)
import re  # noqa: E402

from loaders import COMPANY_NAMES, METRIC_NAMES  # noqa: E402

_METRICS_LONGEST_FIRST = sorted(METRIC_NAMES.values(), key=len, reverse=True)


def parse_claim(text):
    """(company, metric, fiscal year, value in USD) found in a fact sentence or a claim; None where absent."""
    company = next((n for n in COMPANY_NAMES.values() if n in text), None)
    metric = next((m for m in _METRICS_LONGEST_FIRST if m in text), None)
    year = re.search(r"fiscal(?: year)? (\d{4})", text)
    m = re.search(r"\$(-?[\d,\.]+) (million|billion)", text)      # losses are written "$-1,234 million"
    if m:
        value = float(m.group(1).replace(",", "")) * (1e6 if m.group(2) == "million" else 1e9)
    else:
        m = re.search(r"of (-?[\d,]+\.\d+) USD", text)
        value = float(m.group(1).replace(",", "")) if m else None
    return company, metric, year.group(1) if year else None, value


def check_claim(premise, hypothesis, nli=None):
    """
    Do a premise (evidence) and a hypothesis (claim) agree?  -> {'verdict', 'reason', 'method'}
      verdict: agree | conflict | not_comparable
      numeric claims : scope gate (company, metric, fiscal year) then number rule
      text claims    : NLI model (entailment -> agree, contradiction -> conflict, neutral -> not_comparable)
    """
    pc, pm, py, pv = parse_claim(premise)
    hc, hm, hy, hv = parse_claim(hypothesis)
    if pv is not None and hv is not None:
        gaps = [n for n, x, y in (("company", pc, hc), ("metric", pm, hm), ("fiscal year", py, hy)) if x != y]
        if gaps:
            return {"verdict": "not_comparable", "reason": "different " + ", ".join(gaps), "method": "scope gate"}
        change = (hv - pv) / abs(pv) * 100
        if abs(change) <= TOL * 100:
            return {"verdict": "agree", "reason": f"same scope, values differ by {change:+.2f}%", "method": "number rule"}
        return {"verdict": "conflict", "reason": f"same scope, values differ by {change:+.2f}%", "method": "number rule"}
    if nli is None:
        raise ValueError("text claims need an NLI model: check_claim(a, b, nli=NLI())")
    r = nli.predict([(premise, hypothesis)])[0]
    verdict = {"entailment": "agree", "contradiction": "conflict", "neutral": "not_comparable"}[r["label"]]
    return {"verdict": verdict, "reason": f"NLI {r['label']} (p={r['probs'][r['label']]:.2f})", "method": "nli"}
