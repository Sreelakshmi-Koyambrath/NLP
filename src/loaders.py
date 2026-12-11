"""
loaders.py - Read the 3 source formats into one common shape.

Every loader returns a list of "pages": dicts with
    {"text": str, "page": int}
so the rest of the pipeline does not care about the original format.

Formats:
  - HTML : SEC 10-K filings (inline XBRL HTML)
  - PDF  : sustainability / impact reports
  - CSV  : XBRL financial facts -> turned into sentences
"""

import re
from pathlib import Path

import pymupdf                   # PyMuPDF (PDF reader)
import pandas as pd
from bs4 import BeautifulSoup


def clean_whitespace(text):
    """Collapse runs of spaces/tabs and limit blank lines to one."""
    text = text.replace("\xa0", " ")                 # non-breaking spaces from HTML
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------- quality check
def page_quality(text):
    """
    Detect garbled PDF text (broken font encoding drops letters:
    'cleaner electricity' -> 'ceaer eectrct').
    Signal: share of very short 'words' (1-2 letters).
    Measured on our PDFs: clean pages 0.06-0.21, garbled pages 0.45-0.53.
    Returns (is_ok, short_word_ratio).
    """
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) < 20:                  # too little text to judge -> keep it
        return True, None
    short_ratio = sum(len(w) <= 2 for w in words) / len(words)
    return short_ratio < 0.35, round(short_ratio, 3)


# ---------------------------------------------------------------- HTML
def load_html(path):
    """10-K HTML -> one long 'page' of plain text."""
    html = Path(path).read_bytes()
    soup = BeautifulSoup(html, "lxml")

    # Remove things that are not readable report text.
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for tag in soup.find_all(["ix:header"]):        # hidden XBRL metadata block
        tag.decompose()

    text = soup.get_text(separator="\n")
    return [{"text": clean_whitespace(text), "page": 1}]


# ---------------------------------------------------------------- PDF
def load_pdf(path):
    """PDF -> one entry per page. Garbled pages are dropped and reported."""
    pages, dropped = [], []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = clean_whitespace(page.get_text())
            ok, ratio = page_quality(text)
            if ok and text:
                pages.append({"text": text, "page": i})
            elif not ok:
                dropped.append((i, ratio))
    if dropped:
        print(f"  [quality] {Path(path).name}: dropped {len(dropped)} garbled pages "
              f"{[p for p, _ in dropped]}")
    return pages


# ---------------------------------------------------------------- CSV
# Readable names, so lexical search matches how people ask:
# "Apple net income" must hit the row  company=AAPL, metric=NetIncomeLoss.
COMPANY_NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA",
                 "TSLA": "Tesla", "AMZN": "Amazon"}
METRIC_NAMES = {
    "Revenues": "total revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue (net sales)",
    "NetIncomeLoss": "net income",
    "OperatingIncomeLoss": "operating income",
    "ResearchAndDevelopmentExpense": "research and development (R&D) expense",
    "Assets": "total assets",
    "EarningsPerShareDiluted": "diluted earnings per share (EPS)",
}


def clean_facts(df):
    """
    Fix two XBRL traps before turning facts into sentences.

    1. A 10-K also contains QUARTERLY figures and figures from earlier years
       (comparatives). Keep only annual periods (350-380 days) and point-in-time
       values (balance-sheet items such as total assets, no period_start).
    2. The same fact appears in several filings (this year's 10-K and next year's
       as a comparative, sometimes restated). Keep one row per (metric, period):
       the most recently FILED value, because a restatement replaces the old one.

    fiscal_year is then taken from period_end. The SEC 'fy' field is the fiscal
    year of the FILING, not of the period, so a 2023 comparative in the FY2025
    10-K is labelled 2025 there. Using the period end year is correct for our 5
    companies (Apple Sep, Microsoft Jun, NVIDIA late Jan, Tesla/Amazon Dec).
    """
    df = df.copy()
    start = pd.to_datetime(df["period_start"], errors="coerce")
    end = pd.to_datetime(df["period_end"], errors="coerce")
    days = (end - start).dt.days
    annual = days.between(350, 380)
    instant = start.isna()
    df = df[(annual | instant) & (df["form"] == "10-K")]
    df = (df.sort_values("filed")
            .drop_duplicates(subset=["metric", "period_end", "period_start"], keep="last"))
    df["fiscal_year"] = pd.to_datetime(df["period_end"]).dt.year
    return df.sort_values(["fiscal_year", "metric"], ascending=[False, True])


def load_csv(path):
    """
    XBRL facts CSV -> sentences, one per fact.
    Why sentences? So the same text retrievers (BM25, embeddings) can search
    numbers too, e.g. 'What was Apple's net income in fiscal 2025?'
    The filing date is used for de-duplication but left out of the sentence:
    its year (e.g. 'filed 2025-11-01') would wrongly match 'fiscal 2025' queries.
    """
    df = clean_facts(pd.read_csv(path))
    lines = []
    for r in df.itertuples(index=False):
        period = (f"in fiscal year {r.fiscal_year} (period {r.period_start} to {r.period_end})"
                  if isinstance(r.period_start, str)
                  else f"at the end of fiscal year {r.fiscal_year} (as of {r.period_end})")
        name = COMPANY_NAMES.get(r.company, r.company)
        metric = METRIC_NAMES.get(r.metric, r.metric)
        lines.append(f"{name} ({r.company}) reported {metric} of {r.value:,.2f} {r.unit} "
                     f"{period}, source: form {r.form}.")
    # ONE fact per page -> one fact per chunk. Packing many facts into one chunk
    # made BM25 return a chunk full of OTHER facts (measured: "Apple net income
    # fiscal 2025" returned a chunk starting with total assets FY2026).
    # 'page' = fact number (row in the cleaned table), so citations still point somewhere.
    return [{"text": line, "page": i + 1} for i, line in enumerate(lines)]


# ---------------------------------------------------------------- dispatcher
LOADERS = {".html": load_html, ".htm": load_html, ".pdf": load_pdf, ".csv": load_csv}


def load_document(path):
    """Pick the right loader from the file extension."""
    ext = Path(path).suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported format: {ext}")
    return LOADERS[ext](path)
