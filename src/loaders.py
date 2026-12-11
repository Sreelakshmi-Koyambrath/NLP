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
def load_csv(path):
    """
    XBRL facts CSV -> sentences, one per row.
    Why sentences? So the same text retrievers (BM25, embeddings) can search
    numbers too, e.g. 'What was Apple's net income in fiscal 2025?'
    """
    df = pd.read_csv(path)
    lines = []
    for r in df.itertuples(index=False):
        period = f"{r.period_start} to {r.period_end}" if isinstance(r.period_start, str) \
            else f"as of {r.period_end}"
        lines.append(
            f"{r.company} reported {r.metric} of {r.value:,.2f} {r.unit} "
            f"for the period {period} (form {r.form}, filed {r.filed}, "
            f"fiscal year {r.fiscal_year})."
        )
    # Group 20 facts per 'page' so one CSV does not become thousands of tiny pages.
    return [{"text": "\n".join(lines[i:i + 20]), "page": i // 20 + 1}
            for i in range(0, len(lines), 20)]


# ---------------------------------------------------------------- dispatcher
LOADERS = {".html": load_html, ".htm": load_html, ".pdf": load_pdf, ".csv": load_csv}


def load_document(path):
    """Pick the right loader from the file extension."""
    ext = Path(path).suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported format: {ext}")
    return LOADERS[ext](path)
