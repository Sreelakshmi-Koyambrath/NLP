"""
download_data.py - Download SEC EDGAR data for the project.

What it does:
  1. For each company, finds its last N annual reports (10-K) and saves them as HTML.
  2. Downloads the company's XBRL financial facts and saves key metrics as a CSV.

Data source: SEC EDGAR (U.S. government, public domain).
SEC rules: you MUST send a User-Agent with your name + email, and stay under 10 requests/second.

Run from the project root:
    python src/download_data.py
"""

import time
from pathlib import Path

import pandas as pd
import requests

# ---------------- CONFIG ----------------
# SEC requires a real name + email here, otherwise requests get blocked (403).
USER_AGENT = "meetsreelakshmiks@gmail.com"  # <-- put your real email

COMPANIES = {             # ticker -> SEC CIK number (company ID)
    "AAPL": 320193,
    "MSFT": 789019,
    "NVDA": 1045810,
    "TSLA": 1318605,
    "AMZN": 1018724,
}
N_REPORTS = 3             # how many recent 10-Ks per company

# XBRL tags (financial "field names") we keep for the CSV.
# Companies use different tags for revenue, so we list several.
METRICS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "ResearchAndDevelopmentExpense",
    "Assets",
    "EarningsPerShareDiluted",
]

RAW = Path("data/raw")
HTML_DIR = RAW / "html"
CSV_DIR = RAW / "csv"
HEADERS = {"User-Agent": USER_AGENT}
# ----------------------------------------


def get_json(url):
    """GET a URL and return JSON. Sleeps to respect SEC's rate limit."""
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    time.sleep(0.2)
    return r.json()


def download_10k_html(ticker, cik):
    """Save the last N_REPORTS 10-K filings of one company as HTML files."""
    data = get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    print(f"\n{ticker}: {data['name']}")          # check: is this the right company?

    recent = data["filings"]["recent"]            # parallel lists: form[i], accessionNumber[i], ...
    saved = 0
    for i, form in enumerate(recent["form"]):
        if form != "10-K":
            continue
        acc = recent["accessionNumber"][i].replace("-", "")
        doc = recent["primaryDocument"][i]
        period = recent["reportDate"][i]          # end of fiscal year, e.g. 2025-09-27
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

        out = HTML_DIR / f"{ticker}_10K_FY{period[:4]}.html"
        r = requests.get(url, headers=HEADERS, timeout=60)
        r.raise_for_status()
        out.write_bytes(r.content)
        time.sleep(0.2)
        print(f"  saved {out.name}  ({len(r.content)/1e6:.1f} MB, period end {period})")

        saved += 1
        if saved == N_REPORTS:
            break


def download_financials_csv(ticker, cik):
    """Save selected XBRL facts (from 10-K filings only) as one CSV per company."""
    facts = get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    us_gaap = facts["facts"].get("us-gaap", {})

    rows = []
    for metric in METRICS:
        if metric not in us_gaap:
            continue
        for unit, values in us_gaap[metric]["units"].items():
            for v in values:
                if v.get("form") != "10-K":
                    continue
                rows.append({
                    "company": ticker,
                    "metric": metric,
                    "value": v["val"],
                    "unit": unit,
                    "period_start": v.get("start"),
                    "period_end": v["end"],
                    "fiscal_year": v.get("fy"),       # the filing's fiscal year, not always the period's!
                    "fiscal_period": v.get("fp"),
                    "form": v["form"],
                    "filed": v["filed"],
                    "accession": v["accn"],
                })

    df = pd.DataFrame(rows)
    out = CSV_DIR / f"{ticker}_financials.csv"
    df.to_csv(out, index=False)
    print(f"  saved {out.name}  ({len(df)} rows)")


def main():
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    for ticker, cik in COMPANIES.items():
        download_10k_html(ticker, cik)
        download_financials_csv(ticker, cik)
    print("\nDone.")


if __name__ == "__main__":
    main()
