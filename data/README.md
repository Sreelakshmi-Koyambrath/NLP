# Data

26 source files, 5 companies: Apple (AAPL), Microsoft (MSFT), NVIDIA (NVDA), Tesla (TSLA), Amazon (AMZN).
After chunking, the search indexes hold 4,833 chunks.

## What is in `data/raw/`

| Folder | Files | Source | How to get it |
|---|---|---|---|
| `html/` | 15 annual reports (10-K), 3 per company. AAPL, MSFT, NVDA: FY2024 to FY2026. TSLA, AMZN: FY2023 to FY2025 | SEC EDGAR (US government, public domain) | `python src/download_data.py` |
| `csv/` | 5 files, `{TICKER}_financials.csv`: XBRL "company facts" (net income, operating income, revenue, R&D, assets, EPS) | SEC EDGAR XBRL API | `python src/download_data.py` |
| `pdf/` | 6 files, listed below | Company websites | Manual download |

SEC rules: requests must send a User-Agent with a real name and email, and stay under 10 requests per second.
Set `USER_AGENT` at the top of `src/download_data.py` before you run it.

### The PDFs (not redistributed)

| File | What it is | Source |
|---|---|---|
| `AAPL_env_report_2025.pdf` | Apple environmental progress report 2025 | https://www.apple.com/environment/pdf/Apple_Environmental_Progress_Report_2025.pdf#page=89 |
| `AMZN_climate_pledge_report_2026.pdf` | Amazon Climate Pledge report 2026 | https://sustainability.aboutamazon.com/2026-the-climate-pledge-report.pdf |
| `MSFT_env_report_2026.pdf` | Microsoft environmental sustainability report 2026 | https://aka.ms/SustainabilityReport2026 |
| `NVDA_sus_report_2026.pdf` | NVIDIA sustainability report 2026 | https://images.nvidia.com/aem-dam/Solutions/documents/NVIDIA-Sustainability-Report-Fiscal-Year-2026.pdf |
| `TSLA_impact_report_2025.pdf` | Tesla impact report 2025 | https://www.tesla.com/ns_videos/2025-tesla-impact-report.pdf |
| `AAPL_10K_FY2026_duplicate.pdf` | A PDF copy of the Apple FY2026 10-K, kept to test near-duplicate detection (HTML and PDF versions of the same filing) | https://s2.q4cdn.com/470004039/files/doc_earnings/2026/q4/filing/10K-Q4-2026-as-filed.pdf |

These reports are the companies' copyright. They are not stored in this repository.
Download them into `data/raw/pdf/` with the file names above (the system reads the ticker from the file name).

## What the code creates (not committed)

`data/processed/` holds the SQLite store, the BM25 index and the FAISS index. Rebuild them with
`python src/ingest.py`, `python src/bm25.py build` and `python src/dense.py build`.

## Known data issues

- Some PDF text has stray symbols (for example `˘25` for a year in the Tesla report). They are not repaired.
- The XBRL facts include restatements. Apple FY2008-09 and Microsoft FY2015-17 differ between filings; none for periods
  ending 2022 or later.
- The Apple FY2026 PDF duplicate is expected to be flagged as a near-duplicate of the HTML filing.
