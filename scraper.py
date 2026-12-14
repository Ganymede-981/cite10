"""
Download recent 10-K and 10-Q filings (plus XBRL numbers) from SEC EDGAR
for a small list of tickers.

Setup:
    pip install requests
    Edit USER_AGENT below (the SEC requires a name and email), then:
    python download_sec_filings.py

Output:
    data/raw/<TICKER>/<form>_<period>_<accession>.htm   the filings
    data/xbrl/<TICKER>.json                             structured financial facts
    data/manifest.csv                                   one row per downloaded filing

SEC fair-access rules: identify yourself in the User-Agent and stay under
10 requests per second. This script throttles to about 6 per second.
"""

import csv
import datetime as dt
import json
import pathlib
import time

import requests

# ---- edit these -----------------------------------------------------------
USER_AGENT = "Your Name your.email@example.com"
TICKERS = ["XOM"]
FORMS = {"10-K", "10-Q"}
YEARS_BACK = 3
# ---------------------------------------------------------------------------

OUT = pathlib.Path("data")
RAW = OUT / "raw"
XBRL = OUT / "xbrl"
MANIFEST = OUT / "manifest.csv"
MIN_INTERVAL = 0.15  # seconds between requests (~6 per second)

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
_last_call = 0.0


def get(url):
    """GET with a simple throttle and an error on bad status."""
    global _last_call
    wait = MIN_INTERVAL - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    resp = session.get(url, timeout=60)
    _last_call = time.monotonic()
    resp.raise_for_status()
    return resp


def ticker_to_cik():
    data = get("https://www.sec.gov/files/company_tickers.json").json()
    return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}


def _rows(block, cutoff):
    """Turn one EDGAR column-oriented block into filing dicts (10-K/10-Q after cutoff)."""
    for i, form in enumerate(block["form"]):
        if form not in FORMS:
            continue
        filed = block["filingDate"][i]
        if filed < cutoff:
            continue
        yield {
            "form": form,
            "filed": filed,
            "period": block["reportDate"][i],
            "accession": block["accessionNumber"][i],
            "doc": block["primaryDocument"][i],
        }


def list_filings(cik, cutoff):
    """Yield 10-K / 10-Q filings filed on or after the cutoff date.

    EDGAR's main submissions file only holds the most recent filings. For
    companies that file a lot (JPM, XOM, ...) the 'recent' list can cover less
    than a year, so older filings are listed in extra files that we also read.
    """
    sub = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    yield from _rows(sub["filings"]["recent"], cutoff)
    for extra in sub["filings"].get("files", []):
        if extra.get("filingTo", "9999-12-31") < cutoff:
            continue  # this archive ends before our window starts
        older = get(f"https://data.sec.gov/submissions/{extra['name']}").json()
        yield from _rows(older, cutoff)


def filing_url(cik, accession, doc):
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{doc}"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    XBRL.mkdir(parents=True, exist_ok=True)
    cutoff = (dt.date.today() - dt.timedelta(days=365 * YEARS_BACK)).isoformat()

    ciks = ticker_to_cik()
    new_manifest = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_manifest:
            writer.writerow(
                ["ticker", "cik", "form", "filed", "period", "accession", "url", "local_path"]
            )

        for ticker in TICKERS:
            cik = ciks.get(ticker.upper())
            if cik is None:
                print(f"[skip] {ticker}: not found in SEC ticker list")
                continue
            print(f"== {ticker} (CIK {cik})")

            # Structured financial facts (used later as ground truth for evals)
            facts_path = XBRL / f"{ticker}.json"
            if not facts_path.exists():
                facts = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
                facts_path.write_bytes(facts.content)

            # The filings themselves
            folder = RAW / ticker
            folder.mkdir(exist_ok=True)
            for f in list_filings(cik, cutoff):
                url = filing_url(cik, f["accession"], f["doc"])
                suffix = pathlib.Path(f["doc"]).suffix or ".htm"
                name = f"{f['form']}_{f['period']}_{f['accession']}{suffix}"
                path = folder / name
                if path.exists():
                    continue
                path.write_bytes(get(url).content)
                writer.writerow(
                    [
                        ticker,
                        cik,
                        f["form"],
                        f["filed"],
                        f["period"],
                        f["accession"],
                        url,
                        str(path),
                    ]
                )
                fh.flush()
                print(f"   saved {name}")

    print("Done. Check data/manifest.csv")


if __name__ == "__main__":
    main()
