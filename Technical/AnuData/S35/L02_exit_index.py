"""L02 - exit index from EDGAR quarterly form indexes (proxy for delisting / deregistration).

Reads https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/form.idx for 2009-2026,
caches each file in data/edgar_form_idx/, and writes data/exits_edgar.parquet:
one row per registry CIK with at least one exit form.

Forms kept
  exit forms   : 25, 25-NSE, 15-12B, 15-12G, 15-15D, 15F-12B, 15F-12G, 15F-15D
  annual forms : 10-K, 10-K405, 10-KT, 20-F, 40-F  (for the last annual filing date)
  deal forms   : DEFM14A, S-4, SC TO-T, SC 14D9      (for the merger test only)

Columns
  cik                      10-character zero-padded string
  exit_date                date of the FIRST exit-form filing after the CIK's last annual
                           filing; if none is after it, the LAST exit-form filing
  exit_form                form type of that filing
  exit_reason              see below
  last_annual_filing_date  latest annual-form filing date seen in 2009-2026
  n_exit_filings           number of exit-form filings for the CIK
  proxy                    always True (an EDGAR form is a proxy for the real exit event)

exit_reason rule
  base reason by form:
    25, 25-NSE                      -> "exchange_delisting"
    15-12B, 15-12G, 15-15D, 15F-*   -> "deregistration"
  override: "merger" when exit_date falls 0-120 days after a DEFM14A, S-4, SC TO-T or
            SC 14D9 filing by the same CIK
  anything else -> "unknown"

Environment
  DATA_ROOT        folder holding XBRL_SUPERDATABASE/DATA/exports/company_registry.csv
  SEC_USER_AGENT   User-Agent string sent to SEC (required; never stored in this repository)

Limits: at most 5 requests per second (4 used); on HTTP 403/429 sleep 10 s and retry, up to 5 times.
"""
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data"
CACHE = DATA / "edgar_form_idx"
OUT = DATA / "exits_edgar.parquet"

YEARS = range(2009, 2027)
BASE = "https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.idx"

EXIT_FORMS = {"25", "25-NSE", "15-12B", "15-12G", "15-15D", "15F-12B", "15F-12G", "15F-15D"}
ANNUAL_FORMS = {"10-K", "10-K405", "10-KT", "20-F", "40-F"}
DEAL_FORMS = {"DEFM14A", "S-4", "SC TO-T", "SC 14D9"}
KEEP = EXIT_FORMS | ANNUAL_FORMS | DEAL_FORMS
MERGER_WINDOW_DAYS = 120
CUTOFF = pd.Timestamp("2024-01-01")

ROW_TAIL = re.compile(r"(\d+)\s+(\d{4}-\d{2}-\d{2}|\d{8})\s+(\S+)\s*$")


def need_env(name, msg):
    value = os.environ.get(name)
    if not value:
        sys.exit(f"{name} is not set. {msg}")
    return value


def load_registry():
    root = Path(need_env("DATA_ROOT", "Set DATA_ROOT to the folder that contains XBRL_SUPERDATABASE."))
    path = root / "XBRL_SUPERDATABASE/DATA/exports/company_registry.csv"
    if not path.exists():
        sys.exit(f"Registry not found at DATA_ROOT/XBRL_SUPERDATABASE/DATA/exports/company_registry.csv "
                 f"(check DATA_ROOT; looked in {root})")
    reg = pd.read_csv(path, dtype={"cik": str}, usecols=["cik"])
    return set(reg["cik"].dropna().str.strip().str.zfill(10))


class Fetcher:
    def __init__(self, user_agent):
        self.ua = user_agent
        self.last = 0.0

    def get(self, url):
        """Return bytes, or None on 404. Raises after 5 throttled retries."""
        for attempt in range(6):
            wait = 0.25 - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "identity"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code in (403, 429) and attempt < 5:
                    print(f"  HTTP {e.code}, sleeping 10 s (retry {attempt + 1}/5)", flush=True)
                    time.sleep(10)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < 5:
                    print(f"  network error {type(e).__name__}, sleeping 10 s", flush=True)
                    time.sleep(10)
                    continue
                raise


def parse_form_idx(text, ciks, stats):
    """Parse one form.idx. Form type is cut with the header column start of Company Name;
    CIK, date and file name are read from the right end of the line."""
    lines = text.splitlines()
    name_col = None
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith("Form Type") and "Company Name" in ln:
            name_col = ln.index("Company Name")
        if ln.startswith("-----"):
            start = i + 1
            break
    if name_col is None or start is None:
        stats["bad_header"] += 1
        return []
    rows = []
    for ln in lines[start:]:
        if not ln.strip():
            continue
        m = ROW_TAIL.search(ln)
        if not m:
            stats["unparsed"] += 1
            continue
        form = ln[:name_col].strip()
        if form not in KEEP:
            continue
        cik = m.group(1).zfill(10)
        if cik not in ciks:
            continue
        rows.append((cik, form, m.group(2)))
    return rows


def main():
    ua = need_env("SEC_USER_AGENT", "Set SEC_USER_AGENT to the User-Agent string to send to SEC.")
    ciks = load_registry()
    print(f"registry CIKs: {len(ciks)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    fetcher = Fetcher(ua)
    counts = {"fetched": 0, "cached": 0, "404": 0}
    missing = []
    stats = {"bad_header": 0, "unparsed": 0}
    rows = []
    for y in YEARS:
        for q in range(1, 5):
            tag = f"{y}_QTR{q}"
            f = CACHE / f"{tag}.idx"
            nf = CACHE / f"{tag}.404"
            if f.exists():
                data = f.read_bytes()
                counts["cached"] += 1
            elif nf.exists():
                counts["404"] += 1
                missing.append(tag)
                continue
            else:
                data = fetcher.get(BASE.format(y=y, q=q))
                if data is None:
                    nf.write_text("404\n")
                    counts["404"] += 1
                    missing.append(tag)
                    print(f"{tag}: 404", flush=True)
                    continue
                f.write_bytes(data)
                counts["fetched"] += 1
                print(f"{tag}: fetched {len(data)/1e6:.1f} MB", flush=True)
            rows += parse_form_idx(data.decode("latin-1"), ciks, stats)

    df = pd.DataFrame(rows, columns=["cik", "form", "date"])
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    print(f"index files: {counts}; 404 quarters: {missing}")
    print(f"parsing: {stats}; kept rows: {len(df)}")

    annual = df[df.form.isin(ANNUAL_FORMS)].groupby("cik")["date"].max().rename("last_annual_filing_date")
    deals = df[df.form.isin(DEAL_FORMS)].groupby("cik")["date"].apply(lambda s: sorted(s.unique()))
    exits = df[df.form.isin(EXIT_FORMS)].sort_values(["cik", "date"])

    out = []
    for cik, g in exits.groupby("cik"):
        last_ann = annual.get(cik, pd.NaT)
        after = g[g.date > last_ann] if pd.notna(last_ann) else g
        pick = after.iloc[0] if len(after) else g.iloc[-1]
        form = pick.form
        reason = "exchange_delisting" if form in ("25", "25-NSE") else "deregistration"
        for d in deals.get(cik, []):
            gap = (pick.date - pd.Timestamp(d)).days
            if 0 <= gap <= MERGER_WINDOW_DAYS:
                reason = "merger"
                break
        out.append({"cik": cik, "exit_date": pick.date.date(), "exit_form": form, "exit_reason": reason,
                    "last_annual_filing_date": last_ann.date() if pd.notna(last_ann) else None,
                    "n_exit_filings": len(g), "proxy": True})
    res = pd.DataFrame(out, columns=["cik", "exit_date", "exit_form", "exit_reason",
                                     "last_annual_filing_date", "n_exit_filings", "proxy"])
    res.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT.name}: {len(res)} rows")
    print("\nrows per exit_reason:")
    print(res.exit_reason.value_counts().to_string())
    print("\nrows per exit_form:")
    print(res.exit_form.value_counts().to_string())

    stopped = annual[annual < CUTOFF]
    have = stopped.index.isin(set(res.cik))
    print(f"\ncoverage: registry CIKs with last annual filing before 2024-01-01 (in 2009-2026 index): {len(stopped)}")
    print(f"  with an exit_form: {int(have.sum())} ({have.mean()*100:.1f}%)" if len(stopped) else "  none")


if __name__ == "__main__":
    main()
