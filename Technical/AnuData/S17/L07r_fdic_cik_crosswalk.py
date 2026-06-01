#!/usr/bin/env python3
"""
L07r: FDIC-CIK bank crosswalk — link FFIEC banks to SEC panel.
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FFIEC_PATH = DATA_DIR / "ffiec_full_panel.parquet"

MANUAL_OVERRIDES = {
    "1039502": "0000019617",  # JPMorgan Chase
    "480228": "0000070858",   # Bank of America
    "451965": "0000072971",   # Wells Fargo
    "476810": "0000831001",   # Citigroup
    "852218": "0000831001",   # Citibank (sub of Citi)
}


def clean_bank_name(name):
    if not isinstance(name, str):
        return ""
    for suffix in [", National Association", ", N.A.", " National Association",
                   " N.A.", ", FSB", ", SSB", " Corp", " Corp.", " Inc", " Inc.",
                   " Co", " Co.", " Group", " Holdings", " Bancorp"]:
        name = name.replace(suffix, "")
    return name.strip().upper()


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not FFIEC_PATH.exists():
        print("ERROR: FFIEC panel not found")
        return

    ffiec = pd.read_parquet(FFIEC_PATH)
    print(f"FFIEC panel: {len(ffiec):,} records, {ffiec['cert'].nunique()} banks")

    df = pd.read_parquet(BASE)
    fin = df[df["sector"].isin({"Financial Services", "Financials"})].copy()
    fin_names = fin.drop_duplicates("cik")[["cik", "company_name", "total_assets"]].copy()
    fin_names["clean_name"] = fin_names["company_name"].apply(clean_bank_name)
    print(f"Financial firms in panel: {len(fin_names):,}")

    # Build FFIEC name lookup
    bank_names = ffiec.drop_duplicates("rssdid")[["rssdid", "bank_name", "cert", "total_assets"]].copy()
    bank_names["clean_name"] = bank_names["bank_name"].apply(clean_bank_name)
    bank_names["rssdid"] = bank_names["rssdid"].astype(str)

    # Match
    matches = []

    # Manual overrides
    for rssdid, cik in MANUAL_OVERRIDES.items():
        bank = bank_names[bank_names["rssdid"] == rssdid]
        if not bank.empty:
            matches.append({
                "rssdid": rssdid,
                "cert": bank.iloc[0].get("cert", ""),
                "cik": cik,
                "bank_name": bank.iloc[0]["bank_name"],
                "match_method": "manual",
                "match_confidence": 1.0,
            })

    matched_rssd = {m["rssdid"] for m in matches}

    # Fuzzy name matching
    for _, bank in bank_names.iterrows():
        if bank["rssdid"] in matched_rssd:
            continue
        bn = bank["clean_name"]
        if not bn:
            continue
        best_match = None
        best_score = 0
        for _, firm in fin_names.iterrows():
            fn = firm["clean_name"]
            if not fn:
                continue
            # Simple substring match
            if bn in fn or fn in bn:
                score = min(len(bn), len(fn)) / max(len(bn), len(fn))
                if score > best_score:
                    best_score = score
                    best_match = firm

        if best_match is not None and best_score > 0.5:
            matches.append({
                "rssdid": bank["rssdid"],
                "cert": bank.get("cert", ""),
                "cik": best_match["cik"],
                "bank_name": bank["bank_name"],
                "match_method": "name",
                "match_confidence": round(best_score, 3),
            })

    crosswalk = pd.DataFrame(matches)
    crosswalk.to_csv(DATA_DIR / "fdic_cik_crosswalk.csv", index=False)
    print(f"\nSaved: fdic_cik_crosswalk.csv ({len(crosswalk):,} matches)")
    print(f"  Manual: {(crosswalk['match_method'] == 'manual').sum()}")
    print(f"  Name match: {(crosswalk['match_method'] == 'name').sum()}")
    print(f"  Coverage: {len(crosswalk)} / {bank_names['rssdid'].nunique()} FFIEC banks")


if __name__ == "__main__":
    run()
