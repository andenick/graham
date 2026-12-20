#!/usr/bin/env python3
"""
Export Graham analysis outputs to Outputs/ directory.

Copies CSVs from the study data/ dirs and figures from S06/figures/
into the project Outputs/ folder with organized subdirectories.
Generates DATA_DICTIONARY.md.

Outputs/ is gitignored and is not present in a fresh clone — this script
creates it.

Scope: STUDY_MAP below covers every study folder with outputs, S01-S35
(S09 is an empty folder). It also writes Outputs/data/EXPORT_MANIFEST.csv
with the row count and SHA-256 of every exported data file.
"""

import shutil
from pathlib import Path

import pandas as pd

ANUDATA = Path(__file__).parent
PROJECT = ANUDATA.parent.parent
OUTPUTS = PROJECT / "Outputs"

STUDY_MAP = {
    "S01": ("data_infrastructure", [
        "defensive_screen.csv",
        "sector_summary.csv",
    ]),
    "S02": ("S02_profitability", None),
    "S03": ("S03_capital", None),
    "S04": ("S04_structure", None),
    "S05": ("S05_deep_dives", None),
    "S08": ("S08_advanced", None),
    "S10": ("S10_cashflow_capital", None),
    "S11": ("S11_synthesis", None),
    "S12": ("S12_structural", None),
    "S13": ("S13_labor", None),
    "S14": ("S14_fragility", None),
    "S15": ("S15_investment", None),
    "S16": ("S16_competition", None),
    "S17": ("S17_data_acquisition", None),
    "S07": ("S07_supplementary_loaders", None),
    "S18": ("S18_macro_mapping", None),
    "S19": ("S19_econometrics", None),
    "S20": ("S20_theory_tests", None),
    "S21": ("S21_ownership", None),
    "S22": ("S22_industry_panel", None),
    "S23": ("S23_tfp_lifecycle", None),
    "S24": ("S24_earnings_quality", None),
    "S25": ("S25_shocks_and_signals", None),
    "S26": ("S26_causal_designs", None),
    "S27": ("S27_spillover_network", None),
    "S28": ("S28_distribution_dynamics", None),
    "S29": ("S29_political_economy", None),
    "S30": ("S30_panel_methods", None),
    "S31": ("S31_input_output", None),
    "S32": ("S32_style_taxonomy", None),
    "S33": ("S33_lifecycle", None),
    "S34": ("S34_industry_atlas", None),
    "S35": ("S35_synthesis", None),
}


def copy_data():
    """Copy CSV outputs to Outputs/data/."""
    data_dir = OUTPUTS / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Core panel
    src = ANUDATA / "S01" / "data" / "graham_base.parquet"
    if src.exists():
        shutil.copy2(src, data_dir / "graham_base.parquet")
        print(f"  Copied: graham_base.parquet ({src.stat().st_size / 1e6:.1f} MB)")

    copied = 0
    for study, (subdir, specific_files) in STUDY_MAP.items():
        src_dir = ANUDATA / study / "data"
        if not src_dir.exists():
            continue

        dst_dir = data_dir / subdir if study != "S01" else data_dir
        dst_dir.mkdir(parents=True, exist_ok=True)

        if specific_files:
            files = [src_dir / f for f in specific_files if (src_dir / f).exists()]
        else:
            files = sorted(src_dir.glob("*.csv"))

        for f in files:
            shutil.copy2(f, dst_dir / f.name)
            copied += 1

    print(f"  Copied {copied} CSV files")


def copy_figures():
    """Copy figures from S06/figures/ to Outputs/figures/."""
    src_dir = ANUDATA / "S06" / "figures"
    if not src_dir.exists():
        print("  No S06/figures/ directory found")
        return 0

    dst_dir = OUTPUTS / "figures"
    dst_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for f in sorted(src_dir.glob("*.png")) + sorted(src_dir.glob("*.pdf")):
        shutil.copy2(f, dst_dir / f.name)
        copied += 1

    print(f"  Copied {copied} figure files")
    return copied


def generate_data_dictionary():
    """Generate DATA_DICTIONARY.md listing all output files."""
    lines = [
        "# Graham Securities Analysis — Data Dictionary",
        "",
        "## Core Panel",
        "",
        "| File | Records | Columns | Description |",
        "|------|---------|---------|-------------|",
    ]

    base_path = OUTPUTS / "data" / "graham_base.parquet"
    if base_path.exists():
        df = pd.read_parquet(base_path)
        lines.append(
            f"| graham_base.parquet | {len(df):,} | {len(df.columns)} | "
            f"Firm-year panel: {df['cik'].nunique():,} companies, "
            f"{df['fiscal_year'].min()}-{df['fiscal_year'].max()} |"
        )

    for study, (subdir, _) in STUDY_MAP.items():
        dst_dir = OUTPUTS / "data" / subdir if study != "S01" else OUTPUTS / "data"
        csvs = sorted(dst_dir.glob("*.csv")) if dst_dir.exists() else []
        if not csvs:
            continue

        lines.extend(["", f"## {study}: {subdir.replace('_', ' ').title()}", ""])
        lines.append("| File | Rows | Columns | Column Names |")
        lines.append("|------|------|---------|-------------|")

        for csv_path in csvs:
            try:
                df = pd.read_csv(csv_path, nrows=0)
                with open(csv_path, encoding="utf-8") as fh:
                    row_count = sum(1 for _ in fh) - 1
                cols = ", ".join(df.columns[:6])
                if len(df.columns) > 6:
                    cols += f", ... (+{len(df.columns) - 6})"
                lines.append(
                    f"| {csv_path.name} | {row_count:,} | {len(df.columns)} | {cols} |"
                )
            except Exception:
                lines.append(f"| {csv_path.name} | ? | ? | (read error) |")

    fig_dir = OUTPUTS / "figures"
    if fig_dir.exists():
        pngs = sorted(fig_dir.glob("*.png"))
        if pngs:
            lines.extend(["", "## Figures", ""])
            lines.append("| File | Description |")
            lines.append("|------|-------------|")
            fig_descriptions = {
                "F01": "Cross-sector profit rate dispersion (CV)",
                "F02": "Secular profit rate with recession shading",
                "F03": "Buybacks vs capital expenditure",
                "F04": "Investment drought — replacement ratio",
                "F05": "Zombie firm share over time",
                "F06": "Revenue concentration (CR4) by sector",
                "F07": "TCJA impact on effective tax rates",
                "F08": "Firm size inequality (Gini, top shares)",
            }
            for png in pngs:
                code = png.stem.split("_")[0]
                desc = fig_descriptions.get(code, "")
                lines.append(f"| {png.name} | {desc} |")

    lines.extend(["", f"*Generated by export_outputs.py*", ""])

    dict_path = OUTPUTS / "DATA_DICTIONARY.md"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    dict_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Generated: {dict_path}")


def write_manifest():
    """Write Outputs/data/EXPORT_MANIFEST.csv: path, rows, sha256 for every data file."""
    import hashlib
    data_dir = OUTPUTS / "data"
    records = []
    for f in sorted(p for p in data_dir.rglob("*") if p.is_file() and p.name != "EXPORT_MANIFEST.csv"):
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if f.suffix == ".parquet":
            rows = len(pd.read_parquet(f))
        elif f.suffix == ".csv":
            with open(f, encoding="utf-8", errors="replace") as fh:
                rows = sum(1 for _ in fh) - 1
        else:
            rows = ""
        records.append({"path": f.relative_to(data_dir).as_posix(), "rows": rows, "sha256": digest})
    pd.DataFrame(records).to_csv(data_dir / "EXPORT_MANIFEST.csv", index=False)
    print(f"  Manifest: {len(records)} files")


def run():
    print("=" * 50)
    print("Exporting Graham outputs")
    print("=" * 50)

    # Outputs/ is not part of the repository (it is gitignored) — create it on demand.
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUTS}")

    print("\n1. Copying data files ...")
    copy_data()

    print("\n2. Copying figures ...")
    copy_figures()

    print("\n3. Generating data dictionary ...")
    generate_data_dictionary()

    print("\n4. Writing export manifest ...")
    write_manifest()

    print("\nDone. Outputs at:", OUTPUTS)


if __name__ == "__main__":
    run()
