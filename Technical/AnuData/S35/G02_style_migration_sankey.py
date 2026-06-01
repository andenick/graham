#!/usr/bin/env python3
"""
S35 G02: Style migration network across decades.

For each decade transition (1990s -> 2000s, 2000s -> 2010s, 2010s -> 2020s),
classify each firm by its dominant style in the source decade and dominant
style in the target decade. Counts the migration paths.

Output:
  data/G02_style_migrations.csv
  figures/G02_sankey_2010s_2020s.png  (one figure per decade transition)
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STYLES = Path(__file__).resolve().parents[1] / "S32/data/firm_year_styles.parquet"
df = pd.read_parquet(STYLES)
df["cik"] = df["cik"].astype(str)

flag_cols = [c for c in df.columns if c.startswith("style_")]

def decade(y):
    return f"{y // 10 * 10}s"

df["decade"] = df["fiscal_year"].apply(decade)


def dominant_style(rows: pd.DataFrame) -> str:
    """Style with most flag-years in this decade for the firm. Ties broken
    by alphabetical order. Returns 'none' if firm had zero flags."""
    counts = rows[flag_cols].sum().sort_values(ascending=False)
    counts = counts[counts > 0]
    if counts.empty:
        return "none"
    top = counts.index[0]
    return top.replace("style_", "")


print("[G02] Computing dominant style per (firm, decade)...")
firm_decade = (df.groupby(["cik", "decade"])
               .apply(dominant_style, include_groups=False)
               .reset_index(name="dominant_style"))

# Build migrations across consecutive decades
decades_sorted = ["1990s", "2000s", "2010s", "2020s"]
records = []
for src, tgt in zip(decades_sorted[:-1], decades_sorted[1:]):
    src_df = firm_decade[firm_decade.decade == src][["cik", "dominant_style"]].rename(
        columns={"dominant_style": "src"})
    tgt_df = firm_decade[firm_decade.decade == tgt][["cik", "dominant_style"]].rename(
        columns={"dominant_style": "tgt"})
    j = src_df.merge(tgt_df, on="cik", how="inner")
    flow = j.groupby(["src", "tgt"]).size().reset_index(name="count")
    flow["src_decade"] = src
    flow["tgt_decade"] = tgt
    records.append(flow)

migrations = pd.concat(records, ignore_index=True)
migrations.to_csv(DATA_DIR / "G02_style_migrations.csv", index=False)


def sankey_simple(flow: pd.DataFrame, title: str, outpath: Path):
    """Crude Sankey using bar+line plots since matplotlib lacks native Sankey
    in the simple form we need. Top 10 src x top 10 tgt only."""
    top = flow.nlargest(40, "count")
    src_order = top.groupby("src")["count"].sum().sort_values(ascending=False).index.tolist()[:10]
    tgt_order = top.groupby("tgt")["count"].sum().sort_values(ascending=False).index.tolist()[:10]
    top = top[top.src.isin(src_order) & top.tgt.isin(tgt_order)]

    fig, ax = plt.subplots(figsize=(12, 8))
    src_y = {s: i for i, s in enumerate(src_order)}
    tgt_y = {t: i for i, t in enumerate(tgt_order)}
    max_cnt = top["count"].max()

    for _, row in top.iterrows():
        x = [0, 1]
        y = [src_y[row.src], tgt_y[row.tgt]]
        lw = 0.5 + 8 * (row["count"] / max_cnt)
        ax.plot(x, y, "-", linewidth=lw, alpha=0.4)

    for s, i in src_y.items():
        ax.text(-0.05, i, s, ha="right", va="center", fontsize=10)
    for t, i in tgt_y.items():
        ax.text(1.05, i, t, ha="left", va="center", fontsize=10)
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(-1, max(len(src_y), len(tgt_y)))
    ax.invert_yaxis()
    ax.set_xticks([0, 1])
    ax.set_xticklabels([title.split("->")[0], title.split("->")[1]])
    ax.set_yticks([])
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close()


for src, tgt in zip(decades_sorted[:-1], decades_sorted[1:]):
    sub = migrations[(migrations.src_decade == src) & (migrations.tgt_decade == tgt)]
    if sub.empty:
        continue
    sankey_simple(sub, f"{src} -> {tgt}", FIG_DIR / f"G02_sankey_{src}_{tgt}.png")

print(f"[G02] Wrote {len(migrations)} migration rows + 3 sankey figures")
print("\n[G02] Largest 2010s -> 2020s migrations:")
last = migrations[(migrations.src_decade == "2010s") & (migrations.tgt_decade == "2020s")].nlargest(15, "count")
for _, r in last.iterrows():
    print(f"  {r['src']:20s} -> {r['tgt']:20s}  N={r['count']:,}")
