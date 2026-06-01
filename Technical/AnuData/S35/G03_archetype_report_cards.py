#!/usr/bin/env python3
"""
S35 G03: Per-industry archetype report cards.

Generates one markdown card per industry group summarizing all archetypes:
trajectory profile, lifespan, returns, sample firms.

Output:
  data/report_cards/{industry_group}.md
"""

from pathlib import Path
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CARD_DIR = DATA_DIR / "report_cards"
CARD_DIR.mkdir(parents=True, exist_ok=True)

S34 = Path(__file__).resolve().parents[1] / "S34/data"
PANEL = DATA_ROOT / "graham_base.parquet"

archetypes = pd.read_parquet(S34 / "industry_archetypes.parquet")
archetypes["cik"] = archetypes["cik"].astype(str)
names = pd.read_csv(S34 / "archetype_names.csv")
survival = pd.read_csv(S34 / "A05_archetype_survival.csv")
returns = pd.read_csv(S34 / "A06_archetype_returns.csv")
panel = pd.read_parquet(PANEL)[["cik", "ticker", "company_name", "fiscal_year",
                                "revenue"]]
panel["cik"] = panel["cik"].astype(str)

# Latest revenue per firm
latest = (panel.sort_values("fiscal_year")
          .drop_duplicates("cik", keep="last")
          [["cik", "ticker", "company_name", "revenue"]])

m = archetypes.merge(latest, on="cik", how="left")

for grp, sub in m.groupby("industry_group"):
    lines = [f"# {grp} — Archetype Report Card\n",
             f"Total firms in industry: {len(sub):,}\n"]

    grp_names = names[names.industry_group == grp]
    grp_surv = survival[survival.industry_group == grp]
    grp_ret = returns[returns.industry_group == grp]

    for arch_id in sorted(sub["archetype_id"].unique()):
        sub_a = sub[sub.archetype_id == arch_id]
        label = sub_a["archetype_label"].iloc[0]
        name_row = grp_names[grp_names.archetype_label == label]
        surv_row = grp_surv[grp_surv.archetype_label == label]
        ret_row = grp_ret[grp_ret.archetype_label == label]

        auto_name = name_row["auto_name"].iloc[0] if len(name_row) else "?"
        med_life = surv_row["median_lifespan"].iloc[0] if len(surv_row) else "?"
        s5y = surv_row["survival_5yr"].iloc[0] if len(surv_row) else None
        ret5y = ret_row["ret_5y_median"].iloc[0] if len(ret_row) else None

        lines.append(f"\n## {label} — *{auto_name}*\n")
        lines.append(f"- **Firms**: {len(sub_a):,}")
        if med_life != "?":
            lines.append(f"- **Median lifespan**: {med_life:.0f} years")
        if s5y is not None and pd.notna(s5y):
            lines.append(f"- **5-year survival**: {s5y*100:.0f}%")
        if ret5y is not None and pd.notna(ret5y):
            lines.append(f"- **Median 5-year forward return (annualized)**: {ret5y*100:.2f}%")

        # Largest 8 firms by latest revenue
        top = sub_a.dropna(subset=["revenue"]).nlargest(8, "revenue")
        lines.append("\n  Largest firms (by latest revenue):")
        for _, r in top.iterrows():
            rev_b = r["revenue"] / 1e9 if pd.notna(r["revenue"]) else 0
            ticker = r.get("ticker") or "?"
            name = r.get("company_name") or "?"
            lines.append(f"  - {ticker:8s} {name[:50]:50s}  ${rev_b:,.1f}B")

    out_path = CARD_DIR / f"{grp.lower().replace(' ', '_')}_card.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")

print(f"[G03] Wrote {len(m['industry_group'].unique())} report cards to {CARD_DIR}")
for f in sorted(CARD_DIR.glob("*.md")):
    print(f"  {f.name}")
