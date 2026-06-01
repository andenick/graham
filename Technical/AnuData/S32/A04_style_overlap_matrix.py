#!/usr/bin/env python3
"""
S32 A04: Style co-occurrence matrix.

Computes pairwise Jaccard similarity J(A,B) = |A & B| / |A | B| over the firm-year
panel. High Jaccard = styles tend to flag the same firms.

Output:
  data/A04_style_overlap_jaccard.csv  (square matrix)
  data/A04_style_overlap_pairs.csv    (long-form, top pairs)
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
df = pd.read_parquet(DATA_DIR / "firm_year_styles.parquet")
flag_cols = [c for c in df.columns if c.startswith("style_")]

flags = df[flag_cols].fillna(0).astype(bool).values
names = [c.replace("style_", "") for c in flag_cols]

n = len(names)
J = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        a, b = flags[:, i], flags[:, j]
        inter = (a & b).sum()
        union = (a | b).sum()
        J[i, j] = inter / union if union > 0 else 0.0

mat = pd.DataFrame(J, index=names, columns=names)
mat.to_csv(DATA_DIR / "A04_style_overlap_jaccard.csv")

# Long form for top pairs
records = []
for i in range(n):
    for j in range(i + 1, n):
        a, b = flags[:, i], flags[:, j]
        inter = int((a & b).sum())
        if inter < 10:
            continue
        records.append({
            "style_a": names[i],
            "style_b": names[j],
            "intersection": inter,
            "jaccard": J[i, j],
            "lift": (inter / len(flags)) / max((a.mean() * b.mean()), 1e-10),
        })

pairs = pd.DataFrame(records).sort_values("jaccard", ascending=False)
pairs.to_csv(DATA_DIR / "A04_style_overlap_pairs.csv", index=False)

print(f"[A04] Wrote {len(mat)}x{len(mat)} matrix and {len(pairs)} pairs")
print("\n[A04] Top 15 style co-occurrences (Jaccard):")
for _, r in pairs.head(15).iterrows():
    print(f"  {r['style_a']:22s} & {r['style_b']:22s}  J={r['jaccard']:.3f}  "
          f"lift={r['lift']:.1f}x  N={r['intersection']:,}")
