#!/usr/bin/env python3
"""
S33 A02: Stage durations and Markov transition probabilities.

Output:
  data/A02_stage_durations.csv  (per-stage median sojourn)
  data/A02_stage_transitions.csv  (1-year transition matrix)
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

df = pd.read_parquet(DATA_DIR / "lifecycle_composite.parquet")
df = df.sort_values(["cik", "fiscal_year"])

# Compute run-lengths: identify stage spells per firm
def runlengths(s):
    out = []
    cur = None
    cnt = 0
    for x in s:
        if x == cur:
            cnt += 1
        else:
            if cur is not None:
                out.append((cur, cnt))
            cur = x
            cnt = 1
    if cur is not None:
        out.append((cur, cnt))
    return out

records = []
for cik, group in df.groupby("cik"):
    for stage, length in runlengths(group["lifecycle_composite"]):
        records.append({"cik": cik, "stage": stage, "spell_length": length})

spells = pd.DataFrame(records)
durations = spells.groupby("stage")["spell_length"].agg(
    n_spells="count", median="median", mean="mean", p75=lambda s: s.quantile(0.75),
    p90=lambda s: s.quantile(0.90)
).reset_index()
durations.to_csv(DATA_DIR / "A02_stage_durations.csv", index=False)

# 1-year transition matrix
df["next_stage"] = df.groupby("cik")["lifecycle_composite"].shift(-1)
trans = (df.dropna(subset=["next_stage"])
         .groupby(["lifecycle_composite", "next_stage"]).size()
         .reset_index(name="count"))
totals = trans.groupby("lifecycle_composite")["count"].transform("sum")
trans["p"] = trans["count"] / totals
trans.to_csv(DATA_DIR / "A02_stage_transitions.csv", index=False)

print(f"[A02] Wrote {len(durations)} stage durations, {len(trans)} transitions")
print("\n[A02] Median spell length per stage:")
for _, r in durations.sort_values("median", ascending=False).iterrows():
    print(f"  {r['stage']:20s}  median={r['median']:.0f}yr  mean={r['mean']:.1f}yr  N={r['n_spells']:,}")
print("\n[A02] Notable transitions (1yr):")
notable = [("scale_up", "mature_payer"), ("scale_up", "established"),
           ("established", "mature_payer"), ("decline", "zombie_walking"),
           ("mature_payer", "decline"), ("zombie_walking", "decline")]
for a, b in notable:
    row = trans[(trans.lifecycle_composite == a) & (trans.next_stage == b)]
    if len(row):
        r = row.iloc[0]
        print(f"  {a:18s} -> {b:18s}  P={r['p']*100:5.2f}%  N={r['count']:,}")
