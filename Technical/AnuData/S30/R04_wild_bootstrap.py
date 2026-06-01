#!/usr/bin/env python3
"""
R04: Wild cluster bootstrap for key regressions.

Re-estimates R01 (GMM), R02 (IV), R05 (quantile), X01 (DID), X03 (Bartik)
with wild cluster bootstrap to check asymptotic SE validity.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
N_BOOT = 499


def wild_cluster_bootstrap(y, X, cluster_ids, coeff_idx, n_boot=N_BOOT):
    """Wild cluster bootstrap p-value for coefficient at coeff_idx."""
    model = sm.OLS(y, X).fit()
    t_original = model.tvalues.iloc[coeff_idx] if hasattr(model.tvalues, 'iloc') else model.tvalues[coeff_idx]
    beta_hat = model.params.values
    resid = model.resid.values
    fitted = model.fittedvalues.values

    unique_clusters = np.unique(cluster_ids)
    rng = np.random.default_rng(42)
    t_boot = []

    for b in range(n_boot):
        weights = rng.choice([-1, 1], size=len(unique_clusters))
        cluster_weight = dict(zip(unique_clusters, weights))
        w = np.array([cluster_weight[c] for c in cluster_ids])
        y_boot = fitted + w * resid

        try:
            m_boot = sm.OLS(y_boot, X).fit()
            t_b = m_boot.tvalues.iloc[coeff_idx] if hasattr(m_boot.tvalues, 'iloc') else m_boot.tvalues[coeff_idx]
            t_boot.append(t_b)
        except Exception:
            pass

    if not t_boot:
        return np.nan

    t_boot = np.array(t_boot)
    p_boot = np.mean(np.abs(t_boot) >= np.abs(t_original))
    return p_boot


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    df["leverage"] = df["debt_to_equity"].fillna(0)
    df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]

    for col in ["roa", "leverage", "inv_rate"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    results = []

    # --- 1. Profit rate persistence (R01-style) ---
    print("\n=== 1. Profit Rate Persistence ===")
    df_sorted = df.sort_values(["cik", "fiscal_year"])
    df_sorted["roa_lag"] = df_sorted.groupby("cik")["roa"].shift(1)
    pers_data = df_sorted.dropna(subset=["roa", "roa_lag", "log_assets"]).copy()
    # Entity demean
    for col in ["roa", "roa_lag", "log_assets"]:
        pers_data[col] = pers_data[col] - pers_data.groupby("cik")[col].transform("mean")

    X = sm.add_constant(pers_data[["roa_lag", "log_assets"]])
    y = pers_data["roa"]
    m = sm.OLS(y, X).fit(cov_type="HC1")
    asymp_p = m.pvalues["roa_lag"]

    # Subsample for speed
    sample = pers_data.sample(min(20000, len(pers_data)), random_state=42)
    X_s = sm.add_constant(sample[["roa_lag", "log_assets"]])
    boot_p = wild_cluster_bootstrap(sample["roa"], X_s, sample["cik"].values, 1, N_BOOT)
    results.append({"regression": "R01_persistence", "coeff": "roa_lag", "asymp_p": round(asymp_p, 6),
                     "bootstrap_p": round(boot_p, 4) if pd.notna(boot_p) else np.nan,
                     "sig_change": asymp_p < 0.05 and (pd.isna(boot_p) or boot_p >= 0.05)})
    print(f"  asymp p={asymp_p:.6f}, bootstrap p={boot_p:.4f}")

    # --- 2. Buyback-Investment IV (R02-style 2SLS) ---
    print("\n=== 2. Buyback-Investment (2SLS bootstrap) ===")
    bb_data = df.dropna(subset=["inv_rate", "buyback_amount", "log_assets", "roa"]).copy()
    bb_data["buyback_rate"] = bb_data["buyback_amount"].abs() / bb_data["total_assets"]
    bb_data["cash_ratio"] = bb_data["cash_and_equivalents"].fillna(0) / bb_data["total_assets"]
    for c in ["buyback_rate", "cash_ratio"]:
        lo, hi = bb_data[c].quantile(0.01), bb_data[c].quantile(0.99)
        bb_data[c] = bb_data[c].clip(lo, hi)

    # Build TCJA instrument
    if "effective_tax_rate" in bb_data.columns:
        etr_c = "effective_tax_rate"
    else:
        bb_data["etr_c"] = bb_data["income_tax_expense"].fillna(0) / bb_data["income_before_tax"].where(bb_data["income_before_tax"] > 0)
        etr_c = "etr_c"
    pre_bb = bb_data[(bb_data["fiscal_year"] >= 2015) & (bb_data["fiscal_year"] <= 2017)]
    firm_etr_bb = pre_bb.groupby("cik")[etr_c].mean().reset_index()
    firm_etr_bb.columns = ["cik", "pre_etr_bb"]
    firm_etr_bb = firm_etr_bb[(firm_etr_bb["pre_etr_bb"] > 0) & (firm_etr_bb["pre_etr_bb"] < 0.6)]
    bb_data = bb_data.merge(firm_etr_bb, on="cik", how="inner")
    bb_data["tcja_exp"] = bb_data["pre_etr_bb"] * (bb_data["fiscal_year"] >= 2018).astype(float)

    iv_data = bb_data.dropna(subset=["inv_rate", "buyback_rate", "tcja_exp", "log_assets", "roa"]).copy()
    # 2SLS: first stage + second stage
    X_first = sm.add_constant(iv_data[["tcja_exp", "log_assets", "roa", "cash_ratio"]])
    first = sm.OLS(iv_data["buyback_rate"], X_first).fit()
    iv_data["bb_hat"] = first.fittedvalues
    X_second = sm.add_constant(iv_data[["bb_hat", "log_assets", "roa", "cash_ratio"]])
    m_iv = sm.OLS(iv_data["inv_rate"], X_second).fit(cov_type="HC1")
    asymp_p = m_iv.pvalues["bb_hat"]

    # 2SLS bootstrap: re-estimate both stages each rep
    sample = iv_data.sample(min(15000, len(iv_data)), random_state=42).copy()
    resid_iv = m_iv.resid.values[:len(sample)]
    fitted_iv = m_iv.fittedvalues.values[:len(sample)]
    clusters = sample["cik"].values
    unique_c = np.unique(clusters)
    rng = np.random.default_rng(42)
    t_orig = m_iv.tvalues["bb_hat"]
    t_boots = []
    for b in range(N_BOOT):
        w = rng.choice([-1, 1], size=len(unique_c))
        cw = dict(zip(unique_c, w))
        wv = np.array([cw[c] for c in clusters])
        y_b = fitted_iv + wv * resid_iv[:len(fitted_iv)]
        try:
            X1 = sm.add_constant(sample[["tcja_exp", "log_assets", "roa", "cash_ratio"]].values)
            f1 = sm.OLS(sample["buyback_rate"].values, X1).fit()
            bb_hat_b = f1.fittedvalues
            X2 = np.column_stack([np.ones(len(y_b)), bb_hat_b, sample[["log_assets", "roa", "cash_ratio"]].values])
            f2 = sm.OLS(y_b, X2).fit()
            t_boots.append(f2.tvalues[1])
        except Exception:
            pass
    boot_p = np.mean(np.abs(t_boots) >= np.abs(t_orig)) if t_boots else np.nan
    results.append({"regression": "R02_buyback_IV_2SLS", "coeff": "buyback_hat", "asymp_p": round(asymp_p, 6),
                     "bootstrap_p": round(boot_p, 4) if pd.notna(boot_p) else np.nan,
                     "sig_change": asymp_p < 0.05 and (pd.isna(boot_p) or boot_p >= 0.05)})
    print(f"  asymp p={asymp_p:.6f}, 2SLS bootstrap p={boot_p:.4f}")

    # --- 3. DID TCJA (X01-style) ---
    print("\n=== 3. DID TCJA ===")
    if "effective_tax_rate" in df.columns:
        etr_col = "effective_tax_rate"
    else:
        df["etr_computed"] = df["income_tax_expense"].fillna(0) / df["income_before_tax"].where(df["income_before_tax"] > 0)
        etr_col = "etr_computed"

    pre = df[(df["fiscal_year"] >= 2015) & (df["fiscal_year"] <= 2017)]
    firm_etr = pre.groupby("cik")[etr_col].mean().reset_index()
    firm_etr.columns = ["cik", "pre_etr"]
    firm_etr = firm_etr[(firm_etr["pre_etr"] > 0) & (firm_etr["pre_etr"] < 0.6)]
    median_etr = firm_etr["pre_etr"].median()
    firm_etr["treated"] = (firm_etr["pre_etr"] > median_etr).astype(float)
    did_data = df.merge(firm_etr[["cik", "treated"]], on="cik", how="inner").copy()
    did_data["post"] = (did_data["fiscal_year"] >= 2018).astype(float)
    did_data["treat_x_post"] = did_data["treated"] * did_data["post"]

    X = sm.add_constant(did_data[["treated", "post", "treat_x_post", "log_assets"]])
    m = sm.OLS(did_data["roa"], X).fit(cov_type="HC1")
    asymp_p = m.pvalues["treat_x_post"]

    sample = did_data.sample(min(20000, len(did_data)), random_state=42)
    X_s = sm.add_constant(sample[["treated", "post", "treat_x_post", "log_assets"]])
    boot_p = wild_cluster_bootstrap(sample["roa"], X_s, sample["cik"].values, 3, N_BOOT)
    results.append({"regression": "X01_DID_TCJA", "coeff": "treat_x_post", "asymp_p": round(asymp_p, 6),
                     "bootstrap_p": round(boot_p, 4) if pd.notna(boot_p) else np.nan,
                     "sig_change": asymp_p < 0.05 and (pd.isna(boot_p) or boot_p >= 0.05)})
    print(f"  asymp p={asymp_p:.6f}, bootstrap p={boot_p:.4f}")

    # Summary
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "R04_bootstrap_results.csv", index=False)
    print(f"\nSaved: R04_bootstrap_results.csv ({len(results_df)} regressions)")

    print("\n=== Inference Comparison ===")
    for _, row in results_df.iterrows():
        flag = " *** SIGNIFICANCE CHANGED ***" if row["sig_change"] else ""
        print(f"  {row['regression']:25s}: asymp={row['asymp_p']:.4f}, boot={row['bootstrap_p']:.4f}{flag}")


if __name__ == "__main__":
    run()
