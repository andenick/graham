#!/usr/bin/env python3
"""
R06: Markov Regime Switching — detect structural breaks in profit rate dynamics.

Endogenous regime detection vs hardcoded recession dates.
Expects: pre-GFC, post-GFC, post-COVID as distinct regimes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 1990


def build_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Annual aggregate profit rate series."""
    results = []
    for year, grp in df.groupby("fiscal_year"):
        ta = grp["total_assets"].fillna(0)
        total_ta = ta.sum()
        if total_ta == 0:
            continue
        w = ta / total_ta

        roa = (grp["roa"].fillna(0) * w).sum()
        capex = grp["capital_expenditures"].fillna(0).abs().sum()
        inv_rate = capex / total_ta

        ie = grp["interest_expense"].fillna(0)
        oi = grp["operating_income"].fillna(0)
        has_debt = ie > 0
        zombie_share = ((has_debt) & (oi < ie)).sum() / has_debt.sum() if has_debt.sum() > 0 else 0

        leverage = grp["total_liabilities"].fillna(0).sum() / grp["stockholders_equity"].fillna(1).clip(lower=1).sum()

        results.append({
            "fiscal_year": year,
            "profit_rate": roa,
            "investment_rate": inv_rate,
            "zombie_share": zombie_share,
            "leverage": leverage,
            "n_firms": grp["cik"].nunique(),
        })
    return pd.DataFrame(results).sort_values("fiscal_year").reset_index(drop=True)


def fit_markov_model(series: pd.Series, n_regimes: int, name: str) -> dict:
    """Fit Markov switching regression."""
    series = series.dropna()
    if len(series) < 15:
        return {"error": "insufficient data", "name": name}

    try:
        # AR(1) with switching mean and variance
        model = MarkovRegression(
            series, k_regimes=n_regimes, order=1,
            switching_variance=True, switching_trend=True,
        )
        result = model.fit(maxiter=1000, em_iter=200, disp=False)

        output = {
            "name": name,
            "n_regimes": n_regimes,
            "aic": round(result.aic, 2),
            "bic": round(result.bic, 2),
            "llf": round(result.llf, 2),
            "n_obs": len(series),
        }

        # Regime parameters
        for r in range(n_regimes):
            output[f"regime{r}_mean"] = round(result.params[f"const[{r}]"], 4) if f"const[{r}]" in result.params.index else np.nan
            output[f"regime{r}_var"] = round(result.params[f"sigma2[{r}]"], 6) if f"sigma2[{r}]" in result.params.index else np.nan

        # Transition matrix
        for i in range(n_regimes):
            for j in range(n_regimes):
                key = f"p[{i}->{j}]"
                tp = result.transition_marginal_effects if hasattr(result, "transition_marginal_effects") else None
                # Get from regime_transition_matrix
                try:
                    output[f"transition_{i}_{j}"] = round(result.regime_transition[i, j], 4)
                except Exception:
                    pass

        # Smoothed probabilities
        probs = result.smoothed_marginal_probabilities
        output["smoothed_probs_available"] = True

        return output, result

    except Exception as e:
        return {"error": str(e), "name": name}, None


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR]
    print(f"Loaded {len(df):,} records (from {MIN_YEAR})")

    agg = build_aggregate(df)
    print(f"Aggregate series: {len(agg)} years ({agg['fiscal_year'].min()}-{agg['fiscal_year'].max()})")

    all_results = []

    # --- Profit rate regime switching ---
    print("\n=== Profit Rate Regime Switching ===")

    for n_reg in [2, 3]:
        print(f"\n--- {n_reg}-Regime Model ---")
        output, model = fit_markov_model(agg["profit_rate"], n_reg, f"profit_rate_{n_reg}reg")

        if isinstance(output, dict) and "error" in output:
            print(f"  Error: {output['error']}")
            all_results.append(output)
        else:
            print(f"  AIC: {output['aic']}, BIC: {output['bic']}")
            for r in range(n_reg):
                mean_key = f"regime{r}_mean"
                var_key = f"regime{r}_var"
                if mean_key in output:
                    print(f"  Regime {r}: mean={output[mean_key]:.4f}, var={output.get(var_key, 'N/A')}")
            all_results.append(output)

            # Extract smoothed probabilities
            if model is not None:
                try:
                    probs = model.smoothed_marginal_probabilities
                    prob_df = pd.DataFrame(probs)
                    prob_df.columns = [f"regime_{i}_prob" for i in range(n_reg)]
                    prob_df["fiscal_year"] = agg["fiscal_year"].iloc[-len(prob_df):].values
                    prob_df["profit_rate"] = agg["profit_rate"].iloc[-len(prob_df):].values

                    # Find dominant regime per year
                    prob_df["dominant_regime"] = prob_df[[f"regime_{i}_prob" for i in range(n_reg)]].idxmax(axis=1)
                    prob_df["dominant_regime"] = prob_df["dominant_regime"].str.extract(r"(\d+)").astype(int)

                    prob_df.to_csv(DATA_DIR / f"R06_regime_probs_{n_reg}reg.csv", index=False)
                    print(f"  Saved: R06_regime_probs_{n_reg}reg.csv")

                    # Show regime assignments
                    for _, row in prob_df.iterrows():
                        yr = int(row["fiscal_year"])
                        reg = int(row["dominant_regime"])
                        conf = row[f"regime_{reg}_prob"]
                        if conf > 0.7:
                            print(f"    {yr}: Regime {reg} ({conf:.1%})")
                except Exception as e:
                    print(f"  Could not extract probabilities: {e}")

    # --- Investment rate regime switching ---
    print("\n=== Investment Rate Regime Switching ===")
    output, model = fit_markov_model(agg["investment_rate"], 2, "investment_rate_2reg")
    if isinstance(output, dict) and "error" not in output:
        print(f"  AIC: {output['aic']}, BIC: {output['bic']}")
        all_results.append(output)
    elif isinstance(output, dict):
        print(f"  Error: {output.get('error', 'unknown')}")

    # --- Compare 2 vs 3 regime ---
    r2 = [r for r in all_results if isinstance(r, dict) and r.get("name") == "profit_rate_2reg" and "aic" in r]
    r3 = [r for r in all_results if isinstance(r, dict) and r.get("name") == "profit_rate_3reg" and "aic" in r]
    if r2 and r3:
        print(f"\n=== Model Comparison ===")
        print(f"  2-regime AIC: {r2[0]['aic']}, BIC: {r2[0]['bic']}")
        print(f"  3-regime AIC: {r3[0]['aic']}, BIC: {r3[0]['bic']}")
        if r3[0]["bic"] < r2[0]["bic"]:
            print(f"  → 3-regime preferred by BIC")
        else:
            print(f"  → 2-regime preferred by BIC (parsimony)")

    # Save parameters
    params_df = pd.DataFrame([r for r in all_results if isinstance(r, dict)])
    params_df.to_csv(DATA_DIR / "R06_regime_parameters.csv", index=False)
    print(f"\nSaved: {DATA_DIR / 'R06_regime_parameters.csv'}")


if __name__ == "__main__":
    run()
