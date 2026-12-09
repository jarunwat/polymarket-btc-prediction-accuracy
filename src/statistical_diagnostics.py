"""Statistical diagnostics: Wald backward selection, VIF, LLR, Pseudo-R2, and Hosmer-Lemeshow test."""

from pathlib import Path
import pandas as pd
from scipy.stats import chi2
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "polymarket_btc_dataset.xlsx"

TARGET_COL = "Unnamed: 5"
FULL_FEATURES = [
    "Distance to Strike",
    "Momentum (Change%)",
    "Volatility",
    "BTC_Vol",
    "Volume (Polymarket)",
    "Interest rate (Fed Rate)",
    "US Dollar Index -  (DXY)",
]
REDUCED_FEATURES = [c for c in FULL_FEATURES if c != "Volume (Polymarket)"]


def hosmer_lemeshow_test(y_true: pd.Series, y_prob: pd.Series, groups: int = 10):
    """Compute Hosmer-Lemeshow decile calibration table, Chi-square statistic, and p-value."""
    hl_df = pd.DataFrame({"y_true": y_true, "y_prob": y_prob})
    hl_df["group"] = pd.qcut(hl_df["y_prob"], q=groups, duplicates="drop")
    grouped = hl_df.groupby("group", observed=False)

    table = pd.DataFrame({
        "Total": grouped.size(),
        "Observed_Y1": grouped["y_true"].sum(),
        "Expected_Y1": grouped["y_prob"].sum(),
    })
    table["Observed_Y0"] = table["Total"] - table["Observed_Y1"]
    table["Expected_Y0"] = table["Total"] - table["Expected_Y1"]

    chi2_terms = (
        ((table["Observed_Y1"] - table["Expected_Y1"]) ** 2) / table["Expected_Y1"]
        + ((table["Observed_Y0"] - table["Expected_Y0"]) ** 2) / table["Expected_Y0"]
    )
    chi2_stat = float(chi2_terms.sum())
    df_hl = len(table) - 2
    p_value = float(1.0 - chi2.cdf(chi2_stat, df_hl))
    return table, chi2_stat, df_hl, p_value


def compute_vif(X_with_const: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) for each predictor column."""
    rows = []
    for idx, col in enumerate(X_with_const.columns):
        if col == "const":
            continue
        rows.append({
            "Feature": col,
            "VIF": round(float(variance_inflation_factor(X_with_const.values, idx)), 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_excel(DATA_PATH, sheet_name="Normalize")
    y = df[TARGET_COL].astype(int)

    # 1. Full 7-variable model (Wald test for variable elimination)
    X_full = sm.add_constant(df[FULL_FEATURES].astype(float))
    full_res = sm.Logit(y, X_full).fit(disp=False)
    print("=" * 65)
    print("FULL 7-VARIABLE LOGIT MODEL (MLE)")
    print("=" * 65)
    print(full_res.summary())

    # 2. Reduced 6-variable model (after dropping Volume (Polymarket), p = 0.308)
    X_reduced = sm.add_constant(df[REDUCED_FEATURES].astype(float))
    reduced_res = sm.Logit(y, X_reduced).fit(disp=False)
    print("\n" + "=" * 65)
    print("REDUCED 6-VARIABLE LOGIT MODEL (MLE)")
    print("=" * 65)
    print(reduced_res.summary())
    print(f"McFadden Pseudo-R2: {reduced_res.prsquared:.4f}")
    print(f"LLR p-value:        {reduced_res.llr_pvalue:.3e}")

    # 3. Multicollinearity check (VIF)
    print("\n" + "=" * 65)
    print("VARIANCE INFLATION FACTOR (REDUCED MODEL)")
    print("=" * 65)
    print(compute_vif(X_reduced).to_string(index=False))

    # 4. Hosmer-Lemeshow Goodness-of-Fit test
    pred_probs = reduced_res.predict(X_reduced)
    hl_table, chi2_stat, df_hl, p_val = hosmer_lemeshow_test(y, pred_probs)
    print("\n" + "=" * 65)
    print("HOSMER-LEMESHOW GOODNESS-OF-FIT TEST (10 DECILES)")
    print("=" * 65)
    print(hl_table)
    print(f"\nChi-Square = {chi2_stat:.4f}, df = {df_hl}, p-value = {p_val:.4f}")


if __name__ == "__main__":
    main()
