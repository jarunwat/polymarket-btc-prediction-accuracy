"""Train and evaluate the 6-feature L2 Logistic Regression model with threshold sensitivity analysis."""

from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
import statsmodels.api as sm

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "polymarket_btc_dataset.xlsx"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

TARGET_COL = "Unnamed: 5"
REDUCED_FEATURES = [
    "Distance to Strike",
    "Momentum (Change%)",
    "Volatility",
    "BTC_Vol",
    "Interest rate (Fed Rate)",
    "US Dollar Index -  (DXY)",
]


def run_training_and_evaluation() -> None:
    df = pd.read_excel(DATA_PATH, sheet_name="Normalize")
    X = df[REDUCED_FEATURES].astype(float)
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # L2-penalized Logistic Regression (scikit-learn default)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("=" * 60)
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Accuracy (Threshold 0.50): {acc:.4f} ({acc * 100:.2f}%)")
    print(f"ROC-AUC:                   {auc:.4f}")
    print("=" * 60)
    print("\nConfusion Matrix (TN, FP / FN, TP):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Incorrect (0)", "Correct (1)"]))

    coef_df = pd.DataFrame({
        "Feature": REDUCED_FEATURES,
        "Coefficient": model.coef_[0],
        "Odds_Ratio": np.exp(model.coef_[0]),
    }).sort_values("Coefficient", ascending=False)
    print("Model Coefficients & Odds Ratios:")
    print(coef_df.to_string(index=False))
    print(f"\nIntercept: {model.intercept_[0]:.4f}")

    # Train-set statsmodels p-values for reference
    X_train_sm = sm.add_constant(X_train)
    sm_res = sm.Logit(y_train, X_train_sm).fit(maxiter=1000, disp=False)
    conf_int = sm_res.conf_int().iloc[1:]
    p_values = sm_res.pvalues[1:]
    pvalue_df = pd.DataFrame({
        "Feature": REDUCED_FEATURES,
        "Coefficient_MLE": sm_res.params[1:].values,
        "Std_Error": sm_res.bse[1:].values,
        "Z_Score": sm_res.tvalues[1:].values,
        "P_Value": p_values.values,
        "CI_Lower_95": conf_int[0].values,
        "CI_Upper_95": conf_int[1].values,
    }).sort_values("P_Value")

    # Threshold Sensitivity Analysis (0.10 to 0.90)
    thresholds = np.arange(0.10, 0.91, 0.05)
    sensitivity_rows = []
    for thresh in thresholds:
        y_pred_t = (y_pred_proba >= thresh).astype(int)
        cm_t = confusion_matrix(y_test, y_pred_t)
        tn, fp, fn, tp = cm_t.ravel() if cm_t.size == 4 else (cm_t[0, 0], 0, 0, 0)
        sensitivity_rows.append({
            "Threshold": round(float(thresh), 2),
            "Accuracy": round(float(accuracy_score(y_test, y_pred_t)), 4),
            "Precision": round(float(precision_score(y_test, y_pred_t, zero_division=0)), 4),
            "Sensitivity (Recall)": round(float(recall_score(y_test, y_pred_t, zero_division=0)), 4),
            "Specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4),
            "F1-Score": round(float(f1_score(y_test, y_pred_t, zero_division=0)), 4),
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
        })
    sens_df = pd.DataFrame(sensitivity_rows)
    best_idx = sens_df["Accuracy"].idxmax()
    best_thresh = sens_df.loc[best_idx, "Threshold"]
    best_acc = sens_df.loc[best_idx, "Accuracy"]

    # 4-in-1 Evaluation Figure
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 11))
    fig.suptitle(
        "Binary Logistic Regression - BTC Prediction Accuracy on Polymarket",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(sens_df["Threshold"], sens_df["Accuracy"], "o-", label="Accuracy")
    ax1.plot(sens_df["Threshold"], sens_df["Sensitivity (Recall)"], "s-", label="Sensitivity (Recall)")
    ax1.plot(sens_df["Threshold"], sens_df["Specificity"], "^-", label="Specificity")
    ax1.plot(sens_df["Threshold"], sens_df["F1-Score"], "D-", label="F1-Score")
    ax1.axvline(0.50, color="gray", ls="--", label="Default (0.50)")
    ax1.set_title("Threshold Sensitivity Analysis")
    ax1.set_xlabel("Threshold")
    ax1.set_ylabel("Score")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    colors = ["gold" if t == best_thresh else "steelblue" for t in sens_df["Threshold"]]
    ax2.bar(sens_df["Threshold"], sens_df["Accuracy"], width=0.04, color=colors)
    ax2.set_title("Accuracy at Each Threshold")
    ax2.set_xlabel("Threshold")
    ax2.set_ylabel("Accuracy")
    ax2.grid(axis="y", alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(cm, cmap="Blues")
    ax3.set_title("Confusion Matrix (Threshold = 0.50)")
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("Actual")
    ax3.set_xticks([0, 1])
    ax3.set_yticks([0, 1])
    ax3.set_xticklabels(["Incorrect (0)", "Correct (1)"])
    ax3.set_yticklabels(["Incorrect (0)", "Correct (1)"])
    for i in range(2):
        for j in range(2):
            ax3.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=13,
            )

    ax4 = fig.add_subplot(gs[1, 1])
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    ax4.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {auc:.4f})")
    ax4.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax4.set_title("ROC Curve")
    ax4.set_xlabel("False Positive Rate")
    ax4.set_ylabel("True Positive Rate")
    ax4.grid(alpha=0.3)
    ax4.legend(loc="lower right")

    fig_path = FIGURES_DIR / "model_evaluation_summary.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Export Excel summary
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    excel_path = OUTPUTS_DIR / "model_evaluation_results.xlsx"
    with pd.ExcelWriter(excel_path) as writer:
        coef_df.to_excel(writer, sheet_name="Coefficients", index=False)
        pd.DataFrame({
            "Metric": ["Accuracy", "ROC-AUC", "Intercept", "Best Threshold", "Best Accuracy"],
            "Value": [acc, auc, model.intercept_[0], best_thresh, best_acc],
        }).to_excel(writer, sheet_name="Model_Metrics", index=False)
        pvalue_df.to_excel(writer, sheet_name="Train_P_Values", index=False)
        sens_df.to_excel(writer, sheet_name="Threshold_Sensitivity", index=False)

    print(f"\nSaved figure to {fig_path}")
    print(f"Saved results workbook to {excel_path}")


if __name__ == "__main__":
    run_training_and_evaluation()
