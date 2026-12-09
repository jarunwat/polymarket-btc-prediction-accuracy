"""Exploratory Data Analysis (EDA) for Polymarket Bitcoin prediction contracts."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "polymarket_btc_dataset.xlsx"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

TARGET_COL = "Unnamed: 5"
FEATURE_COLS = [
    "Distance to Strike",
    "Momentum (Change%)",
    "Volatility",
    "BTC_Vol",
    "Volume (Polymarket)",
    "Interest rate (Fed Rate)",
    "US Dollar Index -  (DXY)",
]


def load_normalized_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Min-Max normalized dataset from Excel."""
    return pd.read_excel(data_path, sheet_name="Normalize")


def generate_eda_plots(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """Generate and save target distribution, feature histograms, and correlation heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_palette("muted")

    df_plot = df[FEATURE_COLS].astype(float).copy()
    df_plot["Status"] = df[TARGET_COL].astype(int).map({0: "Incorrect (0)", 1: "Correct (1)"})

    # 1. Target class distribution
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.countplot(data=df_plot, x="Status", hue="Status", palette="Set2", legend=False, ax=ax)
    ax.set_title("Distribution of Prediction Accuracy (Target Variable)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Prediction Status", fontsize=11)
    ax.set_ylabel("Count (Number of Events)", fontsize=11)
    for patch in ax.patches:
        height = int(patch.get_height())
        ax.annotate(
            f"{height}",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(output_dir / "target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Key feature distributions (Distance to Strike & Volatility)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(df_plot["Distance to Strike"], kde=True, color="skyblue", ax=axes[0])
    axes[0].set_title("Distribution of Distance to Strike", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Normalized Distance to Strike")
    axes[0].set_ylabel("Frequency")

    sns.histplot(df_plot["Volatility"], kde=True, color="salmon", ax=axes[1])
    axes[1].set_title("Distribution of Market Volatility", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Normalized Volatility")
    axes[1].set_ylabel("Frequency")

    fig.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Correlation matrix heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    corr_matrix = df_plot[FEATURE_COLS].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Independent Variables", fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    dataset = load_normalized_data()
    generate_eda_plots(dataset)
    print(f"Saved EDA plots to {FIGURES_DIR}")
