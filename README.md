# Factors Affecting Bitcoin Prediction Accuracy on Polymarket

An end-to-end statistical inference and machine learning pipeline evaluating the **"Wisdom of the Crowd"** hypothesis on decentralized prediction markets. Using **1,475 resolved binary Bitcoin contracts** from Polymarket (`September 2025 – April 2026`), this project models what technical and macroeconomic factors drive crowd prediction accuracy (`Y = 1` Correct vs. `Y = 0` Incorrect).

**Tech Stack:** `Python` · `statsmodels` · `scikit-learn` · `pandas` · `scipy` · `Selenium` · `openpyxl` · `matplotlib` · `seaborn`

---

## Key Findings

- **Betting Volume Does Not Guarantee Crowd Accuracy:** Contrary to the naive *Wisdom of the Crowd* assumption, `Polymarket Volume` showed no statistically significant relationship with contract accuracy (`Wald p = 0.308`) and was eliminated via backward selection—suggesting speculative FOMO can overwhelm rational aggregation in crypto markets.
- **Strong Discriminatory Power:** The 6-feature L2 Logistic Regression model achieves **`0.8810` ROC-AUC** and **`80.68%` test accuracy (`238/295`)** at `threshold = 0.50`, with **`86.23%` Specificity** (`23` False Positives vs. `34` False Negatives), making it well-suited as a conservative risk-filtering tool.
- **Primary Accuracy Drivers (L2 Odds Ratios):**
  - **Positive Drivers:** Price `Momentum` (`OR = 5.2113`) and `DXY` (`OR = 2.8731`) increase prediction accuracy odds during clearer directional regimes.
  - **Negative Drivers:** `Distance to Strike` (`OR = 0.0001`), `BTC_Vol` (`OR = 0.0236`), `Volatility` (`OR = 0.0446`), and `Fed Rate` (`OR = 0.8275`) reduce accuracy odds as extreme targets and market noise increase mispricing risk.

---

## Dataset & Feature Engineering

- **Sample Scope:** `1,475` resolved Polymarket contracts covering `September 2025 – April 2026`, strictly filtered to upward-target binary questions (`"Bitcoin above [Price Target] on [Date]?"`). Downward and range-bound contracts were excluded for structural consistency.
- **Target Variable (`Y`):** `1` = Correct market resolution, `0` = Incorrect market resolution *(documented in report Tables 4 & 11 as `653` Correct / `822` Incorrect; final normalized sheet & test split reflect `640` Correct / `835` Incorrect)*.
- **Preprocessing:** Multi-source merging in Excel (`data/polymarket_btc_dataset.xlsx`), Min-Max normalization to `[0, 1]`, and stratified `80:20` train-test split (`1,180` train / `295` test, `random_state=42`).

| Feature | Definition | Source | Status in Final Model |
| :--- | :--- | :--- | :--- |
| `Distance to Strike` ($X_1$) | `(Strike - 30D_Skip14_MA) / 30D_Skip14_MA` | Polymarket + Investing.com | **Retained** ($p < 0.001$) |
| `Momentum (Change%)` ($X_2$) | Daily BTC price % change | Investing.com | **Retained** ($p < 0.001$) |
| `Volatility` ($X_3$) | 30-day BTC/USD volatility index | Satochi (`satochi.co`) | **Retained** ($p < 0.001$) |
| `BTC_Vol` ($X_4$) | Daily spot BTC market trading volume | Investing.com | **Retained** ($p < 0.001$) |
| `Volume (Polymarket)` ($X_5$) | Contract betting volume (USD) | Polymarket | **Dropped** ($p = 0.308$) |
| `Interest rate (Fed Rate)` ($X_6$) | Federal Funds Effective Rate (`DFF`) | FRED | **Retained** ($p < 0.05$) |
| `US Dollar Index -  (DXY)` ($X_7$) | Trade Weighted U.S. Dollar Index (`DTWEXBGS`) | FRED | **Retained** ($p < 0.01$) |

---

## Statistical Diagnostics & Model Performance

### 1. Econometric Diagnostics (`statsmodels` MLE, Reduced 6-Variable Model)
- **Multicollinearity (VIF):** `1.12 – 1.68` reported across predictors (well below `< 5` threshold; `1.05 – 1.57` directly on the 6 normalized features).
- **Overall Model Fit (`n = 1,475`):** Null Log-Likelihood = `-1009.5` | Fitted Log-Likelihood = `-609.01` | LLR `p = 9.829e-170 < 0.001`.
- **McFadden Pseudo-$R^2$:** **`0.3967`** (*Excellent Fit* under the `0.20 – 0.40` criterion).
- **Hosmer-Lemeshow Goodness-of-Fit (10 Deciles):** $\chi^2 = 7.2248$, `df = 8`, `p = 0.5126 > 0.05` (well-calibrated across all risk deciles).

### 2. Predictive Evaluation (`scikit-learn` L2 Logistic Regression, `n_test = 295`)

| Metric | Threshold = `0.50` (Default / Max Acc) | Threshold = `0.60` (High-Conviction Filter) |
| :--- | :---: | :---: |
| **Accuracy** | **80.68%** (`238/295`) | 76.95% |
| **ROC-AUC** | **0.8810** | 0.8810 |
| **Precision** | 80.34% | **83.33%** |
| **Sensitivity (Recall)** | 73.44% | 65.62% |
| **Specificity** | **86.23%** | 91.02% |
| **F1-Score** | **76.73%** | 68.81% |
| **Confusion Matrix** | `TP=94, TN=144, FP=23, FN=34` | `TP=75, TN=152, FP=15, FN=53` |

### 3. Feature Coefficients & Odds Ratios (L2-Penalized Reduced Model)

| Feature | $\beta$ Coefficient | Odds Ratio ($\exp(\beta)$) | Effect on Accuracy Odds |
| :--- | :---: | :---: | :--- |
| `Momentum (Change%)` | `+1.6508` | `5.2113` | Positive (+) |
| `US Dollar Index -  (DXY)` | `+1.0553` | `2.8731` | Positive (+) |
| `Interest rate (Fed Rate)` | `-0.1893` | `0.8275` | Negative (-) |
| `Volatility` | `-3.1091` | `0.0446` | Negative (-) |
| `BTC_Vol` | `-3.7452` | `0.0236` | Negative (-) |
| `Distance to Strike` | `-8.7734` | `0.0001` | Negative (-) |

---

## Exploratory Visualizations

<p align="center">
  <img src="outputs/figures/target_distribution.png" width="45%" alt="Target Distribution" />
  <img src="outputs/figures/correlation_matrix.png" width="48%" alt="Correlation Matrix" />
</p>

---

## Limitations & Future Work

1. **Linear Decision Boundary:** Binary Logistic Regression captures linear log-odds relationships; benchmarking non-linear models (Random Forest, XGBoost, Neural Networks) is a natural next step.
2. **Omitted Sentiment Signals:** Quantitative price, volume, and macro features exclude qualitative market sentiment (e.g., Crypto Fear & Greed Index, news/social media NLP).
3. **Contract Scope Generalization:** Findings apply specifically to upward-target Bitcoin contracts (`"Bitcoin above [Price] on [Date]?"`) and may not generalize directly to range-bound markets or altcoins.
4. **L2 Regularization Shrinkage:** `scikit-learn`'s default L2 Ridge penalty shrinks coefficient magnitudes compared to unpenalized `statsmodels` MLE, though all predictor directionalities remain consistent.

---

## Project Structure

```text
polymarket-btc-prediction-accuracy/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   └── polymarket_btc_dataset.xlsx
├── docs/
│   └── research_report_th.pdf         # Full Thai research text (Ch. 1–5 & Bibliography)
├── src/
│   ├── scraping/
│   │   ├── scrape_polymarket.py       # Selenium scraper for Polymarket daily contracts
│   │   └── scrape_btc_history.py      # Selenium scraper for Investing.com BTC historical data
│   ├── eda.py                         # Target distribution, histograms, correlation heatmap
│   ├── statistical_diagnostics.py     # statsmodels Logit (Wald), VIF, LLR, Pseudo-R2, Hosmer-Lemeshow
│   └── train_evaluate.py              # scikit-learn L2 Logistic Regression & threshold sensitivity (0.10–0.90)
└── outputs/
    └── figures/
        ├── target_distribution.png
        ├── feature_distributions.png
        └── correlation_matrix.png
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate EDA plots
python src/eda.py

# 3. Run statistical diagnostics (Wald test, VIF, Pseudo-R2, Hosmer-Lemeshow)
python src/statistical_diagnostics.py

# 4. Train L2 Logistic Regression & run threshold sensitivity (0.10–0.90)
python src/train_evaluate.py
```

*(Note: `src/scraping/` scripts require local Google Chrome for live re-scraping and are decoupled from the reproducible modeling pipeline using `data/polymarket_btc_dataset.xlsx`.)*

---

## Author & Documentation

**Jarunwat Multakan** — Department of Industrial Engineering, Faculty of Engineering, Chulalongkorn University (`Feb 2026 – May 2026`)
- End-to-end individual execution: automated scraping pipeline, data preparation, statistical diagnostics, predictive modeling, and research documentation.
- **Full Research Text (Thai):** [docs/research_report_th.pdf](docs/research_report_th.pdf) (Chapters 1–5, Tables 1–14, and Bibliography).
