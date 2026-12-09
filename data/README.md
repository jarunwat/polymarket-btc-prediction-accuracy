# Dataset & Feature Engineering Documentation

## Overview
`polymarket_btc_dataset.xlsx` contains **1,475 resolved binary prediction contracts** collected from Polymarket (`September 2025 – April 2026`).

- **Contract Filter:** Strictly restricted to upward-target binary contracts matching `"Bitcoin above [Price Target] on [Date]?"` (downward and range-bound contracts were excluded for structural consistency).
- **Workbook Sheets:**
  - `Data`: Merged raw observations across all sources.
  - `Mean`: Summary statistics (Mean, Max, Min) used for Min-Max scaling.
  - `Normalize`: Min-Max `[0, 1]` scaled features and binary target column (`Unnamed: 5`, derived from `สถานะ`: `Yes -> 1`, `No -> 0`).
  - `Binary Logistic Regression`: Spreadsheet-level logit verification sheet.

## Data Sources
| Variable | Role | Source | Link / Series |
| :--- | :--- | :--- | :--- |
| Prediction Outcome (`Y`) | Target (`1 = Correct`, `0 = Incorrect`) | Polymarket | https://polymarket.com/crypto |
| `Distance to Strike` ($X_1$) | Feature (Retained) | Investing.com + Polymarket | `(Price Target - 30D_Skip14_MA) / 30D_Skip14_MA` |
| `Momentum (Change%)` ($X_2$) | Feature (Retained) | Investing.com | https://www.investing.com/crypto/bitcoin/historical-data |
| `Volatility` ($X_3$) | Feature (Retained) | Satochi | https://satochi.co/ |
| `BTC_Vol` ($X_4$) | Feature (Retained) | Investing.com | https://www.investing.com/crypto/bitcoin/historical-data |
| `Volume (Polymarket)` ($X_5$) | Feature (Dropped, $p = 0.308$) | Polymarket | https://polymarket.com/crypto |
| `Interest rate (Fed Rate)` ($X_6$) | Feature (Retained) | FRED | https://fred.stlouisfed.org/series/dff |
| `US Dollar Index -  (DXY)` ($X_7$) | Feature (Retained) | FRED | https://fred.stlouisfed.org/series/DTWEXBGS |
