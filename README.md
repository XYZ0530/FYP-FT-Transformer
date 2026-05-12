# FT-Transformer Market Capitalization Forecasting

## Project Overview

This repository documents my final-year project on forecasting next-quarter market capitalization for U.S.-listed technology firms using quarterly fundamentals, market-risk indicators, and lagged historical features.

The project compares a deep learning tabular model based on the FT-Transformer architecture against an XGBoost baseline. The final FT-Transformer model achieved stronger held-out test performance than XGBoost, with R2 of 0.975 and MAPE of 19.17%.

## Problem Statement

Market capitalization is a key measure of firm value, but technology firms can experience large valuation shifts due to earnings performance, growth expectations, volatility, and broader market risk. The objective of this project is to forecast next-quarter market capitalization from structured quarterly financial data while using a chronological evaluation setup to reduce data leakage.

## Dataset

The final dataset is a firm-quarter panel built from approximately 325 U.S.-listed technology firms.

| Item | Final project fact |
|---|---:|
| Company universe | Approximately 325 U.S.-listed technology firms |
| Time period | 2010 Q1 to 2025 Q1 |
| Labeled samples | 14,091 firm-quarter samples |
| Engineered features | 209 financial, market-risk, and lagged features |
| Target | Next-quarter market capitalization |
| Split strategy | Chronological train / validation / test split |

## Data Sources

The project uses two main data sources:

- Sharadar SF1 quarterly fundamentals for firm-level accounting and market data.
- Cboe VIX data for market-risk and volatility features.

Raw Sharadar data is not included in this public repository because it may be subject to licensing and redistribution restrictions.

## Feature Engineering

The preprocessing pipeline constructs a model-ready quarterly panel with:

- cleaned and aligned quarterly firm observations
- financial fundamentals and derived financial indicators
- Cboe VIX market-risk features
- lagged historical features
- target variables for next-quarter market capitalization
- transformation metadata for reproducible preprocessing

The final model-ready feature set contains 209 engineered features.

## Train / Validation / Test Split

A chronological split was used so that validation and test periods occur after the training period. This is important for a forecasting task because random splits can leak future information into training.

The final thesis evaluation reports 14,091 labeled firm-quarter samples across the chronological train, validation, and test sets.

## Methodology

Two model families were compared:

| Model | Role |
|---|---|
| XGBoost Regressor | Baseline model for structured tabular forecasting |
| FT-Transformer | Main deep learning model for tabular financial forecasting |

The FT-Transformer model was implemented in PyTorch and trained using engineered financial, market-risk, and lagged features. The Streamlit prototype uses a saved PyTorch model checkpoint for inference.

## Results

Final held-out test results:

| Model | MAPE | R2 |
|---|---:|---:|
| XGBoost baseline | 20.11% | 0.945 |
| FT-Transformer | 19.17% | 0.975 |

The FT-Transformer improved MAPE by 0.94 percentage points and improved R2 by 0.030 compared with the XGBoost baseline.

## Streamlit Prototype

A lightweight Streamlit prototype was built to demonstrate model inference using a saved PyTorch model. The prototype loads the trained FT-Transformer checkpoint and model-ready serve data, lets a user select a ticker, and displays the predicted next-quarter market capitalization.

The prototype is intended as a project demonstration, not as financial advice or a production trading system.

## Tech Stack

- Python
- pandas
- NumPy
- scikit-learn
- PyTorch
- XGBoost
- Streamlit
- Jupyter Notebook
- yfinance

## Repository Structure

Recommended portfolio structure:

```text
FYP-FT-Transformer/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- config/
|   `-- config.example.json
|-- docs/
|   `-- APP_INFO.md
|-- notebooks/
|   |-- 1_Data_Preprocessing.ipynb
|   |-- 2_Model_Implementation.ipynb
|   `-- 3_Experiments.ipynb
|-- app/
|   `-- streamlit_app.py
|-- models/
|   `-- README.md
|-- results/
|   `-- final_metrics.csv
`-- data/
    `-- sample/
        `-- README.md
```

Large private datasets should not be committed. If sample data is included, it should be small, anonymized where appropriate, and clearly marked as sample/demo data.

## How to Run

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local runtime config from the example:

```bash
cp config/config.example.json config/config.json
```

On Windows PowerShell:

```powershell
Copy-Item config/config.example.json config/config.json
```

Then edit `config/config.json` so it points to your local private model-ready files and checkpoint. The default expected local paths are:

```text
data/private/sf1_326_quarterly_eng_hybrid_demo_CUT_WITH_VIX_LAG_2024_TRAIN.csv
data/private/sf1_326_quarterly_eng_hybrid_demo_CUT_WITH_VIX_LAG_2024_SERVE.csv
data/private/ticker_info_us_enriched.csv
models/ftt_plus_best.pt
```

Run the Streamlit prototype:

```bash
streamlit run app/streamlit_app.py
```

## Notes on Data Availability

The full raw dataset is not distributed in this repository. The project depends on Sharadar SF1 data, which may require a valid data subscription or API access. Public users should recreate the dataset using their own data access or use a small sample dataset if one is provided.

Do not commit API keys, raw licensed datasets, local cache files, or generated prediction exports.

## Limitations

- The model is trained on approximately 325 U.S.-listed technology firms, so results may not generalize to other sectors or markets.
- The target is next-quarter market capitalization, which is affected by many external factors not fully captured by quarterly fundamentals or VIX features.
- The Streamlit prototype is a demonstration interface and is not intended for investment decision-making.
- Reproducing the full pipeline requires access to the same or equivalent financial data sources.
- Model performance is measured on historical data and does not guarantee future forecasting accuracy.

## What I Learned

- How to build a chronological machine learning pipeline for financial forecasting.
- How to engineer quarterly panel features from firm fundamentals and market-risk data.
- How to compare a deep learning tabular model against a strong gradient boosting baseline.
- How to evaluate forecasting models while reducing data leakage risk.
- How to package a trained PyTorch model behind a lightweight Streamlit prototype.

## Resume Summary

Built an FT-Transformer-based market capitalization forecasting system for approximately 325 U.S.-listed technology firms using Sharadar SF1 quarterly fundamentals and Cboe VIX data from 2010 Q1 to 2025 Q1. Engineered 209 financial, market-risk, and lagged features across 14,091 labeled firm-quarter samples, evaluated models with a chronological train/validation/test split, and improved test performance over an XGBoost baseline from 20.11% to 19.17% MAPE and from 0.945 to 0.975 R2. Developed a Streamlit prototype backed by a saved PyTorch model for interactive forecasting demonstration.
