# FT-Transformer Market-Cap Forecasting

## Project Overview

This project develops a machine learning and deep learning pipeline to forecast next-quarter market capitalization for U.S.-listed technology firms.

The project was completed as my final-year thesis for the Bachelor of Engineering in Artificial Intelligence programme at Xiamen University Malaysia. It explores whether a Feature-Tokenizer Transformer-style model can learn useful patterns from quarterly financial fundamentals, market-risk indicators, and lagged historical features for firm-level market-cap forecasting.

The project includes data preprocessing, feature engineering, baseline modeling, FT-Transformer-style model implementation, model evaluation, and a lightweight Streamlit prototype.

## Problem Statement

Technology firms often experience rapid changes in valuation due to financial performance, market sentiment, volatility, and macro-level market movements. Traditional forecasting methods may struggle to capture complex nonlinear relationships across many firm-level and market-level indicators.

This project aims to build a forecasting pipeline that can use structured financial and market data to predict next-quarter market capitalization, while avoiding common time-series issues such as data leakage.

## Dataset

The final dataset was built from U.S.-listed technology firms using quarterly financial fundamentals and market-risk indicators.

| Item | Description |
|---|---|
| Company universe | Approximately 325 U.S.-listed technology firms |
| Time period | 2010 Q1 to 2025 Q1 |
| Final labeled samples | 14,091 firm-quarter samples |
| Feature count | 209 engineered features |
| Data type | Firm-level quarterly panel data |
| Split strategy | Chronological train / validation / test split |

The company universe was based on U.S.-listed technology coverage, including firms from VGT, NASDAQ-100 Technology Sector, and S&P 500 Information Technology coverage.

## Data Sources

The project used:

- Sharadar SF1 quarterly financial fundamentals
- Cboe VIX data
- Market-related indicators
- Firm-level historical quarterly features

Raw data files are not included in this repository if they are restricted, licensed, or not suitable for public redistribution.

## Feature Engineering

The preprocessing pipeline included:

- Missing value handling
- Financial feature selection
- Market-risk feature integration
- Lag feature construction
- Chronological data splitting
- Train / validation / test preparation
- Transformation configuration for model-ready features

The final model-ready dataset contained 209 engineered financial, market-risk, and lagged features.

## Train / Validation / Test Split

A chronological split was used to reduce the risk of data leakage.

| Split | Period |
|---|---|
| Train | 2010 Q1 to 2022 Q4 |
| Validation | 2023 Q1 to 2023 Q4 |
| Test | 2024 Q1 to 2025 Q1 |

This setup ensures that the model is evaluated on future periods not seen during training.

## Methodology

The project compares a traditional machine learning baseline with a deep learning tabular model.

### Baseline Model

- XGBoost Regressor
- Used as the main baseline for structured tabular forecasting

### Deep Learning Model

- FT-Transformer-style model implemented using PyTorch
- Designed for tabular data with feature-tokenizer style representation
- Trained and evaluated using chronological validation and test sets

## Results

| Model | MAPE | RMSE | R² |
|---|---:|---:|---:|
| XGBoost | 20.11% | 8.99 × 10¹⁰ USD | 0.945 |
| FT-Transformer | 19.17% | 6.03 × 10¹⁰ USD | 0.975 |

The FT-Transformer-style model achieved better performance than the XGBoost baseline across the main evaluation metrics.

## Streamlit Prototype

A lightweight Streamlit application was developed to demonstrate the forecasting workflow using a saved PyTorch model.

The prototype supports the project demonstration by showing how the trained model can be connected to a simple user-facing application.

## Tech Stack

- Python
- pandas
- NumPy
- PyTorch
- XGBoost
- Streamlit
- CSV / parquet processing
- Jupyter Notebook

## Repository Structure

```text
FYP-FT-Transformer/
├── notebooks/
│   ├── 1_Data_Preprocessing.ipynb
│   ├── 2_Model_Implementation.ipynb
│   └── 3_Experiments.ipynb
├── app/
│   └── lightweight_application.py
├── results/
├── README.md
├── requirements.txt
└── .gitignore
