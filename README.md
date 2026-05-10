# FT-Transformer Market-Cap Forecasting

## Project Overview

This project forecasts next-quarter market capitalization for U.S.-listed technology firms using quarterly financial fundamentals, market-risk indicators, lag features, and deep learning.

The project was developed as my final-year thesis for the Bachelor of Engineering in Artificial Intelligence programme.

## Dataset

- Universe: approximately 325 U.S.-listed technology firms
- Period: 2010 Q1 to 2025 Q1
- Final labeled samples: 14,091 firm-quarter samples
- Features: 209 engineered financial, market-risk, and lagged features
- Split: chronological train/validation/test split

## Methodology

The project includes:

1. Financial data preprocessing
2. Missing value handling
3. Feature engineering
4. Lag feature construction
5. XGBoost baseline modeling
6. FT-Transformer-style model implementation using PyTorch
7. Model evaluation using chronological validation and test sets
8. Lightweight Streamlit prototype for prediction

## Results

| Model | R² | MAPE |
|---|---:|---:|
| XGBoost | 0.945 | 20.11% |
| FT-Transformer | 0.975 | 19.17% |

The FT-Transformer-style model achieved stronger predictive performance than the XGBoost baseline based on R² and MAPE.

## Tech Stack

- Python
- pandas
- NumPy
- PyTorch
- XGBoost
- Streamlit
- CSV/parquet processing

## Repository Structure

```text
FYP-FT-Transformer/
├── notebooks/
├── app/
├── results/
├── README.md
├── requirements.txt
└── .gitignore
