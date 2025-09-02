# FYP Progress Notes – FT-Transformer for Market Cap Forecasting

This repository documents my journey on my final year project (FYP), where I aim to **forecast next-quarter market capitalization of S&P 500 tech companies** using **FT-Transformer** with an emphasis on **data preprocessing and feature engineering**.

Rather than just a model showcase, this project is also about reflecting on the process of building a realistic end-to-end pipeline for financial machine learning.

---

## 📝 Project Motivation
- Traditional time series models struggle with **tabular financial data** that mixes fundamentals, market features, and lagged metrics.  
- The **FT-Transformer** is a recent architecture designed for tabular data, and I want to test its ability to capture cross-ticker patterns.  
- My personal focus is on **how preprocessing and feature design impact downstream model performance**, not just chasing the “fancy model.”

---

## ✅ What I’ve Done So Far
- **Dataset Building**
  - Pulled **Sharadar SF1 dataset** (2010–2024) — ARQ + ALL dimensions.  
  - Unified fiscal calendars → converted to `YYYY-Qn` format.  
  - Deduplicated rows using `lastupdated` to ensure consistency.  

- **Feature Engineering**
  - Created **multi-quarter lag features** (K=3) for fundamentals and ratios.  
  - Calculated **YoY growth** for revenue, net income, FCF, etc.  
  - Designed **delta log market cap** as target variable.  

- **Outlier Handling**
  - Grouped firms into market-cap buckets (Small/Mid/Large).  
  - Applied **winsorization** per bucket to cap extreme values.  
  - Reflected on why: better to normalize across peer groups than within single firms.  

- **NaN Policy**
  - Enforced strict missing value rules.  
  - Dropped structurally undefined growth features in first four quarters.  
  - Carefully separated train/test NaN handling to avoid leakage.  

- **Exported Engineered Dataset**
  - Produced clean dataset: `sf1_ALL_84_quarterly_eng_clean.csv`.  
  - Shape: 65 firms × ~84 quarters × ~80 engineered features.  
  - Ready for modeling stage.  

---

## 🟡 Current Focus
- Preparing **FT-Transformer training pipeline**:
  - Adding **ticker embeddings**.  
  - Integrating **VIX index** as external macro feature.  
  - Setting up baseline configs (hidden_dim, n_heads, dropout).  
- Still exploring best way to track experiments (maybe simple CSV logs first, then MLflow).  

---

## 🔜 Next Steps
- Train and compare baselines:
  - XGBoost / LightGBM  
  - Simple LSTM  
- Run FT-Transformer with engineered features.  
- Evaluate with **R², MAE, RMSE**.  
- Ablation study:
  - How much performance comes from lag features?  
  - What’s the effect of winsorization?  
  - Does VIX improve forecasting?  

---

## 🌱 Reflection
So far, the biggest lesson is that **preprocessing is 70% of the work**.  
- Building a dataset that is consistent, leak-free, and realistic took much longer than expected — but it made me appreciate how much “data quality” matters compared to “model fancy-ness.”  
- I feel this foundation will make my experiments more trustworthy and closer to industry practice.  

---

## 📌 Notes
This repo currently focuses on documenting my progress and thought process. Code and results will be uploaded gradually as the project develops.
