# FYP Progress Notes – FT-Transformer for Market Cap Forecasting

I chose this project as my Final Year Project (FYP) because I have always been interested in the **intersection of artificial intelligence and business decision-making**. I wanted to go beyond building models for the sake of accuracy, and instead create something that could, at least to some extent, be **useful for investors, analysts, or managers**. Market capitalization forecasting is a natural fit: it is an economically meaningful target, tied directly to how firms are valued, and it influences real-world decisions such as index rebalancing, investment allocation, and corporate planning. My aim is not only to explore the **technical side of FT-Transformer and data preprocessing**, but also to demonstrate how such work can be translated into a **practical application** that supports decision-making in business and finance.  

This repository is a progress log of my final year project (FYP), where I aim to **forecast next-quarter market capitalization of S&P 500 technology firms** using the **Feature-Tokenizer Transformer (FT-Transformer)**.  
Rather than just showing final results, I am documenting my **journey, reflections, and evolving thoughts** as the project unfolds.

---

## 📝 Motivation
Market capitalization is more than just a stock price multiplied by shares outstanding – it is a dynamic measure of how much value investors assign to a firm. Forward-looking estimates of market cap matter for passive index rebalancing, active fund allocation, mergers and acquisitions, and even executive compensation.  

Forecasting one quarter ahead is challenging because:
- Financial statements arrive only **four times per year**, yielding relatively short sequences.
- Data are **heterogeneous**: ratios, raw values, growth rates, and market-risk indicators all live on different scales.
- Tech firms are **diverse**: trillion-dollar mega-caps and small semiconductor firms behave differently.

Traditional regressions or even tree ensembles struggle to address all these issues at once. Transformers, and specifically the **FT-Transformer**, offer a compelling alternative because they tokenize each feature, embed them, and learn cross-feature and cross-ticker interactions through attention.

---

## ✅ What I’ve Done So Far
- **Data Collection & Cleaning**
  - Pulled quarterly financials from the Sharadar SF1 dataset (2010–2024, ARQ + ALL).
  - Standardized fiscal periods into `YYYY-Qn` format.
  - Deduplicated rows by `lastupdated`.

- **Feature Engineering**
  - Created **lag features (K=3)** for key ratios and metrics.
  - Calculated **year-over-year (YoY) growth rates**.
  - Defined **delta log market cap** as the forecasting target.

- **Outlier Handling**
  - Grouped companies into Small/Mid/Large market-cap buckets.
  - Applied **winsorization per bucket** to handle extreme values realistically.

- **Missing Values**
  - Applied strict NaN rules.
  - Dropped structurally undefined growth features in early quarters.
  - Avoided leakage by separating train/test NaN handling.

- **Dataset Export**
  - Produced `sf1_ALL_84_quarterly_eng_clean.csv`.
  - Shape: 65 firms × ~84 quarters × ~80 engineered features.

---

## 🟡 Current Focus
- Building the **FT-Transformer training pipeline**:
  - Add **ticker embeddings** to capture firm identities.
  - Integrate **VIX index** to represent market risk and sentiment.
  - Set up baseline training parameters (hidden_dim, n_heads, dropout).
- Considering experiment tracking (simple CSV logs at first; MLflow later if needed).
- Writing documentation of the preprocessing pipeline so it is reproducible.

---

## 🔜 Next Steps
- Train and benchmark against **XGBoost** and a simple **LSTM**.
- Run FT-Transformer with engineered features.
- Evaluate models with R², RMSE, MAE (both overall and per-firm).
- Conduct ablation studies:
  - How much do lag features matter?
  - Does winsorization improve stability?
  - How much does the VIX feature contribute?

---

## 💡 Reflections on FT-Transformer
One of the reasons I chose FT-Transformer is that it sits in between two worlds:
- **Finance reality:** data are tabular, quarterly, and relatively sparse.
- **Deep learning capability:** attention mechanisms can learn complex interactions without manual feature engineering.  

From reading Gorishniy et al. (2021) and later work, I believe FT-Transformer’s strength lies in **flexibly weighting which features matter for which firms at which quarters**. That matches perfectly with my dataset, where large caps and smaller firms have different dynamics.  

I also expect that FT-Transformer may not always “crush” XGBoost on pure accuracy, but it offers more **scalable representation learning**: once embeddings are learned, the model could generalize better as I add more firms or features.

---

## 🖥️ Planned Application
This project will not stop at model training.  
The final stage is to package the FT-Transformer into a **lightweight application** that shows how such a forecasting tool might be used in practice.

Planned features:
- **Input**: user uploads new quarterly financials (CSV format).  
- **Processing**: apply preprocessing pipeline (lags, growth, winsorization).  
- **Model**: run FT-Transformer to generate next-quarter market-cap estimate.  
- **Output**: show prediction + confidence interval, with visualization of recent history.  
- **Interface**: likely a Streamlit or Flask app to make it accessible without coding.  

This step excites me the most, because it connects the research with **real-world usability** — turning abstract models into tools that decision-makers could interact with.

---

## 🌱 Personal Reflection
- Preprocessing has been the biggest surprise — **70% of the effort** goes here, but it also feels like the most valuable contribution. A good model cannot fix bad data.  
- I now see FT-Transformer less as a “black box” and more as a **way to balance structure and flexibility** in tabular forecasting.  
- Building an application will challenge me to think about **deployment and user experience**, not just accuracy.  

---

## 📌 Notes
- This repo currently focuses on progress notes and reflections.  
- Code, experiments, and application files will be uploaded as they mature.  
