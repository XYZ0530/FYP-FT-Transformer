# Sample Data

The full project dataset is not included in this repository.

The original pipeline used Sharadar SF1 quarterly fundamentals and Cboe VIX data. Raw and model-ready data files should be kept outside Git or placed locally under `data/private/`, which is ignored by `.gitignore`.

Expected private runtime files for the Streamlit prototype:

- `data/private/sf1_326_quarterly_eng_hybrid_demo_CUT_WITH_VIX_LAG_2024_TRAIN.csv`
- `data/private/sf1_326_quarterly_eng_hybrid_demo_CUT_WITH_VIX_LAG_2024_SERVE.csv`
- `data/private/ticker_info_us_enriched.csv`

Do not commit licensed data, API keys, or generated prediction exports.
