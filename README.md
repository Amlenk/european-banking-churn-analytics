# Customer Segmentation & Churn Pattern Analytics — European Banking

```
data/European_Bank.csv        input (10,000 customers)
src/data_prep.py              ingestion, schema validation, drops, segmentation, features
src/analytics.py              KPIs + stats tests -> outputs/metrics_summary.json
src/modeling.py               LightGBM + isotonic (5-fold OOF), SHAP, ROI thresholding -> artifacts/
run_pipeline.py               end-to-end runner
app.py                        Streamlit dashboard (5 tabs)
tests/test_pipeline.py        pytest: schema, leakage, KPI math
```

## Run
```bash
pip install -r requirements.txt
python run_pipeline.py        # writes outputs/ and artifacts/
pytest -q
streamlit run app.py
```

## Key design decisions
- **Dropped columns:** `Year` (constant 2025), `CustomerId`, `Surname` (identifiers) — logged at run time.
- **AgeGroup** `60+` means age >= 61 (60 sits in `46-60`). **ProductsPerTenure** = NumOfProducts / (Tenure + 1) since tenure can be 0.
- **Leakage controls:** model sees only raw + row-wise features. `HighValueFlag` and `BalanceSegment` (built from dataset quantiles)
  are analytics-only. Calibration is fit inside each outer training fold; all reported model metrics and ROI back-tests use
  out-of-fold probabilities.
- **ROI economics:** net = (save_rate x balance of true churners targeted x deposit revenue rate) - offer_cost x customers targeted.
  Defaults: €50 offer, 30% save rate, 2% annual deposit margin — assumptions, adjustable in the dashboard.
- The country choropleth loads Plotly's map geometry from its CDN, so it needs internet access in the browser.
