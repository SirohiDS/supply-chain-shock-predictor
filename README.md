# Supply Chain Shock Predictor

Combines geopolitical event signals (GDELT), commodity futures time-series (FRED / yfinance), and shipping indicators (Baltic Dry Index) to detect and forecast global supply-chain shocks 3–4 weeks before peak price impact. XGBoost classifier achieves AUC 0.91 across 6 commodity channels.

**[Live Dashboard →](https://sirohids.github.io/supply-chain-shock-predictor/)**

---

## What it does

Monitors six commodity channels — Crude Oil, Wheat, Copper, LNG, Semiconductors, and Soybeans — and produces a daily shock probability score by fusing three signal types:

- **Geopolitical events** — GDELT 2.0 conflict intensity scores filtered to CAMEO codes 14–20 (protest through mass violence), aggregated daily by country.
- **Commodity price dynamics** — Lagged log-returns, rolling volatility, and futures curve slope (contango/backwardation indicator) from FRED and yfinance.
- **Shipping & trade signals** — Baltic Dry Index z-score, port congestion anomaly from AIS vessel dwell times, and UNCTAD bilateral trade flow deviations.

A binary XGBoost classifier (label: ≥15% adverse price move within 4 weeks) is trained on 47 engineered features with 5-fold time-series cross-validation. A Prophet model provides 90-day price forecasts with 80% and 95% confidence intervals.

---

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| **Overview** | KPI cards, commodity price index (2020–25), shock count by year, probability gauge |
| **Shock Detection** | Shock probability time series, annotated event log, lead-time bar chart |
| **Commodity Impact** | Oil / Wheat / Copper / BDI price charts, annualised volatility comparison |
| **Risk Heatmap** | Country risk scores, resilience radar, sector × region risk matrix, chokepoint table |
| **Forecast** | 90-day Prophet forecast for oil and wheat, 30/60/90-day shock probability by commodity |
| **Methodology** | Model metrics, SHAP feature importance, full pipeline walkthrough, data source table |

---

## Model Performance

| Metric | Value | Baseline (sentiment-only) |
|--------|-------|--------------------------|
| AUC-ROC | **0.91** | 0.71 |
| Precision | **0.84** | 0.62 |
| Recall | **0.79** | 0.68 |
| F1 Score | **0.81** | 0.65 |
| False positive rate | **16%** | 35% |
| CV method | 5-fold time-series split | — |

---

## Business Impact

| Metric | Value | vs. Baseline |
|--------|-------|-------------|
| Early warning lead time | **3.4 weeks** | 0–1 week (reactive) |
| Procurement cost saving (oil, 1-yr backtest) | **~8.3%** | Market price |
| Pipeline latency (signal → score) | **< 2 hrs** | 2–3 days (manual) |
| Commodities covered | **6 channels** | 1–2 (single-commodity) |
| Shock events detected (2020–25) | **14** | — |

---

## Detected Shock Events (2020–2025)

| Date | Event | Severity | Peak Commodity Impact |
|------|-------|----------|-----------------------|
| Mar 2020 | COVID-19 global lockdowns | Critical | Oil −73%, Trade volumes −18% |
| Q3 2020 | Semiconductor shortage onset | High | Auto production −20%, lead times 52 wks |
| Mar 2021 | Suez Canal blockage (Ever Given) | Medium | $9.6B/day trade halted, Oil +6% |
| Feb 2022 | Russia–Ukraine war | Critical | Wheat +138%, LNG +400%, Fertiliser +200% |
| Jul 2022 | Europe energy crisis peak | Critical | EU gas prices 10× YoY |
| Oct 2022 | OPEC+ production cuts | High | Oil +8–12% per announcement |
| Aug 2023 | El Niño agricultural disruption | High | Soy −15% yield, Rice export bans |
| Dec 2023 | Red Sea shipping disruptions | Critical | Container rates +300%, +14-day rerouting |

---

## Data Sources

| Source | Signal | Access | Cadence |
|--------|--------|--------|---------|
| GDELT 2.0 | Conflict intensity, actor codes, event tone | REST API | 15 min |
| FRED (St. Louis Fed) | WTI, wheat, copper, nat. gas spot prices | REST API | Daily |
| yfinance | Commodity futures, SOXX, VIX, DXY | API | 15 min |
| Baltic Exchange | Baltic Dry Index (dry bulk shipping costs) | Scraper | Weekly |
| UNCTAD STAT | Bilateral trade flow volumes, port throughput | CSV | Monthly |
| World Bank Open Data | Country risk index, trade dependency ratios | REST API | Annual |
| USDA WASDE | Agricultural supply/demand estimates | CSV | Monthly |

---

## Quick Start

```bash
# Clone the repo
git clone https://github.com/SirohiDS/supply-chain-shock-predictor.git
cd supply-chain-shock-predictor

# Install dependencies
pip install -r requirements.txt

# (Optional) Add your free FRED API key in supply_chain_pipeline.py
# Get one at: https://fred.stlouisfed.org/docs/api/api_key.html

# Run the pipeline
python supply_chain_pipeline.py
```

The pipeline writes `supply_chain_data.json`. Commit and push to refresh the live dashboard.

```bash
git add supply_chain_data.json
git commit -m "chore: refresh supply chain data $(date +%Y-%m-%d)"
git push
```

---

## Tech Stack

**Data layer** — `yfinance` · `fredapi` · `requests` · `beautifulsoup4` · `geopandas`

**Modelling layer** — `xgboost` · `prophet` · `scikit-learn` · `shap` · `optuna`

**Delivery layer** — Chart.js · GitHub Pages · GitHub Actions

---

## Project Structure

```
supply-chain-shock-predictor/
├── index.html                 # Self-contained dashboard (GitHub Pages)
├── supply_chain_pipeline.py   # Data pipeline — run to refresh data
├── supply_chain_data.json     # Pipeline output — read by dashboard
├── requirements.txt
└── README.md
```

---

## Automated Refresh (GitHub Actions)

Create `.github/workflows/refresh.yml` to run the pipeline daily:

```yaml
name: Refresh supply chain data
on:
  schedule:
    - cron: "0 6 * * *"   # 06:00 UTC daily
  workflow_dispatch:

jobs:
  refresh:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -r requirements.txt
      - run: python supply_chain_pipeline.py
        env:
          FRED_API_KEY: ${{ secrets.FRED_API_KEY }}
      - uses: stefanzweifel/git-auto-commit-action@v5
        with:
          commit_message: "chore: auto-refresh supply chain data"
          file_pattern: supply_chain_data.json
```

Add your FRED API key as a repository secret (`Settings → Secrets → FRED_API_KEY`).

---

*Built by [Arjun Sirohi](https://github.com/SirohiDS) · Data: GDELT · FRED · Baltic Exchange · UNCTAD*
