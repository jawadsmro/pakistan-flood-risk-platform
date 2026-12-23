# Pakistan Heavy-Rain & Flood-Risk Data Platform

A data-engineering and machine-learning portfolio project that ingests historical
daily weather and soil moisture for selected Pakistani cities/districts, validates and stores it in
a relational database, engineers leakage-safe time-series features, and compares
models that estimate the probability of a **heavy-rain day tomorrow**
(precipitation ≥ 25 mm by default).

> **Scope and honesty note:** Heavy rain is a *proxy* for one flood driver. This
> is not an official flood forecast and must not be used for emergency decisions.
> Real flood risk also depends on river discharge, soil moisture, elevation,
> drainage, land use, and exposed population. Those are documented roadmap items,
> not claimed features.

## Results (v1.1, verified run)

- **36,530** daily records, 10 locations, 2015–2024, zero missing values
  after validation; 312 heavy-rain days (≥25 mm).
- Selected model: **logistic regression** — it beat gradient boosting on
  validation PR-AUC (0.0751 vs 0.0741), so the simpler model shipped.
- Held-out test year (2024): **PR-AUC 0.1941** vs a 0.0151 base rate
  (~12.9× no-skill), ROC-AUC 0.9101, precision 0.238, recall 0.273 at a
  threshold tuned on validation only.
- Ablation: adding soil-moisture and saturation features improved test
  PR-AUC from **0.1365 (v1) to 0.1941 (v1.1)** on the identical temporal
  split — antecedent soil saturation carries real signal.
- Full generated report with seasonality, precision–recall and calibration
  charts, per-location performance, and the largest missed events:
  [docs/results.md](docs/results.md).

![Heavy-rain seasonality](docs/assets/seasonality.png)

## Why this project?

Flood-relevant information in Pakistan is scattered across weather, river,
administrative, and exposure datasets. This project builds the first reproducible
layer of such a system: reliable ingestion, data-quality checks, SQL storage,
time-aware modelling, an API, and a dashboard — with limitations stated plainly.

## Architecture

```mermaid
flowchart LR
    A[Open-Meteo Historical Weather API] --> B[Python ingestion + validation]
    B --> C[(SQLite / PostgreSQL schema)]
    B --> D[Processed CSV]
    D --> E[Leakage-safe feature engineering]
    E --> F[Temporal split: train / validation / test]
    F --> G[Baseline vs Logistic Regression vs HistGradientBoosting]
    G --> H[Model artifact + metrics.json]
    H --> I[FastAPI prediction service]
    D --> J[Streamlit dashboard]
    C --> K[SQL analysis queries]
```

## Locations in v1

Karachi, Hyderabad, Sukkur, Dadu, Multan, Lahore, Islamabad, Peshawar, Quetta,
and Rajanpur. Coordinates are city/district reference points, not flood gauges.
Personalise this list before presenting the project: explain why *your* chosen
locations matter.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Download + validate + load SQLite
python -m src.ingest --start 2015-01-01 --end 2024-12-31

# 2) Train and evaluate with a temporal split
python -m src.train

# 2b) Generate the results report and charts (docs/results.md)
python -m src.report

# 2c) Live 7-day heavy-rain outlook with English/Urdu alert messages
python -m src.forecast --location Karachi
python -m src.forecast --all

# 3) Run tests
pytest -q

# 4) Optional API
uvicorn src.api:app --reload

# 5) Optional dashboard
streamlit run app.py
```

Outputs:

- `data/raw/*.json` — untouched API responses (git-ignored)
- `data/processed/weather_daily.csv` — tidy combined dataset (git-ignored)
- `data/processed/data_quality_report.json`
- `artifacts/model.joblib`
- `artifacts/metrics.json`

## Modelling choices worth defending in an interview

- **Target:** next-day precipitation ≥ 25 mm. The threshold is configurable in
  `src/config.py`; justify any change with local rainfall distribution.
- **No leakage:** rolling features use today and earlier only; the label is
  tomorrow. Train/validation/test are split by time, never shuffled.
- **Baselines first:** a prior-probability dummy and logistic regression are
  compared with HistGradientBoosting. A complex model must earn its place.
- **Imbalanced-event metrics:** PR-AUC, precision, recall, F1, and Brier score
  are reported — not accuracy alone, which is misleading for rare heavy rain.
- **Selection:** model choice uses validation PR-AUC; the test year is touched
  once for final reporting.
- **Alert threshold:** tuned for F1 on the validation year only, then frozen
  for test. A default 0.5 threshold is meaningless when heavy rain occurs on
  roughly 1% of days.
- **Soil saturation (v1.1):** daily soil moisture (0–7 cm and 7–28 cm), its
  7-day mean, and an explicit `saturation_index`
  (7-day antecedent rain × surface soil moisture) capture the classic
  flood-generating combination of rain falling on already-wet ground.
- **Live outlook:** `src/forecast.py` fetches past + forecast weather from
  Open-Meteo, rebuilds the identical features, and scores the next 7 days.
  Beyond tomorrow, forecast values become model inputs, so uncertainty
  compounds — the output states this rather than hiding it.
- **Bilingual risk communication:** every prediction carries English and
  Urdu plain-language messages (`src/alerts.py`), worded as heavy-rain
  guidance with an explicit "not an official flood warning" disclaimer.

## SQL

- `sql/schema_postgres.sql` — PostgreSQL version of the storage schema with
  constraints and indexes.
- `sql/analysis_queries.sql` — monthly totals, wettest days, 7-day rolling
  precipitation with window functions, and heavy-rain frequency by month.

SQLite is used for the zero-setup local run; the schema mirrors the PostgreSQL
design so the storage layer can be swapped without changing the pipeline logic.

## Data source

Historical daily weather from the Open-Meteo Historical Weather API
(ERA5-based reanalysis). Reanalysis is modelled gridded data, not a rain gauge
at the exact coordinate — another limitation to state rather than hide.
API documentation: https://open-meteo.com/en/docs/historical-weather-api

## Roadmap (not yet built)

1. Add river-discharge / gauge data (soil-moisture features shipped in v1.1).
2. Add elevation, distance-to-river, and population-exposure layers (PostGIS).
3. Replace the heavy-rain proxy with verified flood-event labels.
4. Scheduled ingestion (Airflow/Dagster) with data-quality alerts.
5. Probability calibration and cost-sensitive alert thresholds.
6. Urdu/English risk communication tested with local users.

## Development transparency

The initial scaffold was developed with AI coding assistance. Before using this
project in any application, the owner should run it end-to-end, change design
decisions deliberately, add at least one original data source or analysis, and be
able to explain every modelling choice without notes. See
`docs/personalisation_checklist.md`.

## Licence

MIT — see `LICENSE`. Weather data remains subject to the provider's terms.
