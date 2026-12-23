# Pakistan Heavy-Rain & Flood-Risk Data Platform

A data-engineering and machine-learning portfolio project that ingests historical
daily weather for selected Pakistani cities/districts, validates and stores it in
a relational database, engineers leakage-safe time-series features, and compares
models that estimate the probability of a **heavy-rain day tomorrow**
(precipitation ≥ 25 mm by default).

> **Scope and honesty note:** Heavy rain is a *proxy* for one flood driver. This
> is not an official flood forecast and must not be used for emergency decisions.
> Real flood risk also depends on river discharge, soil moisture, elevation,
> drainage, land use, and exposed population. Those are documented roadmap items,
> not claimed features.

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

1. Add river-discharge / gauge data and soil-moisture features.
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
