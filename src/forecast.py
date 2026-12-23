"""Live heavy-rain outlook from the Open-Meteo Forecast API.

The model was trained on historical daily weather. For a live outlook we
fetch the last 35 days plus the next 7 forecast days, build exactly the same
leakage-safe features, and score each day as "probability that the following
day reaches the heavy-rain threshold". Rows beyond today use forecast values
as feature inputs, so uncertainty compounds with lead time — the output says
so instead of pretending otherwise.

Usage:
    python -m src.ingest && python -m src.train   # once, to create the model
    python -m src.forecast --location Karachi
    python -m src.forecast --all
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import requests

from src.alerts import alert_messages
from src.config import DAILY_VARIABLES, LOCATIONS, MODEL_PATH, Location
from src.features import FEATURE_COLUMNS, build_features, risk_band

FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"
PAST_DAYS = 35
FORECAST_DAYS = 7


def fetch_forecast_frame(location: Location) -> pd.DataFrame:
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "Asia/Karachi",
        "past_days": PAST_DAYS,
        "forecast_days": FORECAST_DAYS,
    }
    response = requests.get(FORECAST_API_URL, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if "daily" not in payload or "time" not in payload["daily"]:
        raise ValueError(f"Unexpected forecast payload for {location.name}")
    frame = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
    frame.insert(0, "location", location.name)
    frame.insert(1, "province", location.province)
    frame.insert(2, "latitude", location.latitude)
    frame.insert(3, "longitude", location.longitude)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def outlook_rows(frame: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    """Feature rows whose *following* day is today or later.

    A row dated D predicts heavy rain on D+1, so the first useful row is
    yesterday's (predicting today) and the last is the final forecast day
    minus one.
    """
    today = today or pd.Timestamp.now(tz=ZoneInfo("Asia/Karachi")).date()
    features = build_features(frame, require_target=False)
    features["target_date"] = features["date"] + pd.offsets.Day(1)
    upcoming = features[features["target_date"].dt.date >= today]
    return upcoming.reset_index(drop=True)


def predict_outlook(location: Location, model=None) -> list[dict]:
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Model not trained yet. Run: python -m src.ingest && python -m src.train"
            )
        model = joblib.load(MODEL_PATH)

    rows = outlook_rows(fetch_forecast_frame(location))
    probabilities = model.predict_proba(rows[FEATURE_COLUMNS])[:, 1]

    outlook = []
    for (_, row), probability in zip(rows.iterrows(), probabilities):
        target = row["target_date"].date().isoformat()
        probability = float(probability)
        outlook.append(
            {
                "location": location.name,
                "target_date": target,
                "heavy_rain_probability": round(probability, 4),
                "risk_band": risk_band(probability),
                "alerts": alert_messages(location.name, probability, target),
                "note": (
                    "Prototype heavy-rain estimate, not an official flood "
                    "warning. Lead times beyond tomorrow use forecast "
                    "weather as model input, so uncertainty is higher."
                ),
            }
        )
    return outlook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--location", choices=[loc.name for loc in LOCATIONS])
    group.add_argument("--all", action="store_true", help="All locations")
    args = parser.parse_args()

    locations = LOCATIONS if args.all else [
        loc for loc in LOCATIONS if loc.name == args.location
    ]
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    if model is None:
        raise SystemExit(
            "Model not trained yet. Run: python -m src.ingest && python -m src.train"
        )
    for location in locations:
        print(json.dumps(predict_outlook(location, model), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
