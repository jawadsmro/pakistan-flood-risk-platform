"""Ingest historical daily weather, validate it, and load SQLite.

Usage:
    python -m src.ingest --start 2015-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src.config import (
    DAILY_VARIABLES,
    LOCATIONS,
    PROCESSED_CSV,
    PROCESSED_DIR,
    RAW_DIR,
    SQLITE_DB,
    Location,
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_location(location: Location, start: str, end: str) -> dict:
    """Fetch one location's daily series from Open-Meteo."""
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "Asia/Karachi",
    }
    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if "daily" not in payload or "time" not in payload["daily"]:
        raise ValueError(f"Unexpected API payload for {location.name}: {payload!r:.300}")
    return payload


def payload_to_frame(location: Location, payload: dict) -> pd.DataFrame:
    daily = payload["daily"]
    frame = pd.DataFrame(daily)
    frame = frame.rename(columns={"time": "date"})
    frame.insert(0, "location", location.name)
    frame.insert(1, "province", location.province)
    frame.insert(2, "latitude", location.latitude)
    frame.insert(3, "longitude", location.longitude)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def validate(frame: pd.DataFrame) -> dict:
    """Return a data-quality report; raise on structural problems."""
    required = {"location", "date", "precipitation_sum"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    duplicates = int(frame.duplicated(subset=["location", "date"]).sum())
    negative_precip = int((frame["precipitation_sum"] < 0).sum())

    report = {
        "rows": int(len(frame)),
        "locations": sorted(frame["location"].unique().tolist()),
        "date_min": str(frame["date"].min().date()),
        "date_max": str(frame["date"].max().date()),
        "duplicate_location_dates": duplicates,
        "negative_precipitation_rows": negative_precip,
        "missing_values_by_column": {
            col: int(frame[col].isna().sum()) for col in frame.columns
        },
        "heavy_rain_days_ge_25mm": int((frame["precipitation_sum"] >= 25).sum()),
    }
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate (location, date) rows")
    if negative_precip:
        raise ValueError(f"Found {negative_precip} rows with negative precipitation")
    return report


def load_sqlite(frame: pd.DataFrame, db_path: Path = SQLITE_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    to_store = frame.copy()
    to_store["date"] = to_store["date"].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS weather_daily")
        to_store.to_sql("weather_daily", conn, index=False)
        conn.execute(
            "CREATE UNIQUE INDEX idx_weather_location_date "
            "ON weather_daily(location, date)"
        )
        conn.execute(
            "CREATE INDEX idx_weather_date ON weather_daily(date)"
        )


def run(start: str, end: str) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for location in LOCATIONS:
        print(f"Fetching {location.name} ({start} to {end}) ...")
        payload = fetch_location(location, start, end)
        raw_path = RAW_DIR / f"{location.name.lower()}_{start}_{end}.json"
        raw_path.write_text(json.dumps(payload), encoding="utf-8")
        frames.append(payload_to_frame(location, payload))

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["location", "date"])
        .reset_index(drop=True)
    )
    report = validate(combined)
    combined.to_csv(PROCESSED_CSV, index=False)
    (PROCESSED_DIR / "data_quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    load_sqlite(combined)
    print(json.dumps(report, indent=2))
    print(f"Wrote {PROCESSED_CSV}")
    print(f"Loaded SQLite database at {SQLITE_DB}")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument(
        "--end",
        default="2024-12-31",
        help="Archive data lags real time; a completed year is safest.",
    )
    args = parser.parse_args()
    # Validate date format early with a clear error.
    date.fromisoformat(args.start)
    date.fromisoformat(args.end)
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    run(args.start, args.end)


if __name__ == "__main__":
    main()
