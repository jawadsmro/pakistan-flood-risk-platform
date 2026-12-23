"""Leakage-safe feature engineering.

Every feature for a row uses that day and earlier only. The label looks one
day ahead: did tomorrow reach the heavy-rain threshold?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HEAVY_RAIN_THRESHOLD_MM

NUMERIC_FEATURES = [
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "temperature_2m_mean",
    "temperature_2m_max",
    "wind_speed_10m_max",
    "precip_lag_1",
    "precip_lag_2",
    "precip_lag_3",
    "precip_lag_7",
    "precip_roll_3d",
    "precip_roll_7d",
    "precip_roll_14d",
    "precip_roll_30d",
    "rainy_days_7d",
    "temp_roll_7d",
    "soil_moisture_0_to_7cm_mean",
    "soil_moisture_7_to_28cm_mean",
    "soil_moisture_roll_7d",
    "saturation_index",
    "month_sin",
    "month_cos",
    "dayofyear_sin",
    "dayofyear_cos",
]
CATEGORICAL_FEATURES = ["location"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "heavy_rain_tomorrow"


def build_features(
    frame: pd.DataFrame,
    threshold_mm: float = HEAVY_RAIN_THRESHOLD_MM,
    require_target: bool = True,
) -> pd.DataFrame:
    """Build features; with require_target=False keep rows whose tomorrow is
    still unknown (live forecasting), labelling them with NaN target."""
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["location", "date"]).reset_index(drop=True)

    grouped = df.groupby("location", group_keys=False)
    precip = grouped["precipitation_sum"]

    for lag in (1, 2, 3, 7):
        df[f"precip_lag_{lag}"] = precip.shift(lag)

    # Rolling windows end today (inclusive): known at prediction time tonight.
    for window in (3, 7, 14, 30):
        df[f"precip_roll_{window}d"] = precip.transform(
            lambda s, w=window: s.rolling(w, min_periods=w).sum()
        )
    df["rainy_days_7d"] = grouped["precipitation_sum"].transform(
        lambda s: (s >= 1.0).rolling(7, min_periods=7).sum()
    )
    df["temp_roll_7d"] = grouped["temperature_2m_mean"].transform(
        lambda s: s.rolling(7, min_periods=7).mean()
    )
    df["soil_moisture_roll_7d"] = grouped[
        "soil_moisture_0_to_7cm_mean"
    ].transform(lambda s: s.rolling(7, min_periods=7).mean())
    # Antecedent rain falling on already-saturated soil is the classic
    # flood-generating combination; make that interaction explicit so even
    # the linear model can use it.
    df["saturation_index"] = (
        df["precip_roll_7d"] * df["soil_moisture_0_to_7cm_mean"]
    )

    month = df["date"].dt.month
    dayofyear = df["date"].dt.day_of_year  # pandas >= 2.2 spelling
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["dayofyear_sin"] = np.sin(2 * np.pi * dayofyear / 365.25)
    df["dayofyear_cos"] = np.cos(2 * np.pi * dayofyear / 365.25)

    # Label: tomorrow's precipitation at the same location.
    df["precip_tomorrow"] = precip.shift(-1)
    df[TARGET] = (df["precip_tomorrow"] >= threshold_mm).astype(int)

    # Drop warm-up rows (incomplete rolling windows). In training mode also
    # drop the final day per location, whose tomorrow is unknown; in live
    # forecasting mode that row is exactly the one we need to score.
    required = FEATURE_COLUMNS + (["precip_tomorrow"] if require_target else [])
    df = df.dropna(subset=required)
    return df.reset_index(drop=True)


def risk_band(probability: float) -> str:
    """Human-readable band. Thresholds are illustrative, not official alerts."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    # Bands are relative to the ~1% base rate of heavy-rain days, so even a
    # 0.08 probability is roughly eight times the background rate.
    if probability < 0.02:
        return "low"
    if probability < 0.08:
        return "moderate"
    return "high"
