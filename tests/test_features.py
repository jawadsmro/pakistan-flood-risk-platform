import pandas as pd
import pytest

from src.features import TARGET, build_features, risk_band
from src.ingest import validate


def sample_frame(days: int = 60) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    precip = [0.0] * days
    if days > 40:
        precip[40] = 30.0  # one heavy-rain day
    return pd.DataFrame(
        {
            "location": "Karachi",
            "province": "Sindh",
            "latitude": 24.8608,
            "longitude": 67.0011,
            "date": dates,
            "temperature_2m_max": 32.0,
            "temperature_2m_min": 24.0,
            "temperature_2m_mean": 28.0,
            "precipitation_sum": precip,
            "rain_sum": precip,
            "precipitation_hours": 0.0,
            "wind_speed_10m_max": 15.0,
            "et0_fao_evapotranspiration": 4.0,
            "soil_moisture_0_to_7cm_mean": 0.25,
            "soil_moisture_7_to_28cm_mean": 0.30,
        }
    )


def test_label_looks_one_day_ahead_without_leaking_features():
    features = build_features(sample_frame())
    # Heavy rain falls on day index 40, so the positive label belongs to
    # day 39's row, whose own precipitation feature is still 0.
    positive = features[features[TARGET] == 1]
    assert len(positive) == 1
    row = positive.iloc[0]
    assert row["date"] == pd.Timestamp("2024-02-09")  # day 39
    assert row["precipitation_sum"] == 0.0
    assert row["precip_tomorrow"] == 30.0


def test_rolling_window_ends_today():
    features = build_features(sample_frame())
    heavy_day = features[features["date"] == pd.Timestamp("2024-02-10")]
    assert heavy_day.iloc[0]["precip_roll_7d"] == 30.0
    assert heavy_day.iloc[0]["precip_lag_1"] == 0.0


def test_validate_rejects_duplicates_and_negative_rain():
    frame = sample_frame(5)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate(duplicated)

    negative = frame.copy()
    negative.loc[0, "precipitation_sum"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        validate(negative)


def test_risk_band_thresholds():
    assert risk_band(0.0) == "low"
    assert risk_band(0.019) == "low"
    assert risk_band(0.02) == "moderate"
    assert risk_band(0.079) == "moderate"
    assert risk_band(0.08) == "high"
    with pytest.raises(ValueError):
        risk_band(1.5)
