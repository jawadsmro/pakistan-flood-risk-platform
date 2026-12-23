from datetime import date

import pandas as pd

from src.alerts import alert_messages
from src.features import FEATURE_COLUMNS
from src.forecast import outlook_rows
from tests.test_features import sample_frame


def test_alert_messages_are_bilingual_and_carry_disclaimer():
    messages = alert_messages("Karachi", 0.42, "2026-12-25")
    assert messages["risk_band"] == "high"
    assert "42.0%" in messages["en"]
    assert "not an official flood warning" in messages["en"]
    assert "Karachi" in messages["ur"]
    assert "سرکاری" in messages["ur"]  # "official" — disclaimer present


def test_low_probability_alert():
    messages = alert_messages("Quetta", 0.01, "2026-12-25")
    assert messages["risk_band"] == "low"
    assert "Low chance" in messages["en"]


def test_outlook_rows_predict_following_day():
    frame = sample_frame(60)  # 2024-01-01 .. 2024-02-29
    rows = outlook_rows(frame, today=date(2024, 2, 25))
    # First row predicts 2024-02-25, so its feature date is 2024-02-24.
    assert rows.iloc[0]["date"] == pd.Timestamp("2024-02-24")
    assert rows.iloc[0]["target_date"] == pd.Timestamp("2024-02-25")
    # Every model feature is present and complete.
    assert rows[FEATURE_COLUMNS].notna().all().all()
    # Soil-moisture features are part of the v1.1 feature set.
    assert "soil_moisture_0_to_7cm_mean" in FEATURE_COLUMNS
    assert "saturation_index" in FEATURE_COLUMNS
