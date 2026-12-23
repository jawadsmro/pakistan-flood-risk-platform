"""FastAPI service for the trained heavy-rain probability model.

Run after training:
    uvicorn src.api:app --reload
Then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import math
from datetime import date

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import LOCATIONS, METRICS_PATH, MODEL_PATH
from src.alerts import alert_messages
from src.features import FEATURE_COLUMNS, risk_band
from src.forecast import predict_outlook

app = FastAPI(
    title="Pakistan Heavy-Rain Risk API",
    description=(
        "Estimates tomorrow's heavy-rain probability from recent weather. "
        "Research/portfolio prototype — not an official flood warning system."
    ),
    version="0.1.0",
)

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not trained yet. Run: python -m src.ingest && python -m src.train",
            )
        _model = joblib.load(MODEL_PATH)
    return _model


class PredictionRequest(BaseModel):
    location: str = Field(examples=["Karachi"])
    date: date
    precipitation_sum: float = Field(ge=0, description="Today's precipitation (mm)")
    rain_sum: float = Field(ge=0)
    precipitation_hours: float = Field(ge=0, le=24)
    temperature_2m_mean: float
    temperature_2m_max: float
    wind_speed_10m_max: float = Field(ge=0)
    precip_lag_1: float = Field(ge=0)
    precip_lag_2: float = Field(ge=0)
    precip_lag_3: float = Field(ge=0)
    precip_lag_7: float = Field(ge=0)
    precip_roll_3d: float = Field(ge=0)
    precip_roll_7d: float = Field(ge=0)
    precip_roll_14d: float = Field(ge=0)
    precip_roll_30d: float = Field(ge=0)
    rainy_days_7d: float = Field(ge=0, le=7)
    temp_roll_7d: float
    soil_moisture_0_to_7cm_mean: float = Field(ge=0, le=1)
    soil_moisture_7_to_28cm_mean: float = Field(ge=0, le=1)
    soil_moisture_roll_7d: float = Field(ge=0, le=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_trained": MODEL_PATH.exists()}


@app.get("/locations")
def locations() -> dict:
    return {
        "locations": [
            {
                "name": loc.name,
                "province": loc.province,
                "latitude": loc.latitude,
                "longitude": loc.longitude,
            }
            for loc in LOCATIONS
        ]
    }


@app.get("/model-info")
def model_info() -> dict:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="No metrics yet. Train first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    known = {loc.name for loc in LOCATIONS}
    if request.location not in known:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown location. Choose one of: {sorted(known)}",
        )

    row = request.model_dump()
    when = row.pop("date")
    row["month_sin"] = math.sin(2 * math.pi * when.month / 12)
    row["month_cos"] = math.cos(2 * math.pi * when.month / 12)
    dayofyear = when.timetuple().tm_yday
    row["saturation_index"] = (
        row["precip_roll_7d"] * row["soil_moisture_0_to_7cm_mean"]
    )
    row["dayofyear_sin"] = math.sin(2 * math.pi * dayofyear / 365.25)
    row["dayofyear_cos"] = math.cos(2 * math.pi * dayofyear / 365.25)

    frame = pd.DataFrame([row])[FEATURE_COLUMNS]
    probability = float(get_model().predict_proba(frame)[0, 1])
    return {
        "location": request.location,
        "date": str(when),
        "heavy_rain_tomorrow_probability": round(probability, 4),
        "risk_band": risk_band(probability),
        "alerts": alert_messages(
            request.location,
            probability,
            str(when.fromordinal(when.toordinal() + 1)),
        ),
        "warning": (
            "Prototype estimate of heavy rain only. "
            "Not an official flood forecast or emergency alert."
        ),
    }


@app.get("/forecast/{location_name}")
def live_forecast(location_name: str) -> dict:
    """Live 7-day heavy-rain outlook for one configured location."""
    matches = [loc for loc in LOCATIONS if loc.name == location_name]
    if not matches:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown location. Choose one of: {[loc.name for loc in LOCATIONS]}",
        )
    try:
        outlook = predict_outlook(matches[0], model=get_model())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"location": location_name, "outlook": outlook}
