"""Central configuration. Change decisions here, not throughout the codebase."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_CSV = PROCESSED_DIR / "weather_daily.csv"
SQLITE_DB = PROCESSED_DIR / "weather.db"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# A heavy-rain day is a transparent proxy label, not a verified flood label.
HEAVY_RAIN_THRESHOLD_MM = 25.0

# Temporal split boundaries. Never shuffle time-series rows into train/test.
TRAIN_END_YEAR = 2022
VALIDATION_YEAR = 2023
# Everything after VALIDATION_YEAR is the held-out test period.


@dataclass(frozen=True)
class Location:
    name: str
    province: str
    latitude: float
    longitude: float


# Reference coordinates for city/district centres. These are not rain gauges.
LOCATIONS: tuple[Location, ...] = (
    Location("Karachi", "Sindh", 24.8608, 67.0011),
    Location("Hyderabad", "Sindh", 25.3960, 68.3578),
    Location("Sukkur", "Sindh", 27.7244, 68.8228),
    Location("Dadu", "Sindh", 26.7317, 67.7750),
    Location("Multan", "Punjab", 30.1575, 71.5249),
    Location("Lahore", "Punjab", 31.5497, 74.3436),
    Location("Islamabad", "Islamabad Capital Territory", 33.7294, 73.0931),
    Location("Peshawar", "Khyber Pakhtunkhwa", 34.0151, 71.5249),
    Location("Quetta", "Balochistan", 30.1798, 66.9750),
    Location("Rajanpur", "Punjab", 29.1044, 70.3264),
)

DAILY_VARIABLES: tuple[str, ...] = (
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "et0_fao_evapotranspiration",
    # Soil moisture is the v1.1 addition: saturated ground converts heavy
    # rain into runoff/flooding far more readily than dry ground.
    "soil_moisture_0_to_7cm_mean",
    "soil_moisture_7_to_28cm_mean",
)
