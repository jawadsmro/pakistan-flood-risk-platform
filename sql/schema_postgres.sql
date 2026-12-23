-- PostgreSQL storage design. The zero-setup local pipeline loads the same
-- shape into SQLite; this schema is the production-style version.

CREATE TABLE IF NOT EXISTS locations (
    location_id   SERIAL PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE,
    province      TEXT NOT NULL,
    latitude      DOUBLE PRECISION NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude     DOUBLE PRECISION NOT NULL CHECK (longitude BETWEEN -180 AND 180)
);

CREATE TABLE IF NOT EXISTS weather_daily (
    location                  TEXT NOT NULL REFERENCES locations(name),
    province                  TEXT NOT NULL,
    latitude                  DOUBLE PRECISION NOT NULL,
    longitude                 DOUBLE PRECISION NOT NULL,
    date                      DATE NOT NULL,
    temperature_2m_max        DOUBLE PRECISION,
    temperature_2m_min        DOUBLE PRECISION,
    temperature_2m_mean       DOUBLE PRECISION,
    precipitation_sum         DOUBLE PRECISION CHECK (precipitation_sum >= 0),
    rain_sum                  DOUBLE PRECISION CHECK (rain_sum >= 0),
    precipitation_hours       DOUBLE PRECISION CHECK (precipitation_hours BETWEEN 0 AND 24),
    wind_speed_10m_max        DOUBLE PRECISION CHECK (wind_speed_10m_max >= 0),
    et0_fao_evapotranspiration DOUBLE PRECISION,
    soil_moisture_0_to_7cm_mean  DOUBLE PRECISION
        CHECK (soil_moisture_0_to_7cm_mean BETWEEN 0 AND 1),
    soil_moisture_7_to_28cm_mean DOUBLE PRECISION
        CHECK (soil_moisture_7_to_28cm_mean BETWEEN 0 AND 1),
    ingested_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (location, date)
);

CREATE INDEX IF NOT EXISTS idx_weather_daily_date
    ON weather_daily (date);

CREATE INDEX IF NOT EXISTS idx_weather_daily_heavy_rain
    ON weather_daily (location, date)
    WHERE precipitation_sum >= 25;
