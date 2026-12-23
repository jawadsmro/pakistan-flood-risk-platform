-- Analysis queries. Written for PostgreSQL; the first three also run in SQLite
-- with minor date-function changes.

-- 1) Monthly rainfall totals by location
SELECT
    location,
    DATE_TRUNC('month', date) AS month,
    ROUND(SUM(precipitation_sum)::numeric, 1) AS total_precip_mm,
    COUNT(*) FILTER (WHERE precipitation_sum >= 25) AS heavy_rain_days
FROM weather_daily
GROUP BY location, DATE_TRUNC('month', date)
ORDER BY location, month;

-- 2) Ten wettest days overall
SELECT location, date, precipitation_sum, rain_sum, precipitation_hours
FROM weather_daily
ORDER BY precipitation_sum DESC
LIMIT 10;

-- 3) Rolling 7-day and 30-day precipitation (window functions).
--    Antecedent rainfall matters: saturated ground floods more easily.
SELECT
    location,
    date,
    precipitation_sum,
    SUM(precipitation_sum) OVER w7  AS precip_7d_mm,
    SUM(precipitation_sum) OVER w30 AS precip_30d_mm
FROM weather_daily
WINDOW
    w7  AS (PARTITION BY location ORDER BY date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW),
    w30 AS (PARTITION BY location ORDER BY date
            ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)
ORDER BY location, date;

-- 4) Heavy-rain frequency by calendar month (monsoon seasonality check)
SELECT
    location,
    EXTRACT(MONTH FROM date)::int AS month,
    COUNT(*) AS days_observed,
    COUNT(*) FILTER (WHERE precipitation_sum >= 25) AS heavy_rain_days,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE precipitation_sum >= 25) / COUNT(*), 2
    ) AS heavy_rain_pct
FROM weather_daily
GROUP BY location, EXTRACT(MONTH FROM date)
ORDER BY location, month;

-- 5) Data-quality audit: gaps in the daily series per location
SELECT
    location,
    MIN(date) AS first_date,
    MAX(date) AS last_date,
    COUNT(*) AS rows_present,
    (MAX(date) - MIN(date) + 1) - COUNT(*) AS missing_days
FROM weather_daily
GROUP BY location
ORDER BY location;
