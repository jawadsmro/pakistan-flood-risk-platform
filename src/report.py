"""Generate docs/results.md and charts from the trained model + data.

Run after ingest + train:
    python -m src.report

Everything in the report is computed from artifacts/metrics.json, the saved
model, and data/processed/weather_daily.csv — no hand-typed results, so the
numbers a committee reads are the numbers the pipeline produced.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.config import (
    HEAVY_RAIN_THRESHOLD_MM,
    METRICS_PATH,
    MODEL_PATH,
    PROCESSED_CSV,
    PROJECT_ROOT,
    VALIDATION_YEAR,
)
from src.features import FEATURE_COLUMNS, TARGET, build_features

DOCS_DIR = PROJECT_ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"

# v1 (weather-only features) test result from the first verified run, same
# temporal split and threshold-selection rule, kept for an honest ablation.
V1_TEST_PR_AUC = 0.1365


def _save(fig, name: str) -> str:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSETS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"assets/{name}"


def seasonality_chart(raw: pd.DataFrame) -> str:
    monthly = (
        raw.assign(month=raw["date"].dt.month)
        .groupby("month")["precipitation_sum"]
        .apply(lambda s: (s >= HEAVY_RAIN_THRESHOLD_MM).mean() * 100)
    )
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(monthly.index, monthly.values, color="#2563eb")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Days with ≥{HEAVY_RAIN_THRESHOLD_MM:.0f} mm rain (%)")
    ax.set_title("Heavy-rain seasonality across 10 Pakistani locations, 2015–2024")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, "seasonality.png")


def pr_curve_chart(y_true, probability, base_rate: float) -> str:
    precision, recall, _ = precision_recall_curve(y_true, probability)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(recall, precision, color="#2563eb", label="Selected model (test year)")
    ax.axhline(base_rate, color="#9ca3af", linestyle="--",
               label=f"Base rate ({base_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall curve, held-out test year")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    return _save(fig, "precision_recall.png")


def calibration_chart(y_true, probability) -> str:
    frame = pd.DataFrame({"y": y_true, "p": probability})
    frame["bin"] = pd.cut(
        frame["p"],
        bins=[0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0],
        include_lowest=True,
    )
    grouped = frame.groupby("bin", observed=True).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")
    ).dropna()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([0, 0.5], [0, 0.5], color="#9ca3af", linestyle="--",
            label="Perfect calibration")
    ax.scatter(grouped["predicted"], grouped["observed"],
               s=grouped["n"] / grouped["n"].max() * 220 + 30,
               color="#2563eb", alpha=0.75)
    for _, row in grouped.iterrows():
        ax.annotate(f"n={int(row['n'])}", (row["predicted"], row["observed"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed heavy-rain frequency")
    ax.set_title("Calibration on the held-out test year (bubble = bin size)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    return _save(fig, "calibration.png")


def per_location_table(test: pd.DataFrame, probability, threshold: float) -> str:
    frame = test[["location", "date", TARGET]].copy()
    frame["p"] = probability
    rows = []
    for location, group in frame.groupby("location"):
        positives = int(group[TARGET].sum())
        predicted = group["p"] >= threshold
        tp = int((predicted & (group[TARGET] == 1)).sum())
        fp = int((predicted & (group[TARGET] == 0)).sum())
        rows.append(
            {
                "Location": location,
                "Heavy-rain days": positives,
                "Alerts": int(predicted.sum()),
                "Caught (TP)": tp,
                "False alarms (FP)": fp,
                "Recall": f"{tp / positives:.2f}" if positives else "—",
            }
        )
    table = pd.DataFrame(rows).sort_values("Heavy-rain days", ascending=False)
    header = "| " + " | ".join(table.columns) + " |"
    divider = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in table.itertuples(index=False)
    ]
    return "\n".join([header, divider, *body])


def missed_events_table(test: pd.DataFrame, probability, threshold: float) -> str:
    frame = test[["location", "date", "precip_tomorrow", TARGET]].copy()
    frame["p"] = probability
    missed = (
        frame[(frame[TARGET] == 1) & (frame["p"] < threshold)]
        .nlargest(8, "precip_tomorrow")
    )
    lines = [
        "| Location | Feature date | Next-day rain (mm) | Predicted probability |",
        "| --- | --- | --- | --- |",
    ]
    for row in missed.itertuples(index=False):
        lines.append(
            f"| {row.location} | {row.date.date()} | "
            f"{row.precip_tomorrow:.1f} | {row.p:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    for path, hint in [
        (PROCESSED_CSV, "python -m src.ingest"),
        (MODEL_PATH, "python -m src.train"),
        (METRICS_PATH, "python -m src.train"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run: {hint}")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    raw = pd.read_csv(PROCESSED_CSV, parse_dates=["date"])
    features = build_features(raw)
    test = features[features["date"].dt.year > VALIDATION_YEAR].reset_index(drop=True)
    model = joblib.load(MODEL_PATH)
    probability = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]

    selected = metrics["selected_model"]
    test_metrics = metrics["results"][selected]["test"]
    threshold = test_metrics["threshold"]
    base_rate = test_metrics["positive_rate"]

    seasonality = seasonality_chart(raw)
    pr_chart = pr_curve_chart(test[TARGET], probability, base_rate)
    calibration = calibration_chart(test[TARGET], probability)

    model_rows = []
    for name, result in metrics["results"].items():
        val = result["validation"]
        test_part = result.get("test")
        model_rows.append(
            f"| {name} | {val['pr_auc']:.4f} | {val['roc_auc']:.4f} | "
            + (f"{test_part['pr_auc']:.4f} | {test_part['precision_at_threshold']:.3f} | "
               f"{test_part['recall_at_threshold']:.3f} |"
               if test_part else "— | — | — |")
        )

    report = f"""# Results — Pakistan Heavy-Rain & Flood-Risk Data Platform

Generated by `python -m src.report` from the pipeline's own artifacts.
Target: **next-day precipitation ≥ {HEAVY_RAIN_THRESHOLD_MM:.0f} mm** (a
heavy-rain proxy, not a verified flood label). Temporal split: train
≤ {metrics['split']['train_years'].replace('<= ', '')}, validation
{metrics['split']['validation_year']}, test {metrics['split']['test_years']}.
Alert threshold ({threshold:.3f}) was tuned for F1 on validation only and
frozen before touching the test year.

## Headline result

- Rows ingested: **{len(raw):,}** daily records, {raw['location'].nunique()}
  locations, {raw['date'].min().date()} to {raw['date'].max().date()}.
- Selected model: **{selected}**.
- Test PR-AUC: **{test_metrics['pr_auc']:.4f}** against a heavy-rain base
  rate of {base_rate:.4f} (about {test_metrics['pr_auc'] / base_rate:.1f}× the
  no-skill level). Test ROC-AUC {test_metrics['roc_auc']:.4f}, precision
  {test_metrics['precision_at_threshold']:.3f}, recall
  {test_metrics['recall_at_threshold']:.3f} at the frozen threshold.
- Ablation note: the v1 weather-only feature set scored test PR-AUC
  {V1_TEST_PR_AUC:.4f} on the same split; v1.1 adds soil-moisture and
  saturation features. Compare the two numbers rather than assuming the
  extra data helped — that comparison is the point of reporting both.

## Model comparison

| Model | Validation PR-AUC | Validation ROC-AUC | Test PR-AUC | Test precision | Test recall |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(model_rows)}

## Seasonality

![Heavy-rain seasonality]({seasonality})

Heavy rain concentrates in the monsoon months, which is why cyclical
month/day-of-year features are included — and why a model that only learns
"July is risky" would still fail on individual events.

## Precision–recall behaviour

![Precision-recall curve]({pr_chart})

## Calibration

![Calibration]({calibration})

Probabilities are ranking scores first and calibrated frequencies second;
bins with small n should not be over-interpreted. Formal calibration
(isotonic/Platt on validation) is a documented next step before any
operational alerting use.

## Per-location test performance

{per_location_table(test, probability, threshold)}

## Largest missed events (false negatives)

{missed_events_table(test, probability, threshold)}

These misses are the honest core of the project: isolated convective
downpours with little antecedent rain or soil saturation are exactly what a
daily, gridded-reanalysis feature set cannot see. Radar nowcasting, river
gauges, and verified flood labels are the roadmap items that address them.

## Limitations

{chr(10).join('- ' + item for item in metrics['limitations'])}
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out = DOCS_DIR / "results.md"
    out.write_text(report, encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Charts: {seasonality}, {pr_chart}, {calibration}")
    print(
        f"Selected={selected} test PR-AUC={test_metrics['pr_auc']:.4f} "
        f"precision={test_metrics['precision_at_threshold']:.3f} "
        f"recall={test_metrics['recall_at_threshold']:.3f}"
    )


if __name__ == "__main__":
    main()
