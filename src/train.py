"""Train and honestly evaluate heavy-rain-tomorrow models.

Usage:
    python -m src.ingest --start 2015-01-01 --end 2024-12-31
    python -m src.train
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    HEAVY_RAIN_THRESHOLD_MM,
    METRICS_PATH,
    MODEL_PATH,
    PROCESSED_CSV,
    TRAIN_END_YEAR,
    VALIDATION_YEAR,
)
from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
    build_features,
)


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def candidate_models() -> dict[str, Pipeline]:
    return {
        "dummy_prior": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=False)),
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=True)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def tune_threshold(y_true: pd.Series, probability) -> float:
    """Pick the alert threshold maximising F1 on validation data only.

    A default 0.5 threshold is meaningless when heavy rain occurs on ~1% of
    days: a well-ranked model may still never predict above 0.5.
    """
    candidates = [i / 1000 for i in range(5, 501, 5)]
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in candidates:
        f1 = f1_score(y_true, probability >= threshold, zero_division=0)
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1
    return float(best_threshold)


def evaluate(y_true: pd.Series, probability, threshold: float = 0.5) -> dict:
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "rows": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "precision_at_threshold": float(
            precision_score(y_true, predicted, zero_division=0)
        ),
        "recall_at_threshold": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_at_threshold": float(f1_score(y_true, predicted, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def split_by_time(df: pd.DataFrame):
    year = df["date"].dt.year
    train = df[year <= TRAIN_END_YEAR]
    validation = df[year == VALIDATION_YEAR]
    test = df[year > VALIDATION_YEAR]
    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "Temporal split produced an empty set. Ingest a wider date range "
            f"(train <= {TRAIN_END_YEAR}, validation = {VALIDATION_YEAR}, "
            f"test > {VALIDATION_YEAR})."
        )
    return train, validation, test


def main() -> None:
    if not PROCESSED_CSV.exists():
        raise FileNotFoundError(
            f"{PROCESSED_CSV} not found. Run: python -m src.ingest"
        )

    raw = pd.read_csv(PROCESSED_CSV, parse_dates=["date"])
    df = build_features(raw)
    train, validation, test = split_by_time(df)

    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    for name, model in candidate_models().items():
        model.fit(train[FEATURE_COLUMNS], train[TARGET])
        val_prob = model.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
        threshold = tune_threshold(validation[TARGET], val_prob)
        results[name] = {
            "validation": evaluate(validation[TARGET], val_prob, threshold)
        }
        fitted[name] = model
        print(
            f"{name}: validation PR-AUC="
            f"{results[name]['validation']['pr_auc']:.4f} "
            f"recall@tuned={results[name]['validation']['recall_at_threshold']:.3f} "
            f"(threshold={results[name]['validation']['threshold']:.3f})"
        )

    # Select on validation only. The test period is evaluated once, afterwards.
    best_name = max(
        results, key=lambda n: results[n]["validation"]["pr_auc"]
    )
    best_model = fitted[best_name]
    test_prob = best_model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    # Reuse the validation-tuned threshold; never tune on the test period.
    chosen_threshold = results[best_name]["validation"]["threshold"]
    results[best_name]["test"] = evaluate(
        test[TARGET], test_prob, chosen_threshold
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    report = {
        "target": f"precipitation tomorrow >= {HEAVY_RAIN_THRESHOLD_MM} mm",
        "target_is_proxy_not_verified_flood": True,
        "split": {
            "train_years": f"<= {TRAIN_END_YEAR}",
            "validation_year": VALIDATION_YEAR,
            "test_years": f"> {VALIDATION_YEAR}",
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
        },
        "selected_model": best_name,
        "selection_rule": "highest validation PR-AUC; alert threshold tuned "
        "for F1 on validation only, then frozen for test",
        "results": results,
        "limitations": [
            "Heavy rain is a proxy; no verified flood-event labels are used.",
            "Weather is gridded reanalysis, not local rain-gauge measurement.",
            "No river discharge, soil moisture, elevation, drainage, or "
            "population-exposure features are included in v1.",
            "Probabilities are not yet calibrated for operational alerting.",
        ],
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSelected model: {best_name}")
    print(f"Test PR-AUC: {results[best_name]['test']['pr_auc']:.4f}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
