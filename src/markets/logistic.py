from __future__ import annotations

import math

import numpy as np

from src.prediction.calibration import compute_trust_weight


def _logit(price: float) -> float:
    clipped = min(1.0 - 1e-4, max(1e-4, price))
    return math.log(clipped / (1.0 - clipped))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def fit_logistic(
    features: np.ndarray, outcomes: np.ndarray, alpha: float, steps: int = 250
) -> np.ndarray:
    design = np.column_stack([np.ones(features.shape[0]), features])
    weights = np.zeros(design.shape[1], dtype=float)
    count = max(1, features.shape[0])
    for _ in range(steps):
        predicted = _sigmoid(design @ weights)
        gradient = design.T @ (predicted - outcomes) / count
        penalty = alpha * weights
        penalty[0] = 0.0
        gradient = gradient + penalty
        weights = weights - 0.2 * gradient
    return weights


def predict_logistic(weights: np.ndarray, features: np.ndarray) -> float:
    design = np.concatenate([np.ones(1), features])
    return float(_sigmoid(np.array([design @ weights]))[0])


def walk_forward_probabilities(
    records: list[dict[str, object]],
    *,
    alpha: float,
    min_train: int,
    base_trust: float,
    confidence: float,
    sample_k: float = 20.0,
    max_trust: float = 0.8,
) -> list[dict[str, object]]:
    ordered = sorted(records, key=lambda row: str(row["forecast_time"]))
    scored: list[dict[str, object]] = []
    for index, row in enumerate(ordered):
        forecast_time = str(row["forecast_time"])
        history = [past for past in ordered[:index] if str(past["resolution_time"]) < forecast_time]
        if len(history) < min_train:
            continue
        categories = sorted({str(item["category"]) for item in history})
        train_x, train_y, center, scale = _design(history, categories)
        weights = fit_logistic(train_x, train_y, alpha)
        feature = _one(row, categories, center, scale)
        raw = predict_logistic(weights, feature)
        category = str(row["category"])
        same = [
            item
            for item in history
            if str(item["category"]) == category and "model_probability" in item
        ]
        if same:
            brier = float(
                np.mean(
                    [
                        (float(item["model_probability"]) - int(item["outcome"])) ** 2
                        for item in same
                    ]
                )
            )
            n_resolved = len(same)
        else:
            brier = 0.25
            n_resolved = 0
        trust = compute_trust_weight(
            category=category,
            confidence=confidence,
            n_resolved=n_resolved,
            category_brier=brier,
            base_trust=base_trust,
            max_trust=max_trust,
            sample_k=sample_k,
        )
        market = float(row["yes_price"])
        used = trust * raw + (1.0 - trust) * market
        stamped = dict(row)
        stamped["model_probability"] = raw
        stamped["shrunk_probability"] = float(min(1.0, max(0.0, used)))
        stamped["trust_weight"] = float(trust)
        scored.append(stamped)
        row["model_probability"] = raw
    return scored


def _design(
    rows: list[dict[str, object]], categories: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = np.vstack([_numeric(row) for row in rows])
    center = raw.mean(axis=0)
    scale = raw.std(axis=0, ddof=1)
    scale = np.where(scale < 1e-8, 1.0, scale)
    scaled = (raw - center) / scale
    cats = np.vstack([_category_row(str(row["category"]), categories) for row in rows])
    features = np.column_stack([scaled, cats]) if categories else scaled
    outcomes = np.array([int(row["outcome"]) for row in rows], dtype=float)
    return features, outcomes, center, scale


def _one(
    row: dict[str, object], categories: list[str], center: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    numeric = (_numeric(row) - center) / scale
    cats = _category_row(str(row["category"]), categories)
    if cats.size:
        return np.concatenate([numeric, cats])
    return numeric


def _numeric(row: dict[str, object]) -> np.ndarray:
    return np.array(
        [_logit(float(row["yes_price"])), math.log1p(float(row["volume"]))], dtype=float
    )


def _category_row(category: str, categories: list[str]) -> np.ndarray:
    return np.array([1.0 if category == name else 0.0 for name in categories], dtype=float)
