from __future__ import annotations

from typing import Any

import numpy as np

from src.markets.consistency import logit, sigmoid
from src.markets.logistic import fit_logistic, predict_logistic


def _features(market: np.ndarray, claude: np.ndarray | None) -> np.ndarray:
    market_logit = np.array([logit(float(value)) for value in market], dtype=float)
    if claude is None:
        return market_logit.reshape(-1, 1)
    claude_logit = np.array([logit(float(value)) for value in claude], dtype=float)
    return np.column_stack([market_logit, claude_logit])


def walk_forward_logit_pool(
    records: list[dict[str, Any]],
    *,
    probability_key: str,
    alpha: float,
    min_train: int,
) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda row: str(row["forecast_time"]))
    scored: list[dict[str, Any]] = []
    for index, row in enumerate(ordered):
        forecast_time = str(row["forecast_time"])
        history = [past for past in ordered[:index] if str(past["resolution_time"]) < forecast_time]
        if len(history) < min_train:
            continue
        market_train = np.array([float(item["yes_price"]) for item in history], dtype=float)
        claude_train = np.array([float(item[probability_key]) for item in history], dtype=float)
        outcomes = np.array([int(item["outcome"]) for item in history], dtype=float)
        market_weights = fit_logistic(_features(market_train, None), outcomes, alpha)
        pool_weights = fit_logistic(_features(market_train, claude_train), outcomes, alpha)
        market_now = np.array([float(row["yes_price"])], dtype=float)
        claude_now = np.array([float(row[probability_key])], dtype=float)
        stamped = dict(row)
        stamped["market_only_probability"] = predict_logistic(
            market_weights, _features(market_now, None)[0]
        )
        stamped["pool_probability"] = predict_logistic(
            pool_weights, _features(market_now, claude_now)[0]
        )
        stamped["pool_weights"] = [float(weight) for weight in pool_weights]
        stamped["market_only_weights"] = [float(weight) for weight in market_weights]
        scored.append(stamped)
    return scored


def sigmoid_check(value: float) -> float:
    return sigmoid(value)
