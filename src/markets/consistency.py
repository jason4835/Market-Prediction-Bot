from __future__ import annotations

import math

import numpy as np

from src.markets.inference import cluster_bootstrap_statistic


def clip_open(probability: float) -> float:
    return float(min(1.0 - 1e-4, max(1e-4, probability)))


def logit(probability: float) -> float:
    clipped = clip_open(probability)
    return math.log(clipped / (1.0 - clipped))


def sigmoid(value: float) -> float:
    clipped = min(30.0, max(-30.0, value))
    return float(1.0 / (1.0 + math.exp(-clipped)))


def mean_probability(samples: list[float]) -> float:
    return float(np.mean(np.asarray(samples, dtype=float)))


def median_probability(samples: list[float]) -> float:
    return float(np.median(np.asarray(samples, dtype=float)))


def extremized_probability(samples: list[float]) -> float:
    logits = [logit(sample) for sample in samples]
    return sigmoid(float(np.mean(np.asarray(logits, dtype=float))))


def sample_spread(samples: list[float]) -> float:
    values = np.asarray(samples, dtype=float)
    if values.size < 2:
        return float("nan")
    return float(np.std(values, ddof=1))


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    if x.size < 3:
        return float("nan")
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = math.sqrt(float(np.sum(xc**2) * np.sum(yc**2)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(xc * yc) / denom)


def ols_slope(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    xc = x - np.mean(x)
    var = float(np.sum(xc**2))
    if var == 0.0:
        return float("nan")
    return float(np.sum(xc * (y - np.mean(y))) / var)


def spread_error_report(
    spreads: np.ndarray,
    squared_errors: np.ndarray,
    clusters: np.ndarray,
    draws: int,
    seed: int,
) -> dict[str, float]:
    correlation = cluster_bootstrap_statistic(
        [spreads, squared_errors],
        pearson,
        clusters,
        draws,
        seed,
    )
    slope = cluster_bootstrap_statistic(
        [spreads, squared_errors],
        ols_slope,
        clusters,
        draws,
        seed + 1,
    )
    return {
        "n": float(np.asarray(spreads).size),
        "pearson": correlation["estimate"],
        "pearson_low": correlation["low"],
        "pearson_high": correlation["high"],
        "slope": slope["estimate"],
        "slope_low": slope["low"],
        "slope_high": slope["high"],
        "draws": float(draws),
    }
