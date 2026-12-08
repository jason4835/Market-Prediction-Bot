from __future__ import annotations

import numpy as np


def clip_probability(probability: float) -> float:
    return float(min(1.0 - 1e-6, max(1e-6, probability)))


def brier_score(probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    probs = np.asarray(probabilities, dtype=float)
    actual = np.asarray(outcomes, dtype=float)
    if probs.size == 0:
        return float("nan")
    return float(np.mean((probs - actual) ** 2))


def log_loss(probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    probs = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    actual = np.asarray(outcomes, dtype=float)
    if probs.size == 0:
        return float("nan")
    loss = -(actual * np.log(probs) + (1.0 - actual) * np.log(1.0 - probs))
    return float(np.mean(loss))


def calibration_bins(
    probabilities: np.ndarray, outcomes: np.ndarray, bins: int = 10
) -> list[dict[str, float | None]]:
    probs = np.asarray(probabilities, dtype=float)
    actual = np.asarray(outcomes, dtype=float)
    rows: list[dict[str, float | None]] = []
    for index in range(bins):
        lo = index / bins
        hi = (index + 1) / bins
        if index == bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": float(index),
                    "lo": lo,
                    "hi": hi,
                    "predicted": None,
                    "actual": None,
                    "n": 0.0,
                }
            )
            continue
        rows.append(
            {
                "bin": float(index),
                "lo": lo,
                "hi": hi,
                "predicted": float(probs[mask].mean()),
                "actual": float(actual[mask].mean()),
                "n": float(count),
            }
        )
    return rows


def murphy_decomposition(
    probabilities: np.ndarray, outcomes: np.ndarray, bins: int = 10
) -> dict[str, float]:
    probs = np.asarray(probabilities, dtype=float)
    actual = np.asarray(outcomes, dtype=float)
    n = int(probs.size)
    if n == 0:
        return {
            "uncertainty": float("nan"),
            "resolution": float("nan"),
            "reliability": float("nan"),
        }
    base = float(actual.mean())
    uncertainty = base * (1.0 - base)
    reliability = 0.0
    resolution = 0.0
    table = calibration_bins(probs, actual, bins)
    for row in table:
        count = int(row["n"] or 0)
        if count == 0 or row["predicted"] is None or row["actual"] is None:
            continue
        weight = count / n
        reliability += weight * (float(row["predicted"]) - float(row["actual"])) ** 2
        resolution += weight * (float(row["actual"]) - base) ** 2
    return {
        "uncertainty": float(uncertainty),
        "resolution": float(resolution),
        "reliability": float(reliability),
    }


def paired_bootstrap_difference(
    left: np.ndarray,
    right: np.ndarray,
    outcomes: np.ndarray,
    draws: int,
    seed: int,
) -> dict[str, float]:
    first = np.asarray(left, dtype=float)
    second = np.asarray(right, dtype=float)
    actual = np.asarray(outcomes, dtype=float)
    n = int(first.size)
    point = brier_score(first, actual) - brier_score(second, actual)
    if n == 0:
        return {"difference": float("nan"), "low": float("nan"), "high": float("nan"), "draws": 0.0}
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=float)
    for draw in range(draws):
        index = rng.integers(0, n, size=n)
        samples[draw] = brier_score(first[index], actual[index]) - brier_score(
            second[index], actual[index]
        )
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "difference": float(point),
        "low": float(low),
        "high": float(high),
        "draws": float(draws),
    }


def category_counts(categories: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in categories:
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
