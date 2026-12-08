from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from src.markets.score import brier_score

_NORMAL = NormalDist()


def norm_ppf(probability: float) -> float:
    return float(_NORMAL.inv_cdf(probability))


def two_sided_normal_p(statistic: float) -> float:
    if math.isnan(statistic):
        return float("nan")
    if math.isinf(statistic):
        return 0.0
    tail = 1.0 - _NORMAL.cdf(abs(statistic))
    return float(min(1.0, 2.0 * tail))


def cluster_labels(keys: list[tuple[str, ...]]) -> np.ndarray:
    index = {key: position for position, key in enumerate(sorted(set(keys)))}
    return np.array([index[key] for key in keys], dtype=int)


def _cluster_buckets(clusters: np.ndarray) -> list[np.ndarray]:
    labels = np.asarray(clusters, dtype=int)
    unique = np.unique(labels)
    return [np.flatnonzero(labels == label) for label in unique]


def cluster_bootstrap_statistic(
    columns: list[np.ndarray],
    statistic,
    clusters: np.ndarray,
    draws: int,
    seed: int,
) -> dict[str, float]:
    arrays = [np.asarray(column, dtype=float) for column in columns]
    n = int(arrays[0].size) if arrays else 0
    point = float(statistic(*arrays)) if n else float("nan")
    if n == 0 or draws <= 0:
        return {"estimate": point, "low": float("nan"), "high": float("nan"), "draws": 0.0}
    buckets = _cluster_buckets(clusters)
    if not buckets:
        return {"estimate": point, "low": float("nan"), "high": float("nan"), "draws": 0.0}
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=float)
    n_buckets = len(buckets)
    for draw in range(draws):
        picked = rng.integers(0, n_buckets, size=n_buckets)
        index = np.concatenate([buckets[int(choice)] for choice in picked])
        samples[draw] = float(statistic(*[array[index] for array in arrays]))
    low, high = np.nanquantile(samples, [0.025, 0.975])
    return {
        "estimate": point,
        "low": float(low),
        "high": float(high),
        "draws": float(draws),
        "clusters": float(n_buckets),
    }


def brier_difference(left: np.ndarray, right: np.ndarray, outcomes: np.ndarray) -> float:
    return brier_score(left, outcomes) - brier_score(right, outcomes)


def cluster_bootstrap_brier_difference(
    left: np.ndarray,
    right: np.ndarray,
    outcomes: np.ndarray,
    clusters: np.ndarray,
    draws: int,
    seed: int,
) -> dict[str, float]:
    result = cluster_bootstrap_statistic(
        [
            np.asarray(left, dtype=float),
            np.asarray(right, dtype=float),
            np.asarray(outcomes, dtype=float),
        ],
        brier_difference,
        clusters,
        draws,
        seed,
    )
    result["difference"] = result["estimate"]
    return result


def loss_differential(left: np.ndarray, right: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    actual = np.asarray(outcomes, dtype=float)
    return (np.asarray(left, dtype=float) - actual) ** 2 - (
        np.asarray(right, dtype=float) - actual
    ) ** 2


def _mean_se_iid(values: np.ndarray) -> float:
    n = int(values.size)
    if n < 2:
        return float("nan")
    return float(np.std(values, ddof=1) / math.sqrt(n))


def _mean_se_cluster(values: np.ndarray, clusters: np.ndarray) -> float:
    n = int(values.size)
    buckets = _cluster_buckets(clusters)
    g = len(buckets)
    if n < 2 or g < 2:
        return float("nan")
    center = float(np.mean(values))
    total = 0.0
    for index in buckets:
        total += float(np.sum(values[index] - center)) ** 2
    variance = (g / (g - 1.0)) * total / (n * n)
    return float(math.sqrt(variance))


def diebold_mariano(
    left: np.ndarray,
    right: np.ndarray,
    outcomes: np.ndarray,
    clusters: np.ndarray | None = None,
) -> dict[str, float]:
    differential = loss_differential(left, right, outcomes)
    n = int(differential.size)
    mean = float(np.mean(differential)) if n else float("nan")
    se_iid = _mean_se_iid(differential)
    if n == 0 or math.isnan(se_iid):
        stat_iid = float("nan")
    elif se_iid == 0.0:
        stat_iid = 0.0 if mean == 0.0 else math.copysign(float("inf"), mean)
    else:
        stat_iid = mean / se_iid
    se_cluster = float("nan")
    stat_cluster = float("nan")
    n_clusters = float("nan")
    if clusters is not None:
        se_cluster = _mean_se_cluster(differential, np.asarray(clusters))
        n_clusters = float(len(_cluster_buckets(np.asarray(clusters))))
        if math.isnan(se_cluster):
            stat_cluster = float("nan")
        elif se_cluster == 0.0:
            stat_cluster = 0.0 if mean == 0.0 else math.copysign(float("inf"), mean)
        else:
            stat_cluster = mean / se_cluster
    return {
        "mean_loss_difference": mean,
        "n": float(n),
        "se_iid": se_iid,
        "statistic_iid": stat_iid,
        "p_value_iid": two_sided_normal_p(stat_iid),
        "se_cluster": se_cluster,
        "statistic_cluster": stat_cluster,
        "p_value_cluster": two_sided_normal_p(stat_cluster),
        "clusters": n_clusters,
    }


def sample_size_for_mean_difference(
    sigma: float,
    delta: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    if delta <= 0.0 or math.isnan(sigma) or sigma < 0.0:
        return 0
    z = norm_ppf(1.0 - alpha / 2.0) + norm_ppf(power)
    if sigma == 0.0:
        return 1
    return int(math.ceil((z * sigma / delta) ** 2))


def cluster_adjusted_sample_size(
    n: int,
    se_iid: float,
    se_cluster: float,
    delta: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    if n <= 0 or delta <= 0.0 or se_iid <= 0.0 or math.isnan(se_cluster) or se_cluster < 0.0:
        return 0
    z = norm_ppf(1.0 - alpha / 2.0) + norm_ppf(power)
    target_se = delta / z
    if se_cluster == 0.0:
        return 1
    return int(math.ceil(n * (se_cluster / target_se) ** 2))


def power_report(
    differential: np.ndarray,
    clusters: np.ndarray,
    deltas: tuple[float, ...] = (0.005, 0.01),
) -> dict[str, object]:
    values = np.asarray(differential, dtype=float)
    n = int(values.size)
    sigma = float(np.std(values, ddof=1)) if n > 1 else float("nan")
    se_iid = _mean_se_iid(values)
    se_cluster = _mean_se_cluster(values, np.asarray(clusters))
    rows = []
    for delta in deltas:
        iid_n = sample_size_for_mean_difference(sigma, delta)
        cluster_n = cluster_adjusted_sample_size(n, se_iid, se_cluster, delta)
        rows.append(
            {
                "delta": float(delta),
                "alpha": 0.05,
                "power": 0.80,
                "n_iid": iid_n,
                "n_cluster": cluster_n,
            }
        )
    design_effect = float("nan")
    if se_iid > 0.0 and not math.isnan(se_cluster):
        design_effect = float((se_cluster / se_iid) ** 2)
    return {
        "n": n,
        "sigma_loss_difference": sigma,
        "se_iid": se_iid,
        "se_cluster": se_cluster,
        "design_effect": design_effect,
        "clusters": float(len(_cluster_buckets(np.asarray(clusters)))) if n else 0.0,
        "targets": rows,
    }
