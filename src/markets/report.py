from __future__ import annotations

from typing import Any

import numpy as np

from src.markets.consistency import (
    extremized_probability,
    mean_probability,
    median_probability,
    sample_spread,
    spread_error_report,
)
from src.markets.inference import (
    cluster_bootstrap_brier_difference,
    cluster_labels,
    diebold_mariano,
    loss_differential,
    power_report,
)
from src.markets.leakage import audit_cached_articles, audit_question_texts
from src.markets.pool import walk_forward_logit_pool
from src.markets.score import (
    brier_score,
    calibration_bins,
    category_counts,
    log_loss,
    murphy_decomposition,
)
from src.markets.timing import parse_time

_POINT_ARMS = (
    "app_anchor",
    "shown_news",
    "blind_news",
    "shown_none",
    "blind_none",
    "blind_base_rate",
)
_SAMPLE_ARM = "blind_news_k"


def build_forecast_study(
    rows: list[dict[str, Any]],
    llm_forecasts: list[dict[str, Any]],
    ablation: dict[str, Any],
    articles: dict[str, Any],
    *,
    draws: int,
    seed: int,
    alpha: float,
    min_train: int,
    input_usd_per_million: float,
    output_usd_per_million: float,
) -> dict[str, Any]:
    indexed = {str(row["id"]): row for row in rows}
    points = {arm: _point_map(arm, llm_forecasts, ablation) for arm in _POINT_ARMS}
    common = [
        market_id
        for market_id, row in indexed.items()
        if all(market_id in points[arm] for arm in _POINT_ARMS)
    ]
    common_rows = [indexed[market_id] for market_id in common]
    common_rows.sort(key=lambda row: str(row["forecast_time"]))
    arms = {}
    for name in _POINT_ARMS:
        probs = np.array([points[name][str(row["id"])] for row in common_rows], dtype=float)
        arms[name] = _score_vectors(common_rows, probs, draws, seed)
    consistency = _consistency_block(common_rows, ablation, draws, seed)
    pools = {
        "blind_news": _pool_block(common_rows, points["blind_news"], alpha, min_train, draws, seed),
        "app_anchor": _pool_block(common_rows, points["app_anchor"], alpha, min_train, draws, seed),
    }
    market_vs_coin = _market_versus_coin(common_rows, draws, seed)
    return {
        "dataset": _mix(rows),
        "common": _mix(common_rows),
        "market_vs_coin": market_vs_coin,
        "arm_coverage": {name: len(table) for name, table in points.items()},
        "arms": arms,
        "consistency": consistency,
        "pools": pools,
        "leakage": _leakage(rows, articles),
        "spend": _spend(llm_forecasts, ablation, input_usd_per_million, output_usd_per_million),
        "protocol": _protocol(int(ablation.get("consistency_k") or 0)),
    }


def _score_vectors(
    rows: list[dict[str, Any]], probabilities: np.ndarray, draws: int, seed: int
) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    market = np.array([float(row["yes_price"]) for row in rows], dtype=float)
    outcomes = np.array([int(row["outcome"]) for row in rows], dtype=float)
    coin = np.full(outcomes.shape, 0.5)
    clusters = _clusters(rows, True)
    dates = _clusters(rows, False)
    differential = loss_differential(probabilities, market, outcomes)
    return {
        "n": len(rows),
        "brier": brier_score(probabilities, outcomes),
        "market_brier": brier_score(market, outcomes),
        "coin_brier": brier_score(coin, outcomes),
        "log_loss": log_loss(probabilities, outcomes),
        "market_log_loss": log_loss(market, outcomes),
        "coin_log_loss": log_loss(coin, outcomes),
        "vs_market": cluster_bootstrap_brier_difference(
            probabilities, market, outcomes, clusters, draws, seed
        ),
        "vs_coin": cluster_bootstrap_brier_difference(
            probabilities, coin, outcomes, clusters, draws, seed + 1
        ),
        "vs_market_by_date": cluster_bootstrap_brier_difference(
            probabilities, market, outcomes, dates, draws, seed + 2
        ),
        "dm_market": diebold_mariano(probabilities, market, outcomes, clusters),
        "calibration": calibration_bins(probabilities, outcomes),
        "decomposition": murphy_decomposition(probabilities, outcomes),
        "power_vs_market": power_report(differential, clusters),
    }


def _consistency_block(
    rows: list[dict[str, Any]], ablation: dict[str, Any], draws: int, seed: int
) -> dict[str, Any]:
    k = int(ablation.get("consistency_k") or 0)
    usable = []
    samples = []
    bucket = (ablation.get("arms") or {}).get(_SAMPLE_ARM) or {}
    for row in rows:
        draw = bucket.get(str(row["id"])) or {}
        values = [
            float(item["probability"])
            for item in draw.get("samples") or []
            if "probability" in item
        ]
        if k > 0 and len(values) >= k:
            usable.append(row)
            samples.append(values[:k])
    if not usable:
        return {"n": 0, "k": k, "arm": _SAMPLE_ARM}
    aggregates = {
        "mean": [mean_probability(draw) for draw in samples],
        "median": [median_probability(draw) for draw in samples],
        "extremized": [extremized_probability(draw) for draw in samples],
    }
    scored = {
        name: _score_vectors(usable, np.array(values, dtype=float), draws, seed)
        for name, values in aggregates.items()
    }
    spreads = np.array([sample_spread(draw) for draw in samples], dtype=float)
    squared = (
        np.array(aggregates["mean"], dtype=float)
        - np.array([int(row["outcome"]) for row in usable])
    ) ** 2
    clusters = _clusters(usable, True)
    terciles = _terciles(spreads, squared)
    return {
        "n": len(usable),
        "k": k,
        "arm": _SAMPLE_ARM,
        "extremized_definition": "sigmoid of the mean logit of the k samples",
        "aggregates": scored,
        "spread_vs_squared_error": spread_error_report(spreads, squared, clusters, draws, seed + 3),
        "spread_terciles": terciles,
    }


def _pool_block(
    rows: list[dict[str, Any]],
    probabilities: dict[str, float],
    alpha: float,
    min_train: int,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    prepared = []
    for row in rows:
        market_id = str(row["id"])
        if market_id not in probabilities:
            continue
        stamped = dict(row)
        stamped["claude_probability"] = float(probabilities[market_id])
        prepared.append(stamped)
    scored = walk_forward_logit_pool(
        prepared,
        probability_key="claude_probability",
        alpha=alpha,
        min_train=min_train,
    )
    if not scored:
        return {"n": 0}
    pool = np.array([float(row["pool_probability"]) for row in scored], dtype=float)
    market_only = np.array([float(row["market_only_probability"]) for row in scored], dtype=float)
    market = np.array([float(row["yes_price"]) for row in scored], dtype=float)
    claude = np.array([float(row["claude_probability"]) for row in scored], dtype=float)
    outcomes = np.array([int(row["outcome"]) for row in scored], dtype=float)
    clusters = _clusters(scored, True)
    weights = [row["pool_weights"] for row in scored if row.get("pool_weights")]
    claude_weight = (
        float(np.mean([float(item[2]) for item in weights])) if weights else float("nan")
    )
    return {
        "n": len(scored),
        "market_brier": brier_score(market, outcomes),
        "market_only_brier": brier_score(market_only, outcomes),
        "pool_brier": brier_score(pool, outcomes),
        "claude_brier": brier_score(claude, outcomes),
        "pool_minus_market": cluster_bootstrap_brier_difference(
            pool, market, outcomes, clusters, draws, seed + 4
        ),
        "pool_minus_market_only": cluster_bootstrap_brier_difference(
            pool, market_only, outcomes, clusters, draws, seed + 5
        ),
        "dm_pool_vs_market": diebold_mariano(pool, market, outcomes, clusters),
        "dm_pool_vs_market_only": diebold_mariano(pool, market_only, outcomes, clusters),
        "mean_claude_logit_weight": claude_weight,
        "mean_market_logit_weight": float(np.mean([float(item[1]) for item in weights]))
        if weights
        else float("nan"),
    }


def _leakage(rows: list[dict[str, Any]], articles: dict[str, Any]) -> dict[str, Any]:
    questions = audit_question_texts(rows)
    stored = articles.get("articles") if isinstance(articles.get("articles"), dict) else articles
    if not isinstance(stored, dict):
        stored = {}
    times = {str(row["id"]): str(row.get("forecast_time") or "") for row in rows}
    relevant = {key: value for key, value in stored.items() if key in times}
    checked = audit_cached_articles(relevant, times)
    checked["contracts_in_dataset"] = len(rows)
    checked["contracts_missing_article_record"] = len(times) - len(relevant)
    questions["articles"] = checked
    return questions


def _spend(
    llm_forecasts: list[dict[str, Any]],
    ablation: dict[str, Any],
    input_rate: float,
    output_rate: float,
) -> dict[str, Any]:
    llm_in = sum(int(row.get("input_tokens") or 0) for row in llm_forecasts if "probability" in row)
    llm_out = sum(
        int(row.get("output_tokens") or 0) for row in llm_forecasts if "probability" in row
    )
    ab_in = int(ablation.get("input_tokens") or 0)
    ab_out = int(ablation.get("output_tokens") or 0)
    usd = (llm_in + ab_in) / 1_000_000 * input_rate + (llm_out + ab_out) / 1_000_000 * output_rate
    return {
        "llm_input_tokens": llm_in,
        "llm_output_tokens": llm_out,
        "ablation_input_tokens": ab_in,
        "ablation_output_tokens": ab_out,
        "ablation_api_calls": int(ablation.get("api_calls") or 0),
        "estimated_usd": usd,
        "ablation_header_usd": float(ablation.get("estimated_usd") or 0.0),
        "stopped": ablation.get("stopped"),
        "plan": ablation.get("plan"),
        "input_usd_per_million": input_rate,
        "output_usd_per_million": output_rate,
    }


def _protocol(k: int) -> dict[str, str]:
    matched = (
        "Same instructions. The price line is either a price or the word withheld. "
        "News is the deterministic brief from articles whose timestamps are at or before the forecast."
    )
    return {
        "app_anchor": "Production prompt. The price is shown and the prompt says to anchor on it.",
        "shown_news": "Matched template with the price and with news. " + matched,
        "blind_news": "Matched template with the price withheld and with news. " + matched,
        "shown_none": "Matched template with the price and with the empty-brief text.",
        "blind_none": "Matched template with the price withheld and with the empty-brief text.",
        "blind_base_rate": "Price withheld. The prompt says to start from a base rate, then update from the brief.",
        "blind_news_k": (
            f"{k} independent draws of the blind_news prompt. The API rejects a temperature field, "
            "so every draw uses the server default. The 2x2 cell is a separate single draw of the same prompt."
        ),
    }


def _point_map(
    arm: str, llm_forecasts: list[dict[str, Any]], ablation: dict[str, Any]
) -> dict[str, float]:
    if arm == "app_anchor":
        return {
            str(row["id"]): float(row["probability"])
            for row in llm_forecasts
            if "probability" in row and "id" in row
        }
    bucket = (ablation.get("arms") or {}).get(arm) or {}
    return {
        str(market_id): float(row["probability"])
        for market_id, row in bucket.items()
        if isinstance(row, dict) and "probability" in row
    }


def _clusters(rows: list[dict[str, Any]], with_category: bool) -> np.ndarray:
    keys = []
    for row in rows:
        stamp = parse_time(row.get("resolution_time"))
        day = stamp.date().isoformat() if stamp is not None else "unknown"
        if with_category:
            keys.append((day, str(row.get("category") or "")))
        else:
            keys.append((day,))
    return cluster_labels(keys)


def _mix(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stamps = [parse_time(row.get("resolution_time")) for row in rows]
    valid = [stamp for stamp in stamps if stamp is not None]
    return {
        "n": len(rows),
        "categories": category_counts([str(row.get("category") or "") for row in rows]),
        "sources": category_counts([str(row.get("source") or "") for row in rows]),
        "resolution_start": min(valid).date().isoformat() if valid else None,
        "resolution_end": max(valid).date().isoformat() if valid else None,
        "max_category_share": _max_share(rows),
    }


def _max_share(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return float("nan")
    counts = category_counts([str(row.get("category") or "") for row in rows])
    return max(counts.values()) / len(rows)


def _market_versus_coin(rows: list[dict[str, Any]], draws: int, seed: int) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    market = np.array([float(row["yes_price"]) for row in rows], dtype=float)
    outcomes = np.array([int(row["outcome"]) for row in rows], dtype=float)
    coin = np.full(outcomes.shape, 0.5)
    clusters = _clusters(rows, True)
    return {
        "n": len(rows),
        "market_brier": brier_score(market, outcomes),
        "coin_brier": brier_score(coin, outcomes),
        "vs_coin": cluster_bootstrap_brier_difference(
            market, coin, outcomes, clusters, draws, seed + 6
        ),
        "dm": diebold_mariano(market, coin, outcomes, clusters),
    }


def _terciles(spreads: np.ndarray, squared_errors: np.ndarray) -> list[dict[str, float]]:
    if spreads.size < 3 or float(np.nanstd(spreads)) == 0.0:
        return []
    zero = spreads <= 1e-12
    if int(zero.sum()) >= int(spreads.size / 3):
        groups = [("zero_spread", zero), ("positive_spread", ~zero)]
        rows = []
        for name, mask in groups:
            count = int(mask.sum())
            rows.append(
                {
                    "group": name,
                    "n": float(count),
                    "mean_spread": float(np.mean(spreads[mask])) if count else float("nan"),
                    "mean_squared_error": float(np.mean(squared_errors[mask]))
                    if count
                    else float("nan"),
                }
            )
        return rows
    edges = np.nanquantile(spreads, [1.0 / 3.0, 2.0 / 3.0])
    bounds = [(-np.inf, edges[0]), (edges[0], edges[1]), (edges[1], np.inf)]
    rows = []
    for index, (low, high) in enumerate(bounds, start=1):
        if index == 1:
            mask = spreads <= high
        elif index == 2:
            mask = (spreads > low) & (spreads <= high)
        else:
            mask = spreads > low
        count = int(mask.sum())
        rows.append(
            {
                "tercile": float(index),
                "n": float(count),
                "mean_spread": float(np.mean(spreads[mask])) if count else float("nan"),
                "mean_squared_error": float(np.mean(squared_errors[mask]))
                if count
                else float("nan"),
            }
        )
    return rows
