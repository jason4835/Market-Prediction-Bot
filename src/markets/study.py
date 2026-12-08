from __future__ import annotations

from typing import Any

import numpy as np

from src.markets.config import MarketStudyConfig
from src.markets.kelly import simulate_kelly_book
from src.markets.logistic import walk_forward_probabilities
from src.markets.score import (
    brier_score,
    calibration_bins,
    category_counts,
    log_loss,
    murphy_decomposition,
    paired_bootstrap_difference,
)
from src.markets.timing import parse_time


def run_market_study(records: list[dict[str, Any]], config: MarketStudyConfig) -> dict[str, Any]:
    usable = [row for row in records if _complete(row)]
    post, gray = _split(usable, config)
    market_probs = np.array([float(row["yes_price"]) for row in post], dtype=float)
    outcomes = np.array([int(row["outcome"]) for row in post], dtype=float)
    half = np.full(outcomes.shape, 0.5)
    market_vs_half = paired_bootstrap_difference(
        market_probs, half, outcomes, config.bootstrap_draws, config.bootstrap_seed
    )
    scored = walk_forward_probabilities(
        [dict(row) for row in usable],
        alpha=config.logistic_alpha,
        min_train=config.min_train,
        base_trust=config.base_trust,
        confidence=config.confidence,
    )
    post_ids = {str(row["id"]) for row in post}
    model_rows = [row for row in scored if str(row["id"]) in post_ids]
    model_block = _model_block(model_rows, config)
    kelly_model = _kelly(model_rows, "shrunk_probability", config)
    kelly_half = _kelly(
        [{**row, "belief": 0.5} for row in model_rows],
        "belief",
        config,
    )
    return {
        "protocol": {
            "horizon_hours": config.horizon_hours,
            "max_price_age_hours": config.max_price_age_hours,
            "price_band": [config.min_yes_price, config.max_yes_price],
            "min_volume": config.min_volume,
            "max_spread": config.max_spread,
            "assumed_half_spread": config.assumed_half_spread,
            "kalshi_taker_multiplier": config.kalshi_taker_multiplier,
            "min_edge": config.min_edge,
            "kelly_fraction": config.kelly_fraction,
            "base_trust": config.base_trust,
            "confidence": config.confidence,
            "max_position_pct": config.max_position_pct,
            "logistic_alpha": config.logistic_alpha,
            "min_train": config.min_train,
            "reliable_knowledge_cutoff": config.reliable_knowledge_cutoff.isoformat(),
            "training_data_cutoff": config.training_data_cutoff.isoformat(),
            "model_id": config.model_id,
            "price_rule": "last quote at or before resolution minus horizon, and not older than max_price_age_hours",
            "llm": "not called; ANTHROPIC_API_KEY was not set and no forecast cache was supplied",
        },
        "dataset": {
            "n": len(usable),
            "n_after_training_cutoff": len(post),
            "n_inside_training_window": len(gray),
            "sources": category_counts([str(row["source"]) for row in post]),
            "categories": category_counts([str(row["category"]) for row in post]),
            "resolution_start": _span(post, True),
            "resolution_end": _span(post, False),
            "fetched_resolution_start": _span(usable, True),
            "fetched_resolution_end": _span(usable, False),
        },
        "market_vs_coin": {
            "n": len(post),
            "market_brier": brier_score(market_probs, outcomes),
            "coin_brier": brier_score(half, outcomes),
            "market_log_loss": log_loss(market_probs, outcomes),
            "coin_log_loss": log_loss(half, outcomes),
            "brier_difference_market_minus_coin": market_vs_half,
            "market_calibration": calibration_bins(market_probs, outcomes),
            "market_decomposition": murphy_decomposition(market_probs, outcomes),
            "coin_decomposition": murphy_decomposition(half, outcomes),
        },
        "logistic": model_block,
        "kelly": {
            "note": "Trades use the shrunk probability, the ask or the no-side ask, the taker fee, and the bot's min edge, quarter Kelly, and 5 percent position cap. The coin-flip book uses the same quotes and rules with probability 0.5. Trusting the market means not trading.",
            "logistic_shrunk": kelly_model,
            "coin_flip": kelly_half,
            "trust_market_final_bankroll": 1.0,
        },
        "curves": {
            "market_probabilities": market_probs.tolist(),
            "outcomes": outcomes.tolist(),
            "logistic_probabilities": [float(row["model_probability"]) for row in model_rows],
            "logistic_outcomes": [int(row["outcome"]) for row in model_rows],
            "kelly_logistic": kelly_model["equity"],
            "kelly_coin": kelly_half["equity"],
        },
    }


def _model_block(rows: list[dict[str, Any]], config: MarketStudyConfig) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    probs = np.array([float(row["model_probability"]) for row in rows], dtype=float)
    shrunk = np.array([float(row["shrunk_probability"]) for row in rows], dtype=float)
    market = np.array([float(row["yes_price"]) for row in rows], dtype=float)
    outcomes = np.array([int(row["outcome"]) for row in rows], dtype=float)
    return {
        "n": len(rows),
        "categories": category_counts([str(row["category"]) for row in rows]),
        "sources": category_counts([str(row["source"]) for row in rows]),
        "brier": brier_score(probs, outcomes),
        "market_brier": brier_score(market, outcomes),
        "shrunk_brier": brier_score(shrunk, outcomes),
        "log_loss": log_loss(probs, outcomes),
        "market_log_loss": log_loss(market, outcomes),
        "brier_difference_model_minus_market": paired_bootstrap_difference(
            probs, market, outcomes, config.bootstrap_draws, config.bootstrap_seed
        ),
        "calibration": calibration_bins(probs, outcomes),
        "market_calibration": calibration_bins(market, outcomes),
        "decomposition": murphy_decomposition(probs, outcomes),
        "mean_trust": float(np.mean([float(row["trust_weight"]) for row in rows])),
    }


def _kelly(rows: list[dict[str, Any]], key: str, config: MarketStudyConfig) -> dict[str, Any]:
    if not rows:
        return {
            "final_bankroll": 1.0,
            "total_return": 0.0,
            "max_drawdown": 0.0,
            "n_trades": 0,
            "n_wins": 0,
            "hit_rate": 0.0,
            "equity": [1.0],
        }
    result = simulate_kelly_book(
        [float(row[key]) for row in rows],
        [int(row["outcome"]) for row in rows],
        [float(row["yes_bid"]) for row in rows],
        [float(row["yes_ask"]) for row in rows],
        [float(row["fee_multiplier"]) for row in rows],
        kelly_fraction=config.kelly_fraction,
        min_edge=config.min_edge,
        max_position_pct=config.max_position_pct,
    )
    equity = result.pop("equity")
    result["equity"] = equity
    return result


def _complete(row: dict[str, Any]) -> bool:
    needed = (
        "id",
        "yes_price",
        "yes_bid",
        "yes_ask",
        "outcome",
        "resolution_time",
        "forecast_time",
        "category",
        "source",
        "volume",
        "fee_multiplier",
    )
    return all(key in row for key in needed)


def _split(
    rows: list[dict[str, Any]], config: MarketStudyConfig
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    post: list[dict[str, Any]] = []
    gray: list[dict[str, Any]] = []
    for row in rows:
        stamp = parse_time(row["resolution_time"])
        if stamp is None:
            continue
        day = stamp.date()
        if day >= config.training_data_cutoff:
            post.append(row)
        elif day >= config.reliable_knowledge_cutoff:
            gray.append(row)
    return post, gray


def _span(rows: list[dict[str, Any]], first: bool) -> str | None:
    stamps = [parse_time(row["resolution_time"]) for row in rows]
    valid = [stamp for stamp in stamps if stamp is not None]
    if not valid:
        return None
    chosen = min(valid) if first else max(valid)
    return chosen.date().isoformat()
