from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from src.markets.kelly import simulate_kelly_book, taker_fee
from src.markets.logistic import walk_forward_probabilities
from src.markets.score import brier_score, log_loss, paired_bootstrap_difference
from src.markets.timing import parse_time, price_asof, published_before
from src.paper_trading.performance_metrics import pnl_mean_over_std


def test_articles_without_a_timestamp_or_from_the_future_are_dropped() -> None:
    forecast = dt.datetime(2026, 6, 1, 12, tzinfo=dt.UTC)
    items = [
        {"title": "early", "published": "2026-05-31T00:00:00Z"},
        {"title": "same", "published": "2026-06-01T12:00:00Z"},
        {"title": "later", "published": "2026-06-01T12:00:01Z"},
        {"title": "undated"},
    ]
    kept = [item["title"] for item in published_before(items, forecast)]
    assert kept == ["early", "same"]


def test_price_asof_ignores_prints_after_the_forecast_and_stale_prints() -> None:
    forecast = dt.datetime(2026, 6, 2, tzinfo=dt.UTC)
    points = [
        {"t": "2026-05-01T00:00:00Z", "price": 0.1},
        {"t": "2026-06-01T00:00:00Z", "price": 0.4},
        {"t": "2026-06-03T00:00:00Z", "price": 0.9},
    ]
    chosen = price_asof(points, forecast, dt.timedelta(hours=48))
    assert chosen is not None
    assert chosen["price"] == 0.4
    shifted = [dict(point) for point in points]
    shifted[-1]["price"] = 0.01
    again = price_asof(shifted, forecast, dt.timedelta(hours=48))
    assert again is not None
    assert again["price"] == 0.4


def test_brier_and_log_loss_match_hand_values() -> None:
    assert brier_score(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(0.0)
    assert brier_score(np.array([0.0, 1.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert log_loss(np.array([0.5]), np.array([1.0])) == pytest.approx(-np.log(0.5))


def test_bootstrap_difference_is_zero_when_the_forecasts_match() -> None:
    probs = np.array([0.2, 0.8, 0.4, 0.6])
    outcomes = np.array([0.0, 1.0, 0.0, 1.0])
    result = paired_bootstrap_difference(probs, probs, outcomes, draws=200, seed=1)
    assert result["difference"] == pytest.approx(0.0)
    assert result["low"] <= 0.0 <= result["high"]


def test_kalshi_taker_fee_matches_the_published_schedule() -> None:
    assert taker_fee(100, 0.5, 0.07) == pytest.approx(1.75)
    assert taker_fee(100, 0.1, 0.07) == pytest.approx(0.63)


def test_kelly_book_skips_a_quote_inside_the_edge_gate_and_pays_the_fee() -> None:
    flat = simulate_kelly_book(
        [0.5],
        [1],
        [0.48],
        [0.52],
        [0.07],
        kelly_fraction=0.25,
        min_edge=0.04,
        max_position_pct=0.05,
    )
    assert flat["n_trades"] == 0
    assert flat["final_bankroll"] == pytest.approx(1.0)
    free = simulate_kelly_book(
        [0.9],
        [1],
        [0.4],
        [0.42],
        [0.0],
        kelly_fraction=0.25,
        min_edge=0.04,
        max_position_pct=1.0,
    )
    paid = simulate_kelly_book(
        [0.9],
        [1],
        [0.4],
        [0.42],
        [0.07],
        kelly_fraction=0.25,
        min_edge=0.04,
        max_position_pct=1.0,
    )
    assert free["n_trades"] == 1
    assert paid["n_trades"] == 1
    assert free["final_bankroll"] > paid["final_bankroll"] > 1.0


def test_no_side_bet_is_sized_with_the_no_probability() -> None:
    book = simulate_kelly_book(
        [0.30],
        [0],
        [0.40],
        [0.55],
        [0.0],
        kelly_fraction=0.25,
        min_edge=0.04,
        max_position_pct=1.0,
    )
    assert book["n_trades"] == 1
    assert book["n_wins"] == 1
    assert book["final_bankroll"] == pytest.approx(1.0 + 0.0625 * (1.0 / 0.6 - 1.0))


def test_unresolved_bet_does_not_resize_the_next_stake() -> None:
    kwargs = {
        "kelly_fraction": 1.0,
        "min_edge": 0.04,
        "max_position_pct": 1.0,
    }
    immediate = simulate_kelly_book(
        [0.9, 0.9],
        [1, 1],
        [0.39, 0.39],
        [0.40, 0.40],
        [0.0, 0.0],
        forecast_times=[1, 2],
        resolution_times=[1, 3],
        **kwargs,
    )
    reserved = simulate_kelly_book(
        [0.9, 0.9],
        [1, 1],
        [0.39, 0.39],
        [0.40, 0.40],
        [0.0, 0.0],
        forecast_times=[1, 2],
        resolution_times=[4, 5],
        **kwargs,
    )
    assert immediate["n_trades"] == 2
    assert reserved["n_trades"] == 2
    assert reserved["final_bankroll"] < immediate["final_bankroll"]


def test_walk_forward_probability_does_not_use_the_contract_being_scored() -> None:
    start = dt.datetime(2026, 3, 1, tzinfo=dt.UTC)
    rows = []
    for index in range(55):
        price = 0.2 + (index % 6) * 0.1
        rows.append(
            {
                "id": str(index),
                "category": "macro" if index % 2 == 0 else "sports",
                "yes_price": price,
                "volume": 1000 + index,
                "outcome": 1 if price >= 0.5 else 0,
                "forecast_time": (start + dt.timedelta(days=index)).isoformat(),
                "resolution_time": (start + dt.timedelta(days=index, hours=12)).isoformat(),
            }
        )
    original = walk_forward_probabilities(
        rows, alpha=1.0, min_train=20, base_trust=0.35, confidence=0.5
    )
    changed = [dict(row) for row in rows]
    changed[-1]["outcome"] = 1 - int(changed[-1]["outcome"])
    mutated = walk_forward_probabilities(
        changed, alpha=1.0, min_train=20, base_trust=0.35, confidence=0.5
    )
    assert [row["model_probability"] for row in original] == pytest.approx(
        [row["model_probability"] for row in mutated]
    )
    assert all(0.0 < float(row["model_probability"]) < 1.0 for row in original)


def test_pnl_mean_over_std_is_not_annualized() -> None:
    assert pnl_mean_over_std([1.0, 3.0]) == pytest.approx(2.0 / np.std([1.0, 3.0], ddof=1))


def test_rfc822_dates_respect_the_forecast_clock() -> None:
    forecast = dt.datetime(2026, 2, 6, 12, tzinfo=dt.UTC)
    items = [
        {"title": "before", "published": "Fri, 06 Feb 2026 08:00:00 GMT"},
        {"title": "after", "published": "Fri, 06 Feb 2026 18:00:00 GMT"},
    ]
    kept = [item["title"] for item in published_before(items, forecast)]
    assert kept == ["before"]


def test_cached_contracts_use_a_price_from_before_the_forecast() -> None:
    from pathlib import Path

    path = Path("data/markets/resolved.json")
    if not path.exists():
        pytest.skip("resolved contract cache is not present")
    import json

    rows = json.loads(path.read_text(encoding="utf-8"))
    assert rows
    for row in rows:
        price_time = parse_time(row["price_time"])
        forecast = parse_time(row["forecast_time"])
        resolution = parse_time(row["resolution_time"])
        assert price_time is not None and forecast is not None and resolution is not None
        assert price_time <= forecast < resolution
        assert 0.05 <= float(row["yes_price"]) <= 0.95
