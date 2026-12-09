from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from src.markets.balance import (
    addition_counts,
    balance_additions,
    study_category,
    ticker_day,
)
from src.markets.consistency import (
    extremized_probability,
    mean_probability,
    median_probability,
    pearson,
    sample_spread,
)
from src.markets.inference import (
    cluster_bootstrap_brier_difference,
    cluster_labels,
    diebold_mariano,
    norm_ppf,
    power_report,
    sample_size_for_mean_difference,
)
from src.markets.leakage import (
    audit_cached_articles,
    question_leak_match,
    split_by_forecast_time,
)
from src.markets.pool import walk_forward_logit_pool
from src.markets.prompts import matched_instructions, render_study_prompt
from src.markets.report import build_forecast_study
from src.markets.score import brier_score


def test_cluster_bootstrap_is_zero_for_identical_forecasts() -> None:
    probs = np.array([0.2, 0.8, 0.4, 0.6])
    outcomes = np.array([0.0, 1.0, 0.0, 1.0])
    clusters = cluster_labels(
        [
            ("2026-03-01", "sports"),
            ("2026-03-01", "sports"),
            ("2026-03-02", "macro"),
            ("2026-03-03", "macro"),
        ]
    )
    result = cluster_bootstrap_brier_difference(probs, probs, outcomes, clusters, draws=300, seed=2)
    assert result["difference"] == pytest.approx(0.0)
    assert result["low"] <= 0.0 <= result["high"]
    assert result["clusters"] == pytest.approx(3.0)


def test_cluster_interval_covers_a_constant_loss_gap() -> None:
    left = np.array([0.8, 0.8, 0.2, 0.2])
    right = np.array([0.2, 0.2, 0.8, 0.8])
    outcomes = np.array([1.0, 1.0, 0.0, 0.0])
    clusters = np.array([0, 0, 1, 1])
    result = cluster_bootstrap_brier_difference(left, right, outcomes, clusters, draws=400, seed=3)
    assert result["difference"] < 0.0
    assert result["low"] <= result["difference"] <= result["high"]


def test_diebold_mariano_is_zero_when_losses_match() -> None:
    probs = np.array([0.3, 0.7, 0.4, 0.6])
    outcomes = np.array([0.0, 1.0, 1.0, 0.0])
    result = diebold_mariano(probs, probs, outcomes, clusters=np.array([0, 0, 1, 1]))
    assert result["mean_loss_difference"] == pytest.approx(0.0)
    assert result["statistic_iid"] == pytest.approx(0.0)
    assert result["p_value_iid"] == pytest.approx(1.0)
    assert result["statistic_cluster"] == pytest.approx(0.0)


def test_diebold_mariano_detects_a_constant_edge() -> None:
    outcomes = np.array([1.0, 0.0, 1.0, 0.0])
    better = np.array([0.9, 0.1, 0.9, 0.1])
    worse = np.array([0.4, 0.6, 0.4, 0.6])
    result = diebold_mariano(better, worse, outcomes, clusters=np.arange(4))
    assert result["mean_loss_difference"] < 0.0
    assert result["statistic_iid"] < 0.0
    assert 0.0 <= result["p_value_iid"] <= 1.0


def test_power_formula_matches_the_normal_quantile() -> None:
    sigma = 0.1
    delta = 0.01
    z = norm_ppf(0.975) + norm_ppf(0.8)
    expected = int(np.ceil((z * sigma / delta) ** 2))
    assert sample_size_for_mean_difference(sigma, delta) == expected
    assert norm_ppf(0.975) == pytest.approx(1.95996398454, abs=1e-6)
    differential = np.array([0.02, -0.01, 0.0, 0.01, -0.02, 0.03, -0.01, 0.0])
    report = power_report(differential, np.arange(differential.size), deltas=(0.01,))
    assert report["targets"][0]["n_iid"] == sample_size_for_mean_difference(
        report["sigma_loss_difference"], 0.01
    )
    assert report["targets"][0]["n_cluster"] > 0


def test_singleton_clusters_match_the_iid_standard_error() -> None:
    outcomes = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    left = np.array([0.7, 0.2, 0.6, 0.4, 0.8, 0.3])
    right = np.array([0.4, 0.4, 0.4, 0.4, 0.4, 0.4])
    result = diebold_mariano(left, right, outcomes, clusters=np.arange(6))
    assert result["se_cluster"] == pytest.approx(result["se_iid"])


def test_future_and_undated_articles_are_counted_separately() -> None:
    forecast = dt.datetime(2026, 6, 1, 12, tzinfo=dt.UTC)
    split = split_by_forecast_time(
        [
            {"title": "early", "published": "2026-05-31T00:00:00Z"},
            {"title": "same", "published": "Mon, 01 Jun 2026 12:00:00 GMT"},
            {"title": "later", "published": "2026-06-01T12:00:01Z"},
            {"title": "undated"},
        ],
        forecast,
    )
    assert [item["title"] for item in split["kept"]] == ["early", "same"]
    assert len(split["future"]) == 1
    assert len(split["missing"]) == 1


def test_question_text_flags_an_asserted_outcome_only() -> None:
    assert question_leak_match("Will the high in Chicago be above 70?") is None
    assert question_leak_match("This contract resolved YES after the storm.") is not None
    cached = audit_cached_articles(
        {
            "a": {
                "forecast_time": "2026-06-01T12:00:00Z",
                "articles": [
                    {"title": "ok", "published": "2026-06-01T11:00:00Z", "status": "kept"},
                    {"title": "late", "published": "2026-06-01T13:00:00Z", "status": "kept"},
                    {"title": "drop", "published": "2026-06-02T00:00:00Z", "status": "after"},
                    {"title": "none", "published": "", "status": "missing"},
                ],
            }
        },
        {},
    )
    assert cached["articles_kept"] == 2
    assert cached["articles_dropped_after_forecast"] == 1
    assert cached["articles_dropped_missing_timestamp"] == 1
    assert cached["kept_articles_failing_time_check"] == 1
    assert cached["violation_ids"] == ["a"]


def test_extremized_mean_moves_away_from_one_half() -> None:
    samples = [0.7, 0.8, 0.6]
    assert median_probability(samples) == pytest.approx(0.7)
    assert mean_probability(samples) == pytest.approx(0.7)
    assert extremized_probability(samples) > mean_probability(samples)
    assert extremized_probability([0.4, 0.4, 0.4]) == pytest.approx(0.4, abs=1e-6)
    assert sample_spread([0.4, 0.4]) == pytest.approx(0.0)
    assert pearson(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)


def test_matched_prompt_hides_the_price_only_when_asked() -> None:
    instructions = matched_instructions()
    blind = render_study_prompt(
        question="Will it rain on Friday?",
        brief="summary: none",
        price=None,
        instructions=instructions,
    )
    shown = render_study_prompt(
        question="Will it rain on Friday?",
        brief="summary: none",
        price=0.42,
        instructions=instructions,
    )
    assert "CURRENT MARKET YES PRICE: withheld" in blind
    assert "0.4200" not in blind
    assert "CURRENT MARKET YES PRICE: 0.4200" in shown
    assert (
        blind.replace("CURRENT MARKET YES PRICE: withheld", "CURRENT MARKET YES PRICE: 0.4200")
        == shown
    )


def test_logit_pool_does_not_train_on_the_row_being_scored() -> None:
    start = dt.datetime(2026, 3, 1, tzinfo=dt.UTC)
    rows = []
    for index in range(50):
        outcome = index % 2
        rows.append(
            {
                "id": str(index),
                "yes_price": 0.55,
                "claude_probability": 0.85 if outcome == 1 else 0.15,
                "outcome": outcome,
                "forecast_time": (start + dt.timedelta(days=index)).isoformat(),
                "resolution_time": (start + dt.timedelta(days=index, hours=12)).isoformat(),
            }
        )
    original = walk_forward_logit_pool(
        rows, probability_key="claude_probability", alpha=0.1, min_train=20
    )
    changed = [dict(row) for row in rows]
    changed[-1]["outcome"] = 1 - int(changed[-1]["outcome"])
    mutated = walk_forward_logit_pool(
        changed, probability_key="claude_probability", alpha=0.1, min_train=20
    )
    assert [row["pool_probability"] for row in original] == pytest.approx(
        [row["pool_probability"] for row in mutated]
    )
    high = next(row for row in original if float(row["claude_probability"]) > 0.5)
    low = next(row for row in original if float(row["claude_probability"]) < 0.5)
    assert high["pool_probability"] > low["pool_probability"]
    assert brier_score(
        np.array([float(row["pool_probability"]) for row in original]),
        np.array([int(row["outcome"]) for row in original]),
    ) < brier_score(
        np.array([float(row["yes_price"]) for row in original]),
        np.array([int(row["outcome"]) for row in original]),
    )


def test_series_labels_and_balance_keep_a_category_under_the_cap() -> None:
    assert ticker_day("KXHIGHNY-26OCT02-B81.5") == dt.date(2026, 10, 2)
    assert ticker_day("KXBTCD-26DEC0815-T38599.99") == dt.date(2026, 12, 8)
    assert study_category("Pittsburgh wins", "KXNFLGAME-26OCT01PITCLE-PIT") == "sports"
    assert (
        study_category("Will the maximum temperature be >73?", "KXHIGHNY-26DEC07-T73") == "weather"
    )
    existing = [{"id": "w", "category": "weather", "resolution_time": "2026-03-01"}]
    candidates = []
    for index in range(30):
        candidates.append(
            {
                "id": f"s{index}",
                "category": "sports",
                "resolution_time": f"2026-04-{(index % 28) + 1:02d}",
            }
        )
        candidates.append(
            {
                "id": f"p{index}",
                "category": "politics",
                "resolution_time": f"2026-05-{(index % 28) + 1:02d}",
            }
        )
    balanced = balance_additions(existing, candidates, target=9, max_share=0.5)
    counts: dict[str, int] = {}
    for row in balanced:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    assert max(counts.values()) / len(balanced) <= 0.5 + 1e-9
    assert "w" in {row["id"] for row in balanced}
    assert len(balanced) == 9
    wanted = addition_counts(
        {"weather": 10}, {"sports": 5, "politics": 5}, target=30, max_share=0.5
    )
    assert wanted["sports"] == 5
    assert wanted["politics"] == 5


def test_forecast_study_scores_only_contracts_present_in_every_arm() -> None:
    rows = []
    start = dt.datetime(2026, 4, 1, tzinfo=dt.UTC)
    forecasts = []
    arms: dict[str, dict[str, dict[str, float]]] = {
        name: {}
        for name in (
            "shown_news",
            "blind_news",
            "shown_none",
            "blind_none",
            "blind_base_rate",
        )
    }
    samples: dict[str, dict[str, object]] = {}
    for index in range(6):
        market_id = str(index)
        outcome = index % 2
        rows.append(
            {
                "id": market_id,
                "question": f"Question {index}",
                "source": "kalshi",
                "category": "macro" if index % 2 == 0 else "sports",
                "yes_price": 0.4,
                "outcome": outcome,
                "forecast_time": (start + dt.timedelta(days=index)).isoformat(),
                "resolution_time": (start + dt.timedelta(days=index, hours=20)).isoformat(),
            }
        )
        forecasts.append(
            {"id": market_id, "probability": 0.6, "input_tokens": 10, "output_tokens": 5}
        )
        for name in arms:
            arms[name][market_id] = {"probability": 0.7 if outcome else 0.3}
        if index < 5:
            samples[market_id] = {
                "samples": [{"probability": 0.2 + 0.1 * draw} for draw in range(3)]
            }
    study = build_forecast_study(
        rows,
        forecasts,
        {
            "arms": {**arms, "blind_news_k": samples},
            "consistency_k": 3,
            "input_tokens": 30,
            "output_tokens": 12,
            "api_calls": 3,
            "estimated_usd": 0.01,
        },
        {"articles": {}},
        draws=50,
        seed=1,
        alpha=0.1,
        min_train=3,
        input_usd_per_million=3.0,
        output_usd_per_million=15.0,
    )
    assert study["common"]["n"] == 6
    assert study["arms"]["blind_news"]["n"] == 6
    assert study["arms"]["blind_news"]["brier"] < study["arms"]["blind_news"]["market_brier"]
    assert study["consistency"]["n"] == 5
    assert study["leakage"]["questions_flagged"] == 0
    assert "vs_market" in study["arms"]["app_anchor"]
    assert "dm_market" in study["arms"]["shown_news"]
