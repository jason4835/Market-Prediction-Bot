from __future__ import annotations

import math

import numpy as np
import pytest

from src.evaluation.backtest import simulate, simulate_next_open
from src.evaluation.metrics import performance
from src.evaluation.signals import tvtrend_weights
from src.evaluation.stats import (
    apply_stationary,
    bootstrap_books,
    column_sharpe,
    cscv_pbo,
    deflated_sharpe_report,
    expected_max_sharpe,
    long_run_variance,
    newey_west_lags,
    norm_cdf,
    norm_ppf,
    ols_hac,
    path_metrics,
    probabilistic_sharpe,
    selection_threshold,
    spa_test,
)


def test_normal_quantile_matches_known_values() -> None:
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-8)
    assert norm_ppf(0.99) == pytest.approx(2.3263478740408408, abs=1e-8)
    assert norm_ppf(0.01) == pytest.approx(-2.3263478740408408, abs=1e-8)
    assert norm_cdf(norm_ppf(0.975)) == pytest.approx(0.975, abs=1e-8)


def test_deflated_sharpe_matches_bailey_lopez_de_prado_example() -> None:
    sr = 2.5 / math.sqrt(250.0)
    hurdle = selection_threshold(0.5 / 250.0, 100)
    dsr = probabilistic_sharpe(sr, hurdle, 1250, -3.0, 10.0)
    assert hurdle == pytest.approx(0.1132, abs=5e-4)
    assert dsr == pytest.approx(0.9004, abs=1e-3)
    fewer = probabilistic_sharpe(sr, selection_threshold(0.5 / 250.0, 46), 1250, -3.0, 10.0)
    assert fewer == pytest.approx(0.9505, abs=1e-3)
    normal = probabilistic_sharpe(sr, selection_threshold(0.5 / 250.0, 88), 1250, 0.0, 3.0)
    assert normal == pytest.approx(0.9505, abs=2e-3)


def test_probabilistic_sharpe_at_zero_and_without_selection() -> None:
    assert probabilistic_sharpe(0.0, 0.0, 100, -1.0, 6.0) == pytest.approx(0.5)
    assert selection_threshold(0.25, 1) == 0.0
    report = deflated_sharpe_report(np.array([0.01, -0.02, 0.015, 0.005]), np.zeros((4, 1)), 1)
    assert report["sr0"] == 0.0
    assert report["dsr"] == pytest.approx(report["psr_vs_zero"])


def test_expected_maximum_tracks_simulated_normal_maxima() -> None:
    analytic = expected_max_sharpe(0.0, 1.0, 100)
    draws = np.random.default_rng(0).normal(size=(100_000, 100))
    assert analytic == pytest.approx(float(draws.max(axis=1).mean()), abs=0.05)
    assert analytic > expected_max_sharpe(0.0, 1.0, 10)


def test_cscv_pbo_on_known_rankings() -> None:
    flip = np.array(
        [
            [0.03, -0.02],
            [0.01, -0.04],
            [-0.02, 0.03],
            [-0.04, 0.01],
        ]
    )
    flipped = cscv_pbo(flip, 2)
    assert flipped["pbo"] == pytest.approx(1.0)
    assert flipped["combinations"] == pytest.approx(2.0)
    dominant = np.array(
        [
            [0.03, -0.01],
            [0.02, -0.02],
            [0.04, 0.00],
            [0.01, -0.01],
        ]
    )
    assert cscv_pbo(dominant, 2)["pbo"] == pytest.approx(0.0)
    tied = np.column_stack([flip[:, 0], flip[:, 0]])
    same = cscv_pbo(tied, 2)
    assert same["pbo"] == pytest.approx(0.0)
    assert same["mean_logit"] == pytest.approx(0.0, abs=1e-9)


def test_cscv_block_sharpe_matches_concatenation() -> None:
    data = np.random.default_rng(1).normal(0.0004, 0.01, size=(48, 3))
    direct = column_sharpe(data)
    report = cscv_pbo(data, 4)
    assert report["combinations"] == pytest.approx(math.comb(4, 2))
    assert direct.shape == (3,)
    winner = cscv_pbo(np.column_stack([data[:, 0] + 0.01, data[:, 1], data[:, 2]]), 4)
    assert 0.0 <= winner["pbo"] <= 1.0


def test_long_run_variance_reduces_to_the_second_moment() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert long_run_variance(values, 1.0)[0] == pytest.approx(1.25)
    series = np.random.default_rng(2).normal(size=40)
    direct = _direct_lrv(series, 5.0)
    assert long_run_variance(series, 5.0)[0] == pytest.approx(direct, rel=1e-8)


def _direct_lrv(values: np.ndarray, block: float) -> float:
    demeaned = values - values.mean()
    n_obs = demeaned.size
    rho = 1.0 - 1.0 / block
    total = float(np.dot(demeaned, demeaned) / n_obs)
    for lag in range(1, n_obs):
        weight = (1.0 - lag / n_obs) * rho**lag + (lag / n_obs) * rho ** (n_obs - lag)
        gamma = float(np.dot(demeaned[lag:], demeaned[:-lag]) / n_obs)
        total += 2.0 * weight * gamma
    return total


def test_stationary_indices_follow_the_jump_rule() -> None:
    starts = np.array([2, 0])
    jumps = np.array([[False, False, True], [True, False, False]])
    fresh = np.array([[0, 0, 1], [3, 0, 0]])
    indices = apply_stationary(starts, jumps, fresh)
    assert indices[0].tolist() == [2, 3, 0, 1]
    assert indices[1].tolist() == [0, 3, 0, 1]


def test_bootstrap_interval_collapses_for_a_constant_and_a_paired_copy() -> None:
    returns = np.full(80, 0.001)
    rates = np.zeros(80)
    books = bootstrap_books({"rule": (returns, rates), "qqq": (returns, rates)}, "qqq", 5, 30, 0)
    cagr = books["books"]["rule"]["cagr"]
    assert cagr["low"] == pytest.approx(cagr["point"])
    assert cagr["high"] == pytest.approx(cagr["point"])
    contrast = books["sharpe_minus_benchmark"]["rule"]
    assert contrast["point"] == pytest.approx(0.0)
    assert contrast["low"] == pytest.approx(0.0)
    assert contrast["high"] == pytest.approx(0.0)


def test_path_metrics_match_the_reported_performance() -> None:
    returns = np.array([0.01, -0.02, 0.015, 0.0, -0.005, 0.012])
    rates = np.array([0.0001, 0.0001, 0.0002, 0.0001, 0.0001, 0.0002])
    official = performance(returns, rates)
    sharpe, cagr, drawdown = path_metrics(returns, rates)
    assert sharpe[0] == pytest.approx(official["excess_sharpe"])
    assert cagr[0] == pytest.approx(official["cagr"])
    assert drawdown[0] == pytest.approx(official["max_drawdown"])


def test_spa_rejects_a_real_edge_and_ignores_a_loss() -> None:
    zeros = spa_test(np.zeros((50, 3)), 4, 40, 0)
    assert zeros["statistic"] == pytest.approx(0.0)
    assert zeros["p_consistent"] == pytest.approx(1.0)
    assert zeros["p_upper"] == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    dominated = rng.normal(0.02, 0.01, size=(400, 1))
    noise = rng.normal(-0.005, 0.01, size=(400, 3))
    superior = spa_test(np.column_stack([dominated, noise]), 10, 200, 4)
    assert superior["p_consistent"] < 0.05
    assert superior["p_upper"] < 0.05
    inferior = spa_test(rng.normal(-0.01, 0.005, size=(300, 4)), 8, 100, 5)
    assert inferior["statistic"] == pytest.approx(0.0)
    assert inferior["p_consistent"] == pytest.approx(1.0)
    assert inferior["p_upper"] == pytest.approx(1.0)


def test_ols_hac_coefficients_and_lag_zero_variance() -> None:
    design = np.column_stack([np.ones(5), np.arange(5, dtype=float)])
    target = 2.0 + 3.0 * design[:, 1]
    fit = ols_hac(target, design, 0)
    assert fit["beta"] == pytest.approx([2.0, 3.0])
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["se"] == pytest.approx([0.0, 0.0])
    x = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = np.array([1.0, 1.0, 2.0])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    scores = x * resid[:, None]
    meat = scores.T @ scores
    inv = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.diag(inv @ meat @ inv))
    checked = ols_hac(y, x, 0)
    assert checked["beta"] == pytest.approx(beta)
    assert checked["se"] == pytest.approx(se)
    lagged = ols_hac(y, x, 1)
    cross = scores[1:].T @ scores[:-1]
    meat_lag = meat + 0.5 * (cross + cross.T)
    se_lag = np.sqrt(np.diag(inv @ meat_lag @ inv))
    assert lagged["se"] == pytest.approx(se_lag)
    assert newey_west_lags(2745) == 8


def test_next_open_keeps_the_gap_with_the_old_weight() -> None:
    import datetime as dt

    days = [dt.date(2020, 1, 6), dt.date(2020, 1, 7), dt.date(2020, 1, 8)]
    gap = np.zeros((3, 1))
    intra = np.zeros((3, 1))
    gap[2, 0] = 0.05
    intra[1, 0] = 0.10
    intra[2, 0] = -0.02
    targets = np.zeros((3, 1))
    targets[0, 0] = 1.0
    targets[1, 0] = 0.0
    mask = np.array([False, True, False])
    rf = np.zeros(3)
    path = simulate_next_open(days, gap, intra, rf, targets, mask, 1, 2, 0.0, 0.0)
    assert path.daily_returns == pytest.approx([0.10, 0.05])
    assert path.weight_used[:, 0] == pytest.approx([1.0, 0.0])
    costly = simulate_next_open(days, gap, intra, rf, targets, mask, 1, 2, 0.01, 0.0)
    assert costly.daily_returns[0] == pytest.approx(0.089)
    assert costly.daily_returns[1] == pytest.approx(0.0395)


def test_next_open_matches_next_close_when_there_is_no_gap_and_no_rebalance() -> None:
    import datetime as dt

    count = 12
    days = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(count)]
    returns = np.full((count, 1), 0.01)
    gap = np.zeros((count, 1))
    intra = returns.copy()
    targets = np.zeros((count, 1))
    targets[4, 0] = 1.0
    mask = np.zeros(count, dtype=bool)
    rf = np.zeros(count)
    close_fill = simulate(days, returns, rf, targets, mask, 5, 10, 0.0, 0.0)
    open_fill = simulate_next_open(days, gap, intra, rf, targets, mask, 5, 10, 0.0, 0.0)
    assert open_fill.daily_returns == pytest.approx(close_fill.daily_returns)


def test_missing_bond_sleeve_uses_the_proxy_column() -> None:
    count = 40
    prices = np.ones((count, 3)) * 80.0
    prices[:, 0] = np.linspace(80.0, 140.0, count)
    prices[:, 1] = np.nan
    prices[:, 2] = 50.0
    returns = np.zeros((count, 3))
    returns[::2, 0] = 0.04
    returns[1::2, 0] = -0.03
    point = 30
    cash_sleeve = tvtrend_weights(prices, returns, point, 0, 1, 5, 5, 0.01, 1.0, True, 2)
    assert cash_sleeve[0] < 1.0
    assert cash_sleeve[1] == pytest.approx(0.0)
    assert cash_sleeve[2] == pytest.approx(1.0 - cash_sleeve[0])
    listed = prices.copy()
    listed[:, 1] = 40.0
    primary = tvtrend_weights(listed, returns, point, 0, 1, 5, 5, 0.01, 1.0, True, 2)
    assert primary[1] == pytest.approx(1.0 - primary[0])
    assert primary[2] == pytest.approx(0.0)
    unchanged = tvtrend_weights(listed, returns, point, 0, 1, 5, 5, 0.01, 1.0, True)
    assert unchanged[2] == pytest.approx(0.0)
    assert unchanged[1] == pytest.approx(primary[1])
