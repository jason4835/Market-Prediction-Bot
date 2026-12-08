from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.evaluation.metrics import TRADING_DAYS, performance

_EULER = 0.5772156649015329
_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411385e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        raise ValueError("probability is outside (0, 1)")
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        num = (
            (((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q
            + _ACKLAM_C[4]
        ) * q + _ACKLAM_C[5]
        den = (((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1.0
        return num / den
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = (
            (((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q
            + _ACKLAM_C[4]
        ) * q + _ACKLAM_C[5]
        den = (((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q + 1.0
        return -(num / den)
    q = p - 0.5
    r = q * q
    num = (
        (
            (((_ACKLAM_A[0] * r + _ACKLAM_A[1]) * r + _ACKLAM_A[2]) * r + _ACKLAM_A[3]) * r
            + _ACKLAM_A[4]
        )
        * r
        + _ACKLAM_A[5]
    ) * q
    den = (
        (((_ACKLAM_B[0] * r + _ACKLAM_B[1]) * r + _ACKLAM_B[2]) * r + _ACKLAM_B[3]) * r
        + _ACKLAM_B[4]
    ) * r + 1.0
    return num / den


def return_moments(excess: np.ndarray) -> dict[str, float]:
    values = np.asarray(excess, dtype=float)
    values = values[np.isfinite(values)]
    n_obs = int(values.size)
    if n_obs < 3:
        return {"sr": 0.0, "skew": 0.0, "kurtosis": 3.0, "n": float(n_obs)}
    mean = float(values.mean())
    centered = values - mean
    second = float(np.mean(centered**2))
    if second <= 0.0:
        return {"sr": 0.0, "skew": 0.0, "kurtosis": 3.0, "n": float(n_obs)}
    third = float(np.mean(centered**3))
    fourth = float(np.mean(centered**4))
    return {
        "sr": mean / math.sqrt(second),
        "skew": third / (second**1.5),
        "kurtosis": fourth / (second**2),
        "n": float(n_obs),
    }


def probabilistic_sharpe(
    sr: float, benchmark: float, n_obs: int, skew: float, kurtosis: float
) -> float:
    if n_obs < 2:
        return float("nan")
    inside = 1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * sr * sr
    if inside <= 0.0:
        return float("nan")
    z = (sr - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(inside)
    return norm_cdf(z)


def selection_threshold(variance: float, n_trials: int) -> float:
    if n_trials <= 1 or variance <= 0.0:
        return 0.0
    z_one = norm_ppf(1.0 - 1.0 / n_trials)
    z_two = norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(variance) * ((1.0 - _EULER) * z_one + _EULER * z_two)


def expected_max_sharpe(mean: float, variance: float, n_trials: int) -> float:
    return mean + selection_threshold(variance, n_trials)


def deflated_sharpe_report(
    excess: np.ndarray, trial_excess: np.ndarray, n_trials: int, periods: float = TRADING_DAYS
) -> dict[str, float]:
    moments = return_moments(excess)
    trial = np.asarray(trial_excess, dtype=float)
    if trial.ndim == 1:
        trial = trial[:, None]
    sharpes = np.array([return_moments(trial[:, column])["sr"] for column in range(trial.shape[1])])
    variance = float(np.var(sharpes, ddof=1)) if sharpes.size > 1 else 0.0
    hurdle = selection_threshold(variance, n_trials)
    n_obs = int(moments["n"])
    probability = probabilistic_sharpe(
        moments["sr"], hurdle, n_obs, moments["skew"], moments["kurtosis"]
    )
    versus_zero = probabilistic_sharpe(
        moments["sr"], 0.0, n_obs, moments["skew"], moments["kurtosis"]
    )
    scale = math.sqrt(periods)
    return {
        "sr": moments["sr"],
        "sr_annual": moments["sr"] * scale,
        "sr0": hurdle,
        "sr0_annual": hurdle * scale,
        "variance": variance,
        "variance_annual": variance * periods,
        "skew": moments["skew"],
        "kurtosis": moments["kurtosis"],
        "n": float(n_obs),
        "n_trials": float(n_trials),
        "dsr": probability,
        "psr_vs_zero": versus_zero,
    }


def mean_pairwise_correlation(columns: np.ndarray) -> float:
    data = np.asarray(columns, dtype=float)
    if data.ndim != 2 or data.shape[1] < 2:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(data, rowvar=False)
    mask = ~np.eye(corr.shape[0], dtype=bool)
    return float(np.nanmean(corr[mask]))


def column_sharpe(returns: np.ndarray) -> np.ndarray:
    data = np.asarray(returns, dtype=float)
    count = data.shape[0]
    total = data.sum(axis=0)
    squares = np.sum(data**2, axis=0)
    mean = total / count
    if count < 2:
        return np.zeros(data.shape[1], dtype=float)
    variance = (squares - total**2 / count) / (count - 1)
    sharpe = np.zeros(mean.shape, dtype=float)
    np.divide(mean, np.sqrt(variance), out=sharpe, where=variance > 0)
    return sharpe


def cscv_pbo(returns: np.ndarray, n_slices: int) -> dict[str, float]:
    data = np.asarray(returns, dtype=float)
    if data.ndim != 2:
        raise ValueError("CSCV expects a time by strategy matrix")
    n_obs, n_models = data.shape
    slices = _even_slices(n_obs, n_slices)
    if slices < 2:
        return {
            "pbo": float("nan"),
            "slices": float(slices),
            "combinations": 0.0,
            "mean_logit": float("nan"),
            "n_models": float(n_models),
            "n_days": float(n_obs),
        }
    edges = np.linspace(0, n_obs, slices + 1, dtype=int)
    block_sum = []
    block_squares = []
    block_count = []
    for start, stop in zip(edges[:-1], edges[1:]):
        block = data[start:stop]
        block_sum.append(block.sum(axis=0))
        block_squares.append(np.sum(block**2, axis=0))
        block_count.append(int(block.shape[0]))
    half = slices // 2
    worse = 0
    total = 0
    logit_sum = 0.0
    for mask in _half_masks(slices, half):
        is_count = 0
        is_sum = np.zeros(n_models, dtype=float)
        is_squares = np.zeros(n_models, dtype=float)
        oos_count = 0
        oos_sum = np.zeros(n_models, dtype=float)
        oos_squares = np.zeros(n_models, dtype=float)
        for index, chosen in enumerate(mask):
            if chosen:
                is_count += block_count[index]
                is_sum += block_sum[index]
                is_squares += block_squares[index]
            else:
                oos_count += block_count[index]
                oos_sum += block_sum[index]
                oos_squares += block_squares[index]
        is_sharpe = _sharpe_from_sums(is_sum, is_squares, is_count)
        oos_sharpe = _sharpe_from_sums(oos_sum, oos_squares, oos_count)
        winner = int(np.argmax(is_sharpe))
        selected = float(oos_sharpe[winner])
        below = float(np.sum(oos_sharpe < selected))
        ties = float(np.sum(oos_sharpe == selected))
        omega = (below + 0.5 * ties) / n_models
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logit_sum += math.log(omega / (1.0 - omega))
        total += 1
        if omega < 0.5:
            worse += 1
    return {
        "pbo": worse / total,
        "slices": float(slices),
        "combinations": float(total),
        "mean_logit": logit_sum / total,
        "n_models": float(n_models),
        "n_days": float(n_obs),
    }


def _even_slices(n_obs: int, requested: int) -> int:
    slices = requested if requested % 2 == 0 else requested - 1
    while slices >= 2 and n_obs // slices < 2:
        slices -= 2
    return max(slices, 0)


def _half_masks(n_slices: int, half: int) -> list[list[bool]]:
    masks: list[list[bool]] = []
    _fill_masks(n_slices, half, 0, [], masks)
    return masks


def _fill_masks(
    n_slices: int, remaining: int, start: int, chosen: list[int], out: list[list[bool]]
) -> None:
    if remaining == 0:
        mask = [False] * n_slices
        for index in chosen:
            mask[index] = True
        out.append(mask)
        return
    for index in range(start, n_slices - remaining + 1):
        chosen.append(index)
        _fill_masks(n_slices, remaining - 1, index + 1, chosen, out)
        chosen.pop()


def _sharpe_from_sums(total: np.ndarray, squares: np.ndarray, count: int) -> np.ndarray:
    if count < 2:
        return np.zeros(total.shape, dtype=float)
    mean = total / count
    variance = (squares - total**2 / count) / (count - 1)
    sharpe = np.zeros(mean.shape, dtype=float)
    np.divide(mean, np.sqrt(np.maximum(variance, 0.0)), out=sharpe, where=variance > 0)
    return sharpe


def long_run_variance(values: np.ndarray, mean_block: float) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    n_obs = data.shape[0]
    demeaned = data - data.mean(axis=0)
    lags = np.arange(n_obs, dtype=float)
    rho = 1.0 - 1.0 / max(float(mean_block), 1.0)
    weights = (1.0 - lags / n_obs) * np.power(rho, lags) + (lags / n_obs) * np.power(
        rho, n_obs - lags
    )
    spectrum = np.fft.rfft(weights).real
    multiplicity = np.full(spectrum.shape[0], 2.0)
    multiplicity[0] = 1.0
    if n_obs % 2 == 0:
        multiplicity[-1] = 1.0
    spectral = multiplicity * spectrum / (n_obs * n_obs)
    transform = np.fft.rfft(demeaned, axis=0)
    periodogram = transform.real**2 + transform.imag**2
    return np.maximum(spectral @ periodogram, 0.0)


def apply_stationary(starts: np.ndarray, jumps: np.ndarray, fresh: np.ndarray) -> np.ndarray:
    reps, n_obs = fresh.shape[0], fresh.shape[1] + 1
    indices = np.empty((reps, n_obs), dtype=np.int64)
    indices[:, 0] = starts
    for i in range(1, n_obs):
        continued = (indices[:, i - 1] + 1) % n_obs
        indices[:, i] = np.where(jumps[:, i - 1], fresh[:, i - 1], continued)
    return indices


def stationary_indices(
    n_obs: int, mean_block: float, reps: int, rng: np.random.Generator
) -> np.ndarray:
    if n_obs < 1 or reps < 1:
        raise ValueError("bootstrap sample is empty")
    starts = rng.integers(0, n_obs, size=reps)
    if n_obs == 1:
        return starts.reshape(reps, 1)
    probability = 1.0 / max(float(mean_block), 1.0)
    jumps = rng.random((reps, n_obs - 1)) < probability
    fresh = rng.integers(0, n_obs, size=(reps, n_obs - 1))
    return apply_stationary(starts, jumps, fresh)


def path_metrics(returns: np.ndarray, rf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    series = np.asarray(returns, dtype=float)
    rates = np.asarray(rf, dtype=float)
    if series.ndim == 1:
        series = series[None, :]
        rates = rates[None, :]
    steps = np.cumprod(1.0 + series, axis=1)
    growth = steps[:, -1]
    years = series.shape[1] / TRADING_DAYS
    cagr = np.where(growth > 0.0, np.power(growth, 1.0 / years) - 1.0, -1.0)
    equity = np.concatenate([np.ones((series.shape[0], 1)), steps], axis=1)
    peak = np.maximum.accumulate(equity, axis=1)
    drawdown = np.min(equity / np.maximum(peak, 1e-18) - 1.0, axis=1)
    excess = series - rates
    mean = excess.mean(axis=1)
    deviation = excess.std(axis=1, ddof=1)
    sharpe = np.zeros(mean.shape, dtype=float)
    np.divide(mean, deviation, out=sharpe, where=deviation > 0)
    sharpe = sharpe * math.sqrt(TRADING_DAYS)
    return sharpe, cagr, drawdown


def _interval(samples: np.ndarray, point: float) -> dict[str, float]:
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"point": float(point), "low": float(low), "high": float(high)}


def bootstrap_books(
    books: dict[str, tuple[np.ndarray, np.ndarray]],
    benchmark: str,
    mean_block: float,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    names = list(books)
    base_returns, base_rf = books[benchmark]
    rng = np.random.default_rng(seed)
    indices = stationary_indices(int(base_returns.shape[0]), mean_block, reps, rng)
    margins: dict[str, dict[str, dict[str, float]]] = {}
    contrasts: dict[str, dict[str, float]] = {}
    bench_sharpe, bench_cagr, bench_drawdown = path_metrics(base_returns[indices], base_rf[indices])
    official_bench = performance(base_returns, base_rf)
    cagr_contrasts: dict[str, dict[str, float]] = {}
    drawdown_contrasts: dict[str, dict[str, float]] = {}
    for name in names:
        returns, rates = books[name]
        if returns.shape[0] != base_returns.shape[0]:
            raise ValueError("bootstrap books must share the test dates")
        sharpe, cagr, drawdown = path_metrics(returns[indices], rates[indices])
        official = performance(returns, rates)
        margins[name] = {
            "excess_sharpe": _interval(sharpe, official["excess_sharpe"]),
            "cagr": _interval(cagr, official["cagr"]),
            "max_drawdown": _interval(drawdown, official["max_drawdown"]),
        }
        contrasts[name] = _interval(
            sharpe - bench_sharpe, official["excess_sharpe"] - official_bench["excess_sharpe"]
        )
        cagr_contrasts[name] = _interval(
            cagr - bench_cagr, official["cagr"] - official_bench["cagr"]
        )
        drawdown_contrasts[name] = _interval(
            drawdown - bench_drawdown, official["max_drawdown"] - official_bench["max_drawdown"]
        )
    return {
        "block": float(mean_block),
        "reps": float(reps),
        "seed": float(seed),
        "level": 0.95,
        "books": margins,
        "sharpe_minus_benchmark": contrasts,
        "cagr_minus_benchmark": cagr_contrasts,
        "drawdown_minus_benchmark": drawdown_contrasts,
    }


def spa_test(
    differentials: np.ndarray, mean_block: float, reps: int, seed: int
) -> dict[str, float]:
    data = np.asarray(differentials, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    n_obs, n_models = data.shape
    mu = data.mean(axis=0)
    variance = long_run_variance(data, mean_block)
    std_err = np.sqrt(np.maximum(variance, 0.0) / n_obs)
    floor = np.finfo(float).eps
    usable = std_err > floor
    student = np.zeros(n_models, dtype=float)
    np.divide(mu, std_err, out=student, where=usable)
    student = np.where(usable, student, np.where(np.abs(mu) <= 1e-12, 0.0, np.sign(mu) * 1e6))
    statistic = float(max(float(np.max(student)), 0.0))
    if n_obs > 16 and math.log(n_obs) > 1.0:
        threshold = -std_err * math.sqrt(2.0 * math.log(math.log(n_obs)))
    else:
        threshold = np.full(n_models, -np.inf)
    valid = mu >= threshold
    adjustments = {
        "lower": np.where(mu < 0.0, 0.0, mu),
        "consistent": np.where(valid, mu, 0.0),
        "upper": mu.copy(),
    }
    indices = stationary_indices(n_obs, mean_block, reps, np.random.default_rng(seed))
    means = _resample_means(data, indices)
    scale = np.where(usable, std_err, 1.0)
    pvalues: dict[str, float] = {}
    for name, adjustment in adjustments.items():
        simulated = (means - adjustment) / scale
        simulated = np.where(usable, simulated, 0.0)
        extreme = np.maximum(np.max(simulated, axis=1), 0.0) >= statistic
        pvalues[name] = float(np.mean(extreme))
    best = int(np.argmax(student))
    return {
        "statistic": statistic,
        "p_lower": pvalues["lower"],
        "p_consistent": pvalues["consistent"],
        "p_upper": pvalues["upper"],
        "best_mean_daily": float(mu[best]),
        "best_mean_annual": float(mu[best] * TRADING_DAYS),
        "reps": float(reps),
        "block": float(mean_block),
        "n_days": float(n_obs),
        "n_models": float(n_models),
    }


def _resample_means(data: np.ndarray, indices: np.ndarray) -> np.ndarray:
    reps = indices.shape[0]
    out = np.empty((reps, data.shape[1]), dtype=float)
    step = 250
    for start in range(0, reps, step):
        stop = min(start + step, reps)
        out[start:stop] = data[indices[start:stop]].mean(axis=1)
    return out


def newey_west_lags(n_obs: int) -> int:
    if n_obs < 2:
        return 0
    return max(1, int(math.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0))))


def ols_hac(y: np.ndarray, x: np.ndarray, lags: int) -> dict[str, Any]:
    target = np.asarray(y, dtype=float)
    design = np.asarray(x, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    n_obs, n_coef = design.shape
    xtx = design.T @ design
    beta = np.linalg.solve(xtx, design.T @ target)
    resid = target - design @ beta
    scores = design * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        cross = scores[lag:].T @ scores[:-lag]
        meat = meat + weight * (cross + cross.T)
    inv = np.linalg.inv(xtx)
    cov = inv @ meat @ inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    tstats = np.full(n_coef, float("nan"))
    np.divide(beta, se, out=tstats, where=se > 0)
    centered = target - float(target.mean())
    total = float(np.dot(centered, centered))
    residual = float(np.dot(resid, resid))
    r2 = 1.0 - residual / total if total > 0.0 else 0.0
    return {
        "beta": beta,
        "se": se,
        "tstat": tstats,
        "r2": r2,
        "n": n_obs,
        "lags": lags,
    }


def regression_row(fit: dict[str, Any], names: list[str]) -> dict[str, float | int]:
    beta = np.asarray(fit["beta"], dtype=float)
    tstat = np.asarray(fit["tstat"], dtype=float)
    row: dict[str, float | int] = {
        "alpha_daily": float(beta[0]),
        "alpha_annual": float(beta[0] * TRADING_DAYS),
        "alpha_t": float(tstat[0]),
        "r2": float(fit["r2"]),
        "n": int(fit["n"]),
        "hac_lags": int(fit["lags"]),
    }
    for index, name in enumerate(names, start=1):
        row[f"{name}_beta"] = float(beta[index])
        row[f"{name}_t"] = float(tstat[index])
    return row
