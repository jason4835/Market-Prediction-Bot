from __future__ import annotations

import datetime as dt
import math

import numpy as np

from src.evaluation.panel import PricePanel
from src.evaluation.signals import realized_vol, rolling_mean, trailing_return

FEATURE_NAMES: tuple[str, ...] = (
    "ret_5",
    "ret_21",
    "ret_63",
    "ret_126",
    "ret_252",
    "dist_sma_200",
    "vol_21",
    "vol_63",
    "vol_ratio",
    "benchmark_ret_21",
    "bond_ret_21",
    "yield_level",
)


def features_at(
    prices: np.ndarray,
    returns: np.ndarray,
    yield_pct: np.ndarray,
    index: int,
    index_col: int,
    benchmark_col: int,
    bond_col: int,
) -> np.ndarray:
    asset = prices[:, index_col]
    ret_5 = trailing_return(asset, index, 5)
    ret_21 = trailing_return(asset, index, 21)
    ret_63 = trailing_return(asset, index, 63)
    ret_126 = trailing_return(asset, index, 126)
    ret_252 = trailing_return(asset, index, 252)
    average = rolling_mean(asset, index, 200)
    distance = (
        float(asset[index]) / average - 1.0
        if math.isfinite(average) and average > 0
        else float("nan")
    )
    vol_21 = realized_vol(returns[:, index_col], index, 21)
    vol_63 = realized_vol(returns[:, index_col], index, 63)
    ratio = (
        vol_21 / vol_63
        if math.isfinite(vol_21) and math.isfinite(vol_63) and (vol_63 > 0)
        else float("nan")
    )
    bench = trailing_return(prices[:, benchmark_col], index, 21)
    bond = trailing_return(prices[:, bond_col], index, 21)
    level = float(yield_pct[index]) if index < yield_pct.shape[0] else float("nan")
    return np.array(
        [
            ret_5,
            ret_21,
            ret_63,
            ret_126,
            ret_252,
            distance,
            vol_21,
            vol_63,
            ratio,
            bench,
            bond,
            level,
        ],
        dtype=float,
    )


def forward_excess(index_returns: np.ndarray, rf: np.ndarray, index: int, horizon: int) -> float:
    if index < 0 or index + horizon >= index_returns.shape[0]:
        return float("nan")
    asset = 1.0
    cash = 1.0
    for step in range(1, horizon + 1):
        asset_return = float(index_returns[index + step])
        cash_return = float(rf[index + step])
        if not math.isfinite(asset_return) or not math.isfinite(cash_return):
            return float("nan")
        asset *= 1.0 + asset_return
        cash *= 1.0 + cash_return
    return asset - cash


def fit_ridge(features: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    design = np.column_stack([np.ones(features.shape[0]), features])
    penalty = np.eye(design.shape[1]) * float(alpha)
    penalty[0, 0] = 0.0
    gram = design.T @ design + penalty
    return np.linalg.solve(gram, design.T @ target)


def predict_ridge(coef: np.ndarray, features: np.ndarray) -> np.ndarray:
    if features.ndim == 1:
        return np.array([float(coef[0] + features @ coef[1:])])
    return coef[0] + features @ coef[1:]


def standardize_fit(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = train.mean(axis=0)
    scale = train.std(axis=0, ddof=1)
    scale = np.where(scale < 1e-12, 1.0, scale)
    return (center, scale)


def apply_standard(features: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (features - center) / scale


class SampleBook:
    def __init__(
        self,
        dates: list[dt.date],
        indices: np.ndarray,
        features: np.ndarray,
        target: np.ndarray,
        persistence: np.ndarray,
    ):
        self.dates = dates
        self.indices = indices
        self.features = features
        self.target = target
        self.persistence = persistence

    def mask_feature_span(
        self,
        start: dt.date,
        label_before: dt.date,
        horizon: int,
        panel_dates: list[dt.date],
    ) -> np.ndarray:
        keep = []
        for position, index in enumerate(self.indices):
            feature_day = panel_dates[int(index)]
            label_index = int(index) + horizon
            label_ok = label_index < len(panel_dates) and panel_dates[label_index] < label_before
            feature_ok = feature_day >= start
            finite = np.all(np.isfinite(self.features[position])) and math.isfinite(
                float(self.target[position])
            )
            keep.append(feature_ok and label_ok and finite)
        return np.asarray(keep, dtype=bool)


def build_samples(
    panel: PricePanel,
    returns: np.ndarray,
    rf: np.ndarray,
    yield_pct: np.ndarray,
    decisions: np.ndarray,
    index_col: int,
    benchmark_col: int,
    bond_col: int,
    horizon: int,
) -> SampleBook:
    panel_dates = [panel.date_at(i) for i in range(panel.length)]
    rows: list[np.ndarray] = []
    targets: list[float] = []
    persist: list[float] = []
    indices: list[int] = []
    dates: list[dt.date] = []
    for index in np.flatnonzero(decisions):
        point = int(index)
        feature = features_at(
            panel.prices, returns, yield_pct, point, index_col, benchmark_col, bond_col
        )
        label = forward_excess(returns[:, index_col], rf, point, horizon)
        if not np.all(np.isfinite(feature)) or not math.isfinite(label):
            continue
        rows.append(feature)
        targets.append(label)
        indices.append(point)
        dates.append(panel_dates[point])
        previous = trailing_return(panel.prices[:, index_col], point, horizon)
        persist.append(previous if math.isfinite(previous) else 0.0)
    if not rows:
        empty = np.zeros((0, len(FEATURE_NAMES)))
        return SampleBook([], np.zeros(0, dtype=int), empty, np.zeros(0), np.zeros(0))
    return SampleBook(
        dates,
        np.asarray(indices, dtype=int),
        np.vstack(rows),
        np.asarray(targets),
        np.asarray(persist),
    )


def choose_alpha(
    book: SampleBook,
    alphas: tuple[float, ...],
    train_start: dt.date,
    val_start: dt.date,
    test_start: dt.date,
    horizon: int,
    panel_dates: list[dt.date],
) -> float:
    train = book.mask_feature_span(train_start, val_start, horizon, panel_dates)
    valid = book.mask_feature_span(val_start, test_start, horizon, panel_dates)
    if int(train.sum()) < 10 or int(valid.sum()) < 5:
        return float(alphas[0])
    best_alpha = float(alphas[-1])
    best_rmse = float("inf")
    y_val = book.target[valid]
    for alpha in alphas:
        center, scale = standardize_fit(book.features[train])
        coef = fit_ridge(
            apply_standard(book.features[train], center, scale),
            book.target[train],
            alpha,
        )
        pred = predict_ridge(coef, apply_standard(book.features[valid], center, scale))
        rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
        if rmse < best_rmse - 1e-15 or (abs(rmse - best_rmse) <= 1e-15 and alpha > best_alpha):
            best_rmse = rmse
            best_alpha = float(alpha)
    return best_alpha


def _usable_rows(
    book: SampleBook,
    train_start: dt.date,
    known_through: dt.date,
    horizon: int,
    panel_dates: list[dt.date],
) -> np.ndarray:
    keep = []
    for row, index in enumerate(book.indices):
        feature_day = panel_dates[int(index)]
        label_index = int(index) + horizon
        if label_index >= len(panel_dates):
            keep.append(False)
            continue
        label_day = panel_dates[label_index]
        finite = np.all(np.isfinite(book.features[row])) and math.isfinite(float(book.target[row]))
        keep.append(bool(feature_day >= train_start and label_day <= known_through and finite))
    return np.asarray(keep, dtype=bool)


def predict_on_dates(
    panel: PricePanel,
    returns: np.ndarray,
    yield_pct: np.ndarray,
    book: SampleBook,
    query_indices: list[int],
    alpha: float,
    train_start: dt.date,
    horizon: int,
    refit_every: int,
    min_train_samples: int,
    index_col: int,
    benchmark_col: int,
    bond_col: int,
    frozen_through: dt.date | None,
) -> tuple[dict[int, float], np.ndarray]:
    panel_dates = [panel.date_at(i) for i in range(panel.length)]
    predictions: dict[int, float] = {}
    coef_rows: list[np.ndarray] = []
    coef: np.ndarray | None = None
    center: np.ndarray | None = None
    scale: np.ndarray | None = None
    since_fit = refit_every
    frozen_coef: np.ndarray | None = None
    frozen_center: np.ndarray | None = None
    frozen_scale: np.ndarray | None = None
    if frozen_through is not None:
        usable = _usable_rows(book, train_start, frozen_through, horizon, panel_dates)
        if int(usable.sum()) >= min_train_samples:
            frozen_center, frozen_scale = standardize_fit(book.features[usable])
            frozen_coef = fit_ridge(
                apply_standard(book.features[usable], frozen_center, frozen_scale),
                book.target[usable],
                alpha,
            )
    for index in query_indices:
        day = panel_dates[index]
        if frozen_through is None and (coef is None or since_fit >= refit_every):
            usable = _usable_rows(book, train_start, day, horizon, panel_dates)
            if int(usable.sum()) >= min_train_samples:
                center, scale = standardize_fit(book.features[usable])
                coef = fit_ridge(
                    apply_standard(book.features[usable], center, scale),
                    book.target[usable],
                    alpha,
                )
                coef_rows.append(coef.copy())
                since_fit = 0
        active = frozen_coef if frozen_through is not None else coef
        active_center = frozen_center if frozen_through is not None else center
        active_scale = frozen_scale if frozen_through is not None else scale
        feature = features_at(
            panel.prices, returns, yield_pct, index, index_col, benchmark_col, bond_col
        )
        if (
            active is not None
            and active_center is not None
            and (active_scale is not None)
            and np.all(np.isfinite(feature))
        ):
            scaled = apply_standard(feature, active_center, active_scale)
            predictions[index] = float(predict_ridge(active, scaled)[0])
        since_fit += 1
    stacked = np.vstack(coef_rows) if coef_rows else np.zeros((0, len(FEATURE_NAMES) + 1))
    return (predictions, stacked)
