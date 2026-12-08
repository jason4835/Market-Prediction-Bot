from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.quant.data import PricePanel

DEFAULT_UNIVERSE = [
    "SPY",
    "QQQ",
    "IWM",
    "MDY",
    "EFA",
    "EEM",
    "XLK",
    "XLF",
    "XLE",
    "XLV",
    "XLI",
    "XLY",
    "XLP",
    "XLU",
    "XLB",
    "XLRE",
    "XLC",
    "TLT",
    "IEF",
    "LQD",
    "HYG",
    "GLD",
    "DBC",
    "BIL",
]
CASH_TICKER = "BIL"
TVTREND_UNIVERSE = ["QQQ", "IEF", "BIL"]


@dataclass
class StrategyParams:
    name: str = "tvtrend"
    index: str = "QQQ"
    bond: str = "IEF"
    vol_target: float = 0.2
    vol_cap: float = 1.0
    tv_vol_window: int = 21
    slippage_bps: float = 2.0
    top_n: int = 5
    lookbacks: tuple[int, ...] = (63, 126, 252)
    vol_window: int = 60
    sma_window: int = 200
    cost_bps: float = 5.0
    cash_ticker: str = CASH_TICKER


@dataclass
class AssetSignal:
    ticker: str
    momentum_score: float
    vol_annual: float
    above_sma: bool
    abs_momentum: float
    eligible: bool
    selected: bool
    weight: float


@dataclass
class SignalSet:
    asof_index: int
    signals: list[AssetSignal] = field(default_factory=list)

    def weights(self) -> dict[str, float]:
        return {s.ticker: s.weight for s in self.signals if s.weight > 0}


def _tvtrend_signals(panel: PricePanel, i: int, p: StrategyParams) -> SignalSet:
    from src.evaluation.panel import simple_returns
    from src.evaluation.signals import (
        realized_vol,
        rolling_mean,
        trailing_return,
        tvtrend_weights,
    )

    rows: list[AssetSignal] = []
    if p.index not in panel.tickers or p.bond not in panel.tickers:
        return SignalSet(asof_index=i, signals=rows)
    prices = panel.prices
    returns = simple_returns(prices)
    index_col = panel.tickers.index(p.index)
    bond_col = panel.tickers.index(p.bond)
    weights = tvtrend_weights(
        prices,
        returns,
        i,
        index_col,
        bond_col,
        p.sma_window,
        p.tv_vol_window,
        p.vol_target,
        p.vol_cap,
        True,
    )
    level = rolling_mean(prices[:, index_col], i, p.sma_window)
    above = bool(
        np.isfinite(level) and np.isfinite(prices[i, index_col]) and (prices[i, index_col] > level)
    )
    vol = realized_vol(returns[:, index_col], i, p.tv_vol_window)
    momentum = trailing_return(prices[:, index_col], i, 252)
    vol_value = float(vol) if np.isfinite(vol) else 0.0
    momentum_value = float(momentum) if np.isfinite(momentum) else 0.0
    rows.append(
        AssetSignal(
            p.index,
            momentum_value,
            vol_value,
            above,
            momentum_value,
            above,
            weights[index_col] > 0,
            float(weights[index_col]),
        )
    )
    rows.append(
        AssetSignal(
            p.bond,
            0.0,
            0.0,
            True,
            0.0,
            True,
            weights[bond_col] > 0,
            float(weights[bond_col]),
        )
    )
    return SignalSet(asof_index=i, signals=rows)


def compute_signals(panel: PricePanel, i: int, p: StrategyParams) -> SignalSet:
    if p.name == "tvtrend":
        return _tvtrend_signals(panel, i, p)
    P = panel.prices
    ret = panel.returns()
    N = panel.N
    max_lb = max(p.lookbacks)
    cash_j = panel.tickers.index(p.cash_ticker) if p.cash_ticker in panel.tickers else -1
    rows: list[AssetSignal] = []
    scores: dict[int, float] = {}
    vols: dict[int, float] = {}
    for j, t in enumerate(panel.tickers):
        if t == p.cash_ticker:
            continue
        if (
            i < max(max_lb, p.sma_window)
            or np.isnan(P[i, j])
            or np.isnan(P[i - max_lb, j])
            or np.isnan(P[i - p.sma_window, j])
        ):
            rows.append(
                AssetSignal(
                    t,
                    float("nan"),
                    float("nan"),
                    False,
                    float("nan"),
                    False,
                    False,
                    0.0,
                )
            )
            continue
        score = float(np.mean([P[i, j] / P[i - L, j] - 1.0 for L in p.lookbacks]))
        sma = float(np.nanmean(P[i - p.sma_window + 1 : i + 1, j]))
        abs_mom = (
            float(P[i, j] / P[i - 252, j] - 1.0)
            if i >= 252 and (not np.isnan(P[i - 252, j]))
            else score
        )
        above = P[i, j] > sma
        vol = float(max(0.0001, np.std(ret[i - p.vol_window + 1 : i + 1, j]) * np.sqrt(252)))
        eligible = bool(above and abs_mom > 0)
        if eligible:
            scores[j] = score
            vols[j] = vol
        rows.append(AssetSignal(t, score, vol, above, abs_mom, eligible, False, 0.0))
    weights = np.zeros(N)
    if scores:
        picks = sorted(scores, key=lambda j: scores[j], reverse=True)[: p.top_n]
        inv = np.array([1.0 / vols[j] for j in picks])
        inv = inv / inv.sum()
        for k, j in enumerate(picks):
            weights[j] = float(inv[k] * (len(picks) / p.top_n))
    if cash_j >= 0:
        weights[cash_j] += max(0.0, 1.0 - weights.sum())
    by_ticker = {s.ticker: s for s in rows}
    for j, t in enumerate(panel.tickers):
        w = float(weights[j])
        if t == p.cash_ticker:
            rows.append(
                AssetSignal(t, float("nan"), float("nan"), True, float("nan"), True, w > 0, w)
            )
            continue
        if t in by_ticker:
            s = by_ticker[t]
            s.weight = w
            s.selected = w > 0
    return SignalSet(asof_index=i, signals=rows)


def target_weights(panel: PricePanel, i: int, p: StrategyParams) -> dict[str, float]:
    return compute_signals(panel, i, p).weights()
