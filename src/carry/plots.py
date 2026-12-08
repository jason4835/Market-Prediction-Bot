from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figures(result: dict[str, object], figure_dir: Path) -> list[str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    written = [
        _equity(result, figure_dir / "carry_test_equity.png"),
        _drawdown(result, figure_dir / "carry_test_drawdown.png"),
        _sharpe(result, figure_dir / "carry_test_sharpe.png"),
        _funding(result, figure_dir / "carry_test_funding.png"),
    ]
    return [str(path) for path in written]


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "font.size": 11,
            "axes.titlesize": 13,
        }
    )


def _curve(result: dict[str, object], key: str) -> tuple[list[str], np.ndarray]:
    curves = result["curves"]
    assert isinstance(curves, dict)
    payload = curves[key]
    assert isinstance(payload, dict)
    times = [str(value) for value in payload["time"]]
    equity = np.asarray(payload["equity"], dtype=float)
    return (times, equity)


def _equity(result: dict[str, object], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    series = (
        ("cash", "Cash at the T-bill", "#8a8f98"),
        ("buy_hold_btc", "Buy and hold BTC", "#c4491d"),
        ("carry", "Funding carry", "#0f6f4a"),
    )
    for key, label, color in series:
        _times, equity = _curve(result, key)
        ax.plot(range(len(equity)), equity, label=label, color=color, linewidth=1.6)
    ax.set_yscale("log")
    ax.set_title("Locked test, growth of $1")
    ax.set_ylabel("Equity (log scale)")
    ax.set_xlabel("8h settlements since the test entry")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _drawdown_of(equity: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity)
    return np.where(peak > 0.0, equity / peak - 1.0, 0.0)


def _drawdown(result: dict[str, object], path: Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
    _times, bitcoin = _curve(result, "buy_hold_btc")
    _times, carry = _curve(result, "carry")
    _times, cash = _curve(result, "cash")
    axes[0].plot(range(len(bitcoin)), _drawdown_of(bitcoin), color="#c4491d", linewidth=1.4)
    axes[0].set_title("Buy and hold BTC")
    axes[0].set_ylabel("Drawdown")
    axes[0].set_xlabel("8h settlements")
    axes[1].plot(
        range(len(carry)),
        _drawdown_of(carry),
        color="#0f6f4a",
        linewidth=1.4,
        label="Funding carry",
    )
    axes[1].plot(range(len(cash)), _drawdown_of(cash), color="#8a8f98", linewidth=1.2, label="Cash")
    axes[1].set_title("Funding carry and cash")
    axes[1].set_xlabel("8h settlements")
    axes[1].legend(loc="lower left", frameon=False)
    fig.suptitle("Locked test, drawdown from peak", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _sharpe(result: dict[str, object], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    test = result["test"]
    assert isinstance(test, dict)
    keys = ("carry", "cash", "buy_hold_btc")
    labels = ("Funding carry", "Cash at the T-bill", "Buy and hold BTC")
    colors = ("#0f6f4a", "#8a8f98", "#c4491d")
    points = []
    lows = []
    highs = []
    for key in keys:
        row = test[key]
        assert isinstance(row, dict)
        interval = row["sharpe_ci"]
        assert isinstance(interval, dict)
        point = float(interval["point"])
        low = float(interval["low"])
        high = float(interval["high"])
        points.append(point)
        lows.append(point - low)
        highs.append(high - point)
    positions = np.arange(len(keys))
    ax.bar(positions, points, color=colors, width=0.62)
    ax.errorbar(
        positions,
        points,
        yerr=np.vstack([lows, highs]),
        fmt="none",
        ecolor="#1f2933",
        capsize=4,
        linewidth=1.2,
    )
    ax.axhline(0.0, color="#1f2933", linewidth=0.8)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Excess Sharpe")
    ax.set_title("Locked test excess Sharpe, 95 percent block bootstrap")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _funding(result: dict[str, object], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    payload = result["funding_apr"]
    assert isinstance(payload, dict)
    apr = payload["apr"]
    assert isinstance(apr, dict)
    colors = {"BTC": "#1d4e89", "ETH": "#b08900"}
    for asset, color in colors.items():
        series = apr.get(asset)
        if not isinstance(series, list):
            continue
        values = np.asarray(series, dtype=float)
        ax.plot(
            range(len(values)), values, label=f"{asset} funding APR", color=color, linewidth=1.0
        )
    ax.axhline(0.0, color="#1f2933", linewidth=0.8)
    ax.set_title("Settled funding APR in the locked test")
    ax.set_ylabel("Annualized funding")
    ax.set_xlabel("8h settlements from the test decision")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
