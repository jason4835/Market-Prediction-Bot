from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "tvtrend": "#0f6f4a",
    "ridge_walk_forward": "#1d4e89",
    "buy_hold_index": "#c4491d",
    "buy_hold_benchmark": "#8a8f98",
    "persistence": "#b08900",
    "sixty_forty": "#5c4d7a",
    "random_mean_equity": "#6b7280",
    "vol_target_no_trend": "#2a9d8f",
    "ridge_frozen": "#4c6ef5",
}


def save_figures(
    result: dict[str, object], figure_dir: Path, index_name: str, benchmark_name: str
) -> list[str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    labels = {
        "tvtrend": f"Trend vol-target ({index_name})",
        "ridge_walk_forward": "Ridge walk-forward",
        "buy_hold_index": f"Buy and hold {index_name}",
        "buy_hold_benchmark": f"Buy and hold {benchmark_name}",
        "persistence": "Persistence",
        "sixty_forty": f"60/40 {index_name}/{result_bond(result)}",
        "random_mean_equity": "Random, mean of paths",
        "vol_target_no_trend": "Vol target, no trend filter",
        "ridge_frozen": "Ridge frozen at test start",
    }
    written = [
        _equity(result, figure_dir / "test_equity_curves.png", labels),
        _drawdowns(result, figure_dir / "test_drawdowns.png", labels),
        _sharpe_bars(
            result,
            figure_dir / "test_excess_sharpe.png",
            labels,
            index_name,
            benchmark_name,
        ),
        _prediction(result, figure_dir / "prediction_error.png"),
        _importance(result, figure_dir / "feature_importance.png"),
    ]
    return [str(path) for path in written]


def result_bond(result: dict[str, object]) -> str:
    data = result["data"]
    assert isinstance(data, dict)
    return str(data["bond"])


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


def _curve(result: dict[str, object], key: str) -> tuple[list[str], np.ndarray] | None:
    curves = result["curves"]
    assert isinstance(curves, dict)
    payload = curves.get(key)
    if not isinstance(payload, dict):
        return None
    dates = [str(value) for value in payload["dates"]]
    equity = np.asarray(payload["equity"], dtype=float)
    return (dates, equity)


def _equity(result: dict[str, object], path: Path, labels: dict[str, str]) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    order = [
        "buy_hold_benchmark",
        "buy_hold_index",
        "sixty_forty",
        "persistence",
        "random_mean_equity",
        "vol_target_no_trend",
        "ridge_frozen",
        "ridge_walk_forward",
        "tvtrend",
    ]
    for key in order:
        loaded = _curve(result, key)
        if loaded is None:
            continue
        dates, equity = loaded
        ax.plot(
            range(len(equity)),
            equity,
            label=labels[key],
            color=COLORS[key],
            linewidth=1.8 if key in {"tvtrend", "buy_hold_index"} else 1.2,
        )
    ax.set_yscale("log")
    ax.set_title("Locked test window, growth of $1")
    ax.set_ylabel("Equity (log scale)")
    ax.set_xlabel("Trading days since the test entry")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _drawdowns(result: dict[str, object], path: Path, labels: dict[str, str]) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for key in (
        "buy_hold_benchmark",
        "buy_hold_index",
        "ridge_walk_forward",
        "tvtrend",
    ):
        loaded = _curve(result, key)
        if loaded is None:
            continue
        _dates, equity = loaded
        peak = np.maximum.accumulate(equity)
        drawdown = equity / peak - 1.0
        ax.plot(
            range(len(drawdown)),
            drawdown,
            label=labels[key],
            color=COLORS[key],
            linewidth=1.5,
        )
    ax.set_title("Locked test window, drawdown from peak")
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Trading days since the test entry")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _sharpe_bars(
    result: dict[str, object],
    path: Path,
    labels: dict[str, str],
    index_name: str,
    benchmark_name: str,
) -> Path:
    del index_name, benchmark_name
    _style()
    test = result["test"]
    assert isinstance(test, dict)
    keys = [
        "buy_hold_benchmark",
        "buy_hold_index",
        "sixty_forty",
        "persistence",
        "random_mean",
        "vol_target_no_trend",
        "ridge_frozen",
        "ridge_walk_forward",
        "tvtrend",
    ]
    names = {**labels, "random_mean": "Random, mean of path Sharpes"}
    labels_out = [names[key] for key in keys]
    values = [float(test[key]["excess_sharpe"]) for key in keys]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    colors = [COLORS.get(key, "#444444") for key in keys]
    positions = np.arange(len(keys))
    ax.barh(positions, values, color=colors)
    ax.set_yticks(positions, labels_out)
    ax.axvline(0.0, color="#222222", linewidth=0.8)
    ax.set_xlabel("Excess Sharpe (test window)")
    ax.set_title("Out-of-sample excess Sharpe against the lagged T-bill rate")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _prediction(result: dict[str, object], path: Path) -> Path:
    _style()
    forecast = result["forecast"]
    assert isinstance(forecast, dict)
    points = forecast["points"]
    assert isinstance(points, list)
    predicted = np.array([float(point["predicted"]) for point in points]) if points else np.zeros(0)
    realized = np.array([float(point["realized"]) for point in points]) if points else np.zeros(0)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    axes[0].scatter(predicted, realized, s=12, alpha=0.45, color="#1d4e89", linewidths=0)
    if predicted.size:
        lo = float(min(predicted.min(), realized.min()))
        hi = float(max(predicted.max(), realized.max()))
        axes[0].plot([lo, hi], [lo, hi], color="#c4491d", linewidth=1.0)
    axes[0].axhline(0.0, color="#bbbbbb", linewidth=0.8)
    axes[0].axvline(0.0, color="#bbbbbb", linewidth=0.8)
    axes[0].set_title("Predicted vs realized weekly excess")
    axes[0].set_xlabel("Predicted excess return")
    axes[0].set_ylabel("Realized excess return")
    error = predicted - realized if predicted.size else predicted
    axes[1].hist(error, bins=30, color="#1d4e89", alpha=0.85)
    axes[1].axvline(0.0, color="#c4491d", linewidth=1.0)
    axes[1].set_title("Prediction error")
    axes[1].set_xlabel("Predicted minus realized")
    axes[1].set_ylabel("Weeks")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _importance(result: dict[str, object], path: Path) -> Path:
    _style()
    rows = result["feature_importance"]
    assert isinstance(rows, list)
    ordered = sorted(rows, key=lambda row: float(row["mean_absolute_coefficient"]))
    names = [str(row["name"]) for row in ordered]
    values = [float(row["mean_absolute_coefficient"]) for row in ordered]
    signs = [float(row["mean_coefficient"]) for row in ordered]
    colors = ["#0f6f4a" if sign >= 0 else "#c4491d" for sign in signs]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.barh(np.arange(len(names)), values, color=colors)
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_xlabel("Mean absolute standardized coefficient")
    ax.set_title("Ridge coefficients across test-window refits")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
