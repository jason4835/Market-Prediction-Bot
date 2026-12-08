from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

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
    if "inference" in result:
        written.extend(
            [
                _heatmap(result, figure_dir / "parameter_heatmap.png"),
                _intervals(result, figure_dir / "sharpe_intervals.png"),
                _costs(result, figure_dir / "cost_sensitivity.png"),
                _regimes(result, figure_dir / "regime_sharpe.png"),
            ]
        )
    if "history" in result:
        written.extend(
            [
                _history_equity(result, figure_dir / "full_history_equity.png", index_name),
                _walk_forward_equity(result, figure_dir / "walk_forward_equity.png", index_name),
                _subperiods(result, figure_dir / "subperiod_sharpe.png", index_name),
            ]
        )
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


def _heatmap(result: dict[str, object], path: Path) -> Path:
    _style()
    grid = result["grid"]
    assert isinstance(grid, list)
    caps = sorted({float(row["vol_cap"]) for row in grid})
    smas = sorted({int(row["sma_window"]) for row in grid})
    targets = sorted({float(row["vol_target"]) for row in grid})
    selected = result["selected_params"]
    assert isinstance(selected, dict)
    fields = ("validation_excess_sharpe", "test_excess_sharpe")
    titles = ("Validation excess Sharpe", "Test excess Sharpe")
    values = [float(row[field]) for row in grid for field in fields]
    low = min(values)
    high = max(values)
    fig, axes = plt.subplots(2, len(caps), figsize=(3.4 * len(caps), 6.4), squeeze=False)
    for row_index, field in enumerate(fields):
        for col_index, cap in enumerate(caps):
            ax = axes[row_index][col_index]
            matrix = np.full((len(smas), len(targets)), np.nan)
            for record in grid:
                if float(record["vol_cap"]) != cap:
                    continue
                y_index = smas.index(int(record["sma_window"]))
                x_index = targets.index(float(record["vol_target"]))
                matrix[y_index, x_index] = float(record[field])
            image = ax.imshow(matrix, cmap="RdYlGn", vmin=low, vmax=high, aspect="auto")
            ax.set_xticks(range(len(targets)), [f"{target:.0%}" for target in targets])
            ax.set_yticks(range(len(smas)), [str(window) for window in smas])
            ax.set_xlabel("Vol target")
            if col_index == 0:
                ax.set_ylabel("Moving average")
            ax.set_title(f"{titles[row_index]}, cap {cap:.1f}")
            if float(selected["vol_cap"]) == cap and field == "validation_excess_sharpe":
                x_index = targets.index(float(selected["vol_target"]))
                y_index = smas.index(int(selected["sma_window"]))
                ax.scatter(
                    [x_index],
                    [y_index],
                    s=90,
                    facecolors="none",
                    edgecolors="#111111",
                    linewidths=1.5,
                )
            for y_index in range(len(smas)):
                for x_index in range(len(targets)):
                    if np.isfinite(matrix[y_index, x_index]):
                        ax.text(
                            x_index,
                            y_index,
                            f"{matrix[y_index, x_index]:.2f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                        )
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _intervals(result: dict[str, object], path: Path) -> Path:
    _style()
    inference = result["inference"]
    assert isinstance(inference, dict)
    bootstrap = inference["bootstrap"]
    assert isinstance(bootstrap, dict)
    books = bootstrap["books"]
    assert isinstance(books, dict)
    order = [
        "buy_hold_benchmark",
        "buy_hold_index",
        "sixty_forty",
        "persistence",
        "vol_target_no_trend",
        "ridge_frozen",
        "ridge_walk_forward",
        "tvtrend",
    ]
    labels = {
        "tvtrend": "Trend vol-target",
        "vol_target_no_trend": "Vol target, no trend",
        "buy_hold_index": "Buy and hold index",
        "buy_hold_benchmark": "Buy and hold benchmark",
        "sixty_forty": "60/40",
        "persistence": "Persistence",
        "ridge_walk_forward": "Ridge walk-forward",
        "ridge_frozen": "Ridge frozen",
    }
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    shown = 0
    for key in order:
        if key not in books:
            continue
        row = books[key]["excess_sharpe"]
        point = float(row["point"])
        low_ci = float(row["low"])
        high_ci = float(row["high"])
        ax.errorbar(
            point,
            shown,
            xerr=[[max(point - low_ci, 0.0)], [max(high_ci - point, 0.0)]],
            fmt="o",
            color="#0f6f4a" if key == "tvtrend" else "#1d4e89",
            capsize=3,
        )
        ax.text(high_ci, shown + 0.15, labels[key], va="bottom", fontsize=8)
        shown += 1
    ax.axvline(0.0, color="#222222", linewidth=0.8)
    ax.set_yticks([])
    ax.set_xlabel("Excess Sharpe, 95% stationary block bootstrap interval")
    ax.set_title("Test-window Sharpe uncertainty")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _costs(result: dict[str, object], path: Path) -> Path:
    _style()
    inference = result["inference"]
    assert isinstance(inference, dict)
    rows = inference["costs"]
    assert isinstance(rows, list)
    bps = [float(row["one_way_bps"]) for row in rows]
    rule = [float(row["rule_excess_sharpe"]) for row in rows]
    qqq = [float(row["qqq_excess_sharpe"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.plot(bps, rule, color="#0f6f4a", linewidth=1.8, label="Trend vol-target")
    ax.plot(bps, qqq, color="#c4491d", linewidth=1.8, label="Buy and hold index")
    ax.axvline(7.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_xlabel("One-way cost (bps)")
    ax.set_ylabel("Test excess Sharpe")
    ax.set_title("Cost sensitivity on the locked test")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _regimes(result: dict[str, object], path: Path) -> Path:
    _style()
    inference = result["inference"]
    assert isinstance(inference, dict)
    regimes = inference["regimes"]
    assert isinstance(regimes, dict)
    rows = regimes["rows"]
    assert isinstance(rows, list)
    kept = [row for row in rows if int(row["n_days"]) >= 60]
    names = [f"{str(row['name']).replace('_', ' ')} ({int(row['n_days'])})" for row in kept]
    strategy = [float(row["strategy"]["excess_sharpe"]) for row in kept]
    qqq = [float(row["qqq"]["excess_sharpe"]) for row in kept]
    y_pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.barh(y_pos - 0.18, strategy, height=0.36, color="#0f6f4a", label="Trend vol-target")
    ax.barh(y_pos + 0.18, qqq, height=0.36, color="#c4491d", label="QQQ")
    ax.set_yticks(y_pos, names)
    ax.axvline(0.0, color="#222222", linewidth=0.8)
    ax.set_xlabel("Excess Sharpe inside the regime")
    ax.set_title("Locked test, regime slices")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _history_equity(result: dict[str, object], path: Path, index_name: str) -> Path:
    _style()
    history = result["history"]
    assert isinstance(history, dict)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    frozen = history["frozen_rule"]
    assert isinstance(frozen, dict)
    _plot_named_curve(ax, frozen["curves"], "qqq", f"Buy and hold {index_name}", "#c4491d")
    proxy = history.get("proxy_lock")
    same_rule = isinstance(proxy, dict) and proxy.get("params") == frozen.get("params")
    label = (
        "Validation rule, also chosen on the 1992-1999 proxy"
        if same_rule
        else "Frozen validation rule"
    )
    _plot_named_curve(ax, frozen["curves"], "strategy", label, "#0f6f4a")
    if isinstance(proxy, dict) and not same_rule:
        _plot_named_curve(ax, proxy["curves"], "strategy", "Proxy-locked rule", "#1d4e89")
    ax.set_yscale("log")
    ax.set_title("Full history from the first valid signal")
    ax.set_ylabel("Equity (log scale)")
    ax.set_xlabel("Trading days")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _walk_forward_equity(result: dict[str, object], path: Path, index_name: str) -> Path:
    _style()
    history = result["history"]
    assert isinstance(history, dict)
    walk = history["walk_forward"]
    assert isinstance(walk, dict)
    curves = walk.get("curves")
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    if isinstance(curves, dict):
        _plot_named_curve(ax, curves, "qqq", f"Buy and hold {index_name}", "#c4491d")
        _plot_named_curve(ax, curves, "strategy", "Walk-forward rule", "#0f6f4a")
    ax.set_yscale("log")
    ax.set_title("Walk-forward out-of-sample equity")
    ax.set_ylabel("Equity (log scale)")
    ax.set_xlabel("Trading days since the first fold")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _subperiods(result: dict[str, object], path: Path, index_name: str) -> Path:
    _style()
    history = result["history"]
    assert isinstance(history, dict)
    frozen = history["frozen_rule"]
    assert isinstance(frozen, dict)
    rows = frozen["subperiods"]
    assert isinstance(rows, list)
    names = [str(row["name"]) for row in rows]
    strategy = [float(row["strategy"]["excess_sharpe"]) for row in rows]
    qqq = [float(row["qqq"]["excess_sharpe"]) for row in rows]
    x_pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ax.bar(x_pos - 0.18, strategy, width=0.36, color="#0f6f4a", label="Frozen validation rule")
    ax.bar(x_pos + 0.18, qqq, width=0.36, color="#c4491d", label=f"Buy and hold {index_name}")
    ax.set_xticks(x_pos, names, rotation=20, ha="right")
    ax.axhline(0.0, color="#222222", linewidth=0.8)
    ax.set_ylabel("Excess Sharpe")
    ax.set_title("Frozen rule by subperiod")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _plot_named_curve(ax: Axes, curves: object, key: str, label: str, color: str) -> None:
    assert isinstance(curves, dict)
    payload = curves[key]
    assert isinstance(payload, dict)
    equity = np.asarray(payload["equity"], dtype=float)
    ax.plot(range(len(equity)), equity, label=label, color=color, linewidth=1.6)
