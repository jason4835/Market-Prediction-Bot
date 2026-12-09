from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_market_figures(result: dict[str, object], figure_dir: Path) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _calibration(result, figure_dir / "market_calibration.png"),
        _brier(result, figure_dir / "market_brier_difference.png"),
        _pnl(result, figure_dir / "market_kelly_pnl.png"),
    ]
    study = result.get("forecast_study")
    if isinstance(study, dict) and isinstance(study.get("arms"), dict):
        paths.append(_arm_calibration(study, figure_dir / "market_arm_calibration.png"))
        paths.append(_arm_brier(study, figure_dir / "market_arm_brier.png"))
    return paths


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "font.size": 11,
        }
    )


def _calibration(result: dict[str, object], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.plot([0, 1], [0, 1], color="#c4491d", linewidth=1.0, label="Perfect calibration")
    market = result["market_vs_coin"]
    assert isinstance(market, dict)
    _draw_bins(ax, market.get("market_calibration"), "Market price", "#8a8f98")
    logistic = result["logistic"]
    if isinstance(logistic, dict) and logistic.get("n"):
        _draw_bins(ax, logistic.get("calibration"), "Walk-forward logistic", "#1d4e89")
    claude = result.get("claude")
    if isinstance(claude, dict) and claude.get("n"):
        _draw_bins(ax, claude.get("calibration"), "Claude", "#0f6f4a")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability after the training-data cutoff")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _draw_bins(ax: plt.Axes, rows: object, label: str, color: str) -> None:
    if not isinstance(rows, list):
        return
    xs = []
    ys = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("n"):
            continue
        if row.get("predicted") is None or row.get("actual") is None:
            continue
        xs.append(float(row["predicted"]))
        ys.append(float(row["actual"]))
    if xs:
        ax.plot(xs, ys, marker="o", color=color, label=label, linewidth=1.6)


def _brier(result: dict[str, object], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    market = result["market_vs_coin"]
    logistic = result["logistic"]
    assert isinstance(market, dict)
    labels = ["Market minus coin"]
    diffs = [float(market["brier_difference_market_minus_coin"]["difference"])]
    lows = [float(market["brier_difference_market_minus_coin"]["low"])]
    highs = [float(market["brier_difference_market_minus_coin"]["high"])]
    if isinstance(logistic, dict) and logistic.get("n"):
        block = logistic["brier_difference_model_minus_market"]
        assert isinstance(block, dict)
        labels.append("Logistic minus market")
        diffs.append(float(block["difference"]))
        lows.append(float(block["low"]))
        highs.append(float(block["high"]))
    claude = result.get("claude")
    if isinstance(claude, dict) and claude.get("n"):
        block = claude["brier_difference_model_minus_market"]
        assert isinstance(block, dict)
        labels.append("Claude minus market")
        diffs.append(float(block["difference"]))
        lows.append(float(block["low"]))
        highs.append(float(block["high"]))
    xpos = np.arange(len(labels))
    yerr = np.vstack([np.array(diffs) - np.array(lows), np.array(highs) - np.array(diffs)])
    colors = ["#8a8f98", "#1d4e89", "#0f6f4a"]
    ax.bar(xpos, diffs, color=colors[: len(labels)], width=0.55)
    ax.errorbar(xpos, diffs, yerr=yerr, fmt="none", ecolor="#222222", capsize=6, linewidth=1.2)
    ax.axhline(0.0, color="#222222", linewidth=0.8)
    ax.set_xticks(xpos, labels)
    ax.set_ylabel("Brier difference (negative is better)")
    ax.set_title("Paired bootstrap 95 percent interval")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _arm_calibration(study: dict[str, object], path: Path) -> Path:
    _style()
    arms = study.get("arms")
    assert isinstance(arms, dict)
    names = [name for name, block in arms.items() if isinstance(block, dict) and block.get("n")]
    if not names:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.set_axis_off()
        ax.set_title("No common-sample arm yet")
        fig.savefig(path, dpi=140)
        plt.close(fig)
        return path
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False)
    flat = list(axes.ravel())
    for ax, name in zip(flat, names, strict=False):
        block = arms[name]
        assert isinstance(block, dict)
        ax.plot([0, 1], [0, 1], color="#c4491d", linewidth=1.0)
        _draw_bins(ax, block.get("calibration"), name, "#0f6f4a")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(name)
        ax.legend(frameon=False, fontsize=8)
    for ax in flat[len(names) :]:
        ax.set_axis_off()
    fig.suptitle("Calibration by prompt arm, common contracts")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _arm_brier(study: dict[str, object], path: Path) -> Path:
    _style()
    arms = study.get("arms")
    assert isinstance(arms, dict)
    labels = []
    diffs = []
    lows = []
    highs = []
    for name, block in arms.items():
        if not isinstance(block, dict) or not block.get("n"):
            continue
        gap = block.get("vs_market")
        if not isinstance(gap, dict):
            continue
        labels.append(name)
        diffs.append(float(gap["difference"]))
        lows.append(float(gap["low"]))
        highs.append(float(gap["high"]))
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    if labels:
        xpos = np.arange(len(labels))
        yerr = np.vstack([np.array(diffs) - np.array(lows), np.array(highs) - np.array(diffs)])
        ax.bar(xpos, diffs, color="#1d4e89", width=0.62)
        ax.errorbar(xpos, diffs, yerr=yerr, fmt="none", ecolor="#222222", capsize=4, linewidth=1.0)
        ax.set_xticks(xpos, labels, rotation=20, ha="right")
    ax.axhline(0.0, color="#222222", linewidth=0.8)
    ax.set_ylabel("Brier minus the market (negative is better)")
    ax.set_title("Cluster bootstrap 95 percent interval by date and category")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _pnl(result: dict[str, object], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    kelly = result["kelly"]
    assert isinstance(kelly, dict)
    logistic = kelly["logistic_shrunk"]
    coin = kelly["coin_flip"]
    assert isinstance(logistic, dict) and isinstance(coin, dict)
    ax.plot(
        logistic["equity"], color="#1d4e89", linewidth=1.5, label="Logistic, shrunk, quarter Kelly"
    )
    claude = kelly.get("claude_shrunk")
    if (
        isinstance(claude, dict)
        and isinstance(claude.get("equity"), list)
        and len(claude["equity"]) > 1
    ):
        ax.plot(
            claude["equity"], color="#0f6f4a", linewidth=1.7, label="Claude, shrunk, quarter Kelly"
        )
    ax.plot(coin["equity"], color="#b08900", linewidth=1.4, label="Coin flip, same costs and Kelly")
    ax.axhline(1.0, color="#8a8f98", linewidth=1.2, label="Trust the market, no trade")
    ax.set_xlabel("Forecast order, with open bets settled at the end")
    ax.set_ylabel("Bankroll")
    ax.set_title("Paper bankroll after fees and the spread")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
