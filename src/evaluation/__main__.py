from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.config import EvalConfig, load_config
from src.evaluation.history import run_history
from src.evaluation.panel import (
    PricePanel,
    align_csv,
    ensure_price_files,
    load_opens,
    load_panel,
    load_yield,
    risk_free_daily,
)
from src.evaluation.plots import save_figures
from src.evaluation.study import run_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the locked ETF evaluation and write figures.")
    parser.add_argument("--config", default="config/evaluation.toml")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    start = dt.date(1990, 1, 1)
    end = dt.date.today() + dt.timedelta(days=1)
    symbols = config.tickers + (config.yield_symbol, config.proxy_index, config.proxy_bond)
    sources = ensure_price_files(symbols, config.price_dir, start, end, args.refresh)
    panel = load_panel(config.tickers, config.price_dir, config.benchmark)
    yield_pct = load_yield(config.price_dir, config.yield_symbol, panel.dates)
    rf, rf_source = risk_free_daily(panel, yield_pct, config.cash_proxy)
    axis = [panel.date_at(index) for index in range(panel.length)]
    opens = load_opens(config.tickers, config.price_dir, axis)
    result = run_study(panel, rf, yield_pct, config, sources, rf_source, opens)
    result["history"] = _history(panel, rf, config, result, sources)
    payload = _convert(result)
    config.results_path.parent.mkdir(parents=True, exist_ok=True)
    config.results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    save_figures(payload, config.figure_dir, config.index, config.benchmark)
    test = payload["test"]
    selected = payload["selected_params"]
    forecast = payload["forecast"]
    print(
        json.dumps(
            {
                "selected_params": selected,
                "test_sharpe": {name: row["excess_sharpe"] for name, row in test.items()},
                "test_cagr": {name: row["cagr"] for name, row in test.items()},
                "test_drawdown": {name: row["max_drawdown"] for name, row in test.items()},
                "forecast_mae": forecast["mae"],
                "naive_mae": forecast["naive_mae"],
                "directional_accuracy": forecast["directional_accuracy"],
                "persistence_directional_accuracy": forecast["persistence_directional_accuracy"],
                "deflated_sharpe": payload["inference"]["deflated_sharpe"]["dsr"],
                "pbo": payload["inference"]["pbo"]["pbo"],
                "spa_validation_p": payload["inference"]["spa"]["validation"]["p_consistent"],
                "spa_test_p": payload["inference"]["spa"]["test"]["p_consistent"],
                "results": str(config.results_path),
            },
            indent=2,
        )
    )


def _history(
    panel: PricePanel,
    rf: np.ndarray,
    config: EvalConfig,
    result: dict[str, Any],
    sources: dict[str, str],
) -> dict[str, Any]:
    del sources
    axis = [panel.date_at(index) for index in range(panel.length)]
    proxy_file = config.price_dir / _file_name(config.proxy_bond)
    index_file = config.price_dir / _file_name(config.proxy_index)
    loaded_proxy = align_csv(proxy_file, axis)
    bond_proxy: np.ndarray | None = (
        loaded_proxy if int(np.isfinite(loaded_proxy).sum()) >= 100 else None
    )
    proxy_panel = None
    proxy_rates = None
    proxy_source = None
    if index_file.exists() and proxy_file.exists() and bond_proxy is not None:
        proxy_panel = load_panel(
            (config.proxy_index, config.proxy_bond), config.price_dir, config.proxy_index
        )
        proxy_yield = load_yield(config.price_dir, config.yield_symbol, proxy_panel.dates)
        proxy_rates, proxy_source = risk_free_daily(proxy_panel, proxy_yield, config.cash_proxy)
    selected = result["selected_params"]
    assert isinstance(selected, dict)
    history = run_history(
        panel,
        rf,
        config,
        {str(key): float(value) for key, value in selected.items()},
        bond_proxy,
        proxy_panel,
        proxy_rates,
    )
    history["proxy_rf_source"] = proxy_source
    return history


def _file_name(ticker: str) -> str:
    return ticker.replace("^", "") + ".csv"


def _convert(value: object) -> Any:
    if isinstance(value, dict):
        return {str(key): _convert(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_convert(item) for item in value]
    if isinstance(value, tuple):
        return [_convert(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _convert(value.tolist())
    return value


if __name__ == "__main__":
    main()
