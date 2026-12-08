from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.carry.config import load_config
from src.carry.fetch import ensure_panel
from src.carry.panel import load_panel, read_manifest
from src.carry.plots import save_figures
from src.carry.study import run_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the locked funding-carry evaluation.")
    parser.add_argument("--config", default="config/carry.toml")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    ensure_panel(config, bool(args.refresh))
    manifest = read_manifest(config.manifest_path)
    panel = load_panel(config)
    result = run_study(panel, config, manifest)
    payload = _convert(result)
    config.results_path.parent.mkdir(parents=True, exist_ok=True)
    config.results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    save_figures(payload, config.figure_dir)
    test = payload["test"]
    assert isinstance(test, dict)
    print(
        json.dumps(
            {
                "selected_params": payload["selected_params"],
                "validation": payload["selected_validation"],
                "test": {
                    name: {
                        "cagr": row["cagr"],
                        "excess_sharpe": row["excess_sharpe"],
                        "sharpe_ci": row["sharpe_ci"],
                        "max_drawdown": row["max_drawdown"],
                        "vol": row["vol"],
                        "time_in_market": row["time_in_market"],
                        "turnover_per_year": row["turnover_per_year"],
                        "forced_flats": row["forced_flats"],
                    }
                    for name, row in test.items()
                },
                "sharpe_difference": payload["sharpe_difference"],
                "cost_drag_cagr": payload["cost_drag_cagr"],
                "spells": payload["spells"],
                "tails": payload["tails"],
                "drawdown": payload["drawdown"],
                "data": {
                    "start": payload["data"]["start"],
                    "end": payload["data"]["end"],
                    "validation_start": payload["data"]["validation_start"],
                    "validation_end": payload["data"]["validation_end"],
                    "test_start": payload["data"]["test_start"],
                    "test_end": payload["data"]["test_end"],
                    "rows": payload["data"]["rows"],
                    "validation_funding": payload["data"]["validation_funding"],
                    "test_funding": payload["data"]["test_funding"],
                    "probes": payload["data"]["manifest"]["probes"],
                    "gaps": payload["data"]["manifest"]["gaps"],
                    "source": payload["data"]["manifest"]["source"],
                },
                "results": str(config.results_path),
            },
            indent=2,
        )
    )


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
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _convert(value.tolist())
    return value


if __name__ == "__main__":
    main()
