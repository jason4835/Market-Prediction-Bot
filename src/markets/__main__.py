from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.markets.ablate import run_ablations
from src.markets.articles import cache_articles, load_articles
from src.markets.claude_forecast import forecast_claude
from src.markets.config import load_market_config
from src.markets.expand import expand_resolved
from src.markets.fetch import fetch_resolved
from src.markets.plots import save_market_figures
from src.markets.study import run_market_study


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score resolved contracts against the market price."
    )
    parser.add_argument("--config", default="config/markets.toml")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--claude", action="store_true")
    parser.add_argument("--study", action="store_true")
    args = parser.parse_args()
    config = load_market_config(Path(args.config))
    if args.expand:
        rows = expand_resolved(config)
        config.cache_path.parent.mkdir(parents=True, exist_ok=True)
        config.cache_path.write_text(
            json.dumps(rows, indent=2, default=str) + "\n", encoding="utf-8"
        )
    elif args.refresh or not config.cache_path.exists():
        rows = fetch_resolved(config)
        config.cache_path.parent.mkdir(parents=True, exist_ok=True)
        config.cache_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    else:
        rows = json.loads(config.cache_path.read_text(encoding="utf-8"))
    if args.claude:
        forecast_claude(rows, config)
    article_payload: dict[str, Any] = {"articles": {}}
    ablation: dict[str, Any] = {}
    if args.study:
        from src.markets.balance import study_category

        labeled = []
        for row in rows:
            stamped = dict(row)
            stamped["category"] = study_category(str(row["question"]), str(row["id"]))
            labeled.append(stamped)
        article_payload = cache_articles(labeled, config.article_cache_path)
        ablation = run_ablations(labeled, config, article_payload)
    elif config.article_cache_path.exists():
        article_payload = load_articles(config.article_cache_path)
    if config.ablation_cache_path.exists():
        ablation = json.loads(config.ablation_cache_path.read_text(encoding="utf-8"))
    llm_rows: list[dict[str, Any]] = []
    if config.llm_cache_path.exists():
        llm_rows = list(
            json.loads(config.llm_cache_path.read_text(encoding="utf-8")).get("forecasts") or []
        )
    result = run_market_study(rows, config, llm_rows, ablation, article_payload)
    payload = _convert(result)
    config.results_path.parent.mkdir(parents=True, exist_ok=True)
    config.results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    save_market_figures(payload, config.figure_dir)
    dataset = payload["dataset"]
    market = payload["market_vs_coin"]
    logistic = payload["logistic"]
    kelly = payload["kelly"]
    print(
        json.dumps(
            {
                "n_after_cutoff": dataset["n_after_training_cutoff"],
                "n_training_window": dataset["n_inside_training_window"],
                "market_brier": market["market_brier"],
                "coin_brier": market["coin_brier"],
                "market_minus_coin": market["brier_difference_market_minus_coin"],
                "logistic_n": logistic.get("n"),
                "logistic_brier": logistic.get("brier"),
                "logistic_minus_market": logistic.get("brier_difference_model_minus_market"),
                "kelly_logistic": kelly["logistic_shrunk"]["final_bankroll"],
                "kelly_trades": kelly["logistic_shrunk"]["n_trades"],
                "kelly_coin": kelly["coin_flip"]["final_bankroll"],
                "claude_n": payload["claude"].get("n"),
                "claude_brier": payload["claude"].get("brier"),
                "claude_with_articles": payload["claude"].get("n_with_articles"),
                "claude_without_articles": payload["claude"].get("n_without_articles"),
                "kelly_claude": kelly["claude_shrunk"]["final_bankroll"],
                "kelly_claude_trades": kelly["claude_shrunk"]["n_trades"],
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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return _convert(value.tolist())
    return value


if __name__ == "__main__":
    main()
