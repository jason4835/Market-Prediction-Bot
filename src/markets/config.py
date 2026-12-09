from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MarketStudyConfig:
    horizon_hours: int
    max_price_age_hours: int
    min_yes_price: float
    max_yes_price: float
    min_volume: float
    max_spread: float
    assumed_half_spread: float
    kalshi_taker_multiplier: float
    polymarket_fee_rate: float
    min_edge: float
    kelly_fraction: float
    base_trust: float
    max_trust: float
    trust_sample_k: float
    confidence: float
    max_position_pct: float
    reliable_knowledge_cutoff: dt.date
    training_data_cutoff: dt.date
    bootstrap_draws: int
    bootstrap_seed: int
    logistic_alpha: float
    min_train: int
    polymarket_page_size: int
    polymarket_pages_per_month: int
    kalshi_pages: int
    kalshi_page_size: int
    max_per_category: int
    kalshi_series: tuple[str, ...]
    cache_path: Path
    llm_cache_path: Path
    results_path: Path
    figure_dir: Path
    model_id: str
    ablation_cache_path: Path
    article_cache_path: Path
    study_budget_usd: float
    consistency_k: int
    expand_target: int
    expand_max_share: float
    expand_polymarket_pages: int
    expand_kalshi_pages: int
    expand_kalshi_series: tuple[str, ...]


def load_market_config(path: Path | None = None) -> MarketStudyConfig:
    file_path = Path(path or "config/markets.toml")
    payload = tomllib.loads(file_path.read_text(encoding="utf-8"))
    root = Path.cwd()
    return MarketStudyConfig(
        horizon_hours=int(payload["horizon_hours"]),
        max_price_age_hours=int(payload["max_price_age_hours"]),
        min_yes_price=float(payload["min_yes_price"]),
        max_yes_price=float(payload["max_yes_price"]),
        min_volume=float(payload["min_volume"]),
        max_spread=float(payload["max_spread"]),
        assumed_half_spread=float(payload["assumed_half_spread"]),
        kalshi_taker_multiplier=float(payload["kalshi_taker_multiplier"]),
        polymarket_fee_rate=float(payload["polymarket_fee_rate"]),
        min_edge=float(payload["min_edge"]),
        kelly_fraction=float(payload["kelly_fraction"]),
        base_trust=float(payload["base_trust"]),
        max_trust=float(payload["max_trust"]),
        trust_sample_k=float(payload["trust_sample_k"]),
        confidence=float(payload["confidence"]),
        max_position_pct=float(payload["max_position_pct"]),
        reliable_knowledge_cutoff=dt.date.fromisoformat(payload["reliable_knowledge_cutoff"]),
        training_data_cutoff=dt.date.fromisoformat(payload["training_data_cutoff"]),
        bootstrap_draws=int(payload["bootstrap_draws"]),
        bootstrap_seed=int(payload["bootstrap_seed"]),
        logistic_alpha=float(payload["logistic_alpha"]),
        min_train=int(payload["min_train"]),
        polymarket_page_size=int(payload["polymarket_page_size"]),
        polymarket_pages_per_month=int(payload["polymarket_pages_per_month"]),
        kalshi_pages=int(payload["kalshi_pages"]),
        kalshi_page_size=int(payload["kalshi_page_size"]),
        max_per_category=int(payload["max_per_category"]),
        kalshi_series=tuple(str(item) for item in payload["kalshi_series"]),
        cache_path=root / str(payload["cache_path"]),
        llm_cache_path=root / str(payload["llm_cache_path"]),
        results_path=root / str(payload["results_path"]),
        figure_dir=root / str(payload["figure_dir"]),
        model_id=str(payload["model_id"]),
        ablation_cache_path=root / str(payload["ablation_cache_path"]),
        article_cache_path=root / str(payload["article_cache_path"]),
        study_budget_usd=float(payload["study_budget_usd"]),
        consistency_k=int(payload["consistency_k"]),
        expand_target=int(payload["expand_target"]),
        expand_max_share=float(payload["expand_max_share"]),
        expand_polymarket_pages=int(payload["expand_polymarket_pages"]),
        expand_kalshi_pages=int(payload["expand_kalshi_pages"]),
        expand_kalshi_series=tuple(str(item) for item in payload["expand_kalshi_series"]),
    )
