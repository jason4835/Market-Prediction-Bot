from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.utils.time import local_now


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class Market(Base):
    __tablename__ = "markets"
    __table_args__ = (UniqueConstraint("source", "external_id", name="uq_market_source_external"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    external_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    yes_price: Mapped[float] = mapped_column(Float, nullable=False)
    no_price: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    liquidity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    spread: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    opportunity_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False, index=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class ResearchBrief(Base):
    __tablename__ = "research_briefs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    bull_narrative: Mapped[str] = mapped_column(Text, default="", nullable=False)
    bear_narrative: Mapped[str] = mapped_column(Text, default="", nullable=False)
    sources_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)

    market: Mapped[Market] = relationship("Market")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    brief_id: Mapped[Optional[int]] = mapped_column(ForeignKey("research_briefs.id"), nullable=True)
    estimated_probability: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    reasoning_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    bull_case: Mapped[str] = mapped_column(Text, default="", nullable=False)
    bear_case: Mapped[str] = mapped_column(Text, default="", nullable=False)
    uncertainties_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    model: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False, index=True)
    initial_market_probability: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    # v2: calibration-shrunk probability actually used for edge/sizing, plus the
    # trust weight that produced it. estimated_probability stays RAW so that
    # calibration/Brier measure Claude's true skill, not the shrunk number.
    effective_probability: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    trust_weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)

    market: Mapped[Market] = relationship("Market")


class PaperTrade(Base):
    __tablename__ = "paper_trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    prediction_id: Mapped[Optional[int]] = mapped_column(ForeignKey("predictions.id"), nullable=True)
    side: Mapped[str] = mapped_column(String(4), nullable=False)  # YES / NO
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    current_price: Mapped[float] = mapped_column(Float, nullable=False)
    exit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    estimated_probability: Mapped[float] = mapped_column(Float, nullable=False)
    market_probability: Mapped[float] = mapped_column(Float, nullable=False)
    edge: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    size: Mapped[float] = mapped_column(Float, nullable=False)  # dollars committed
    unrealized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="OPEN", nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False, index=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)
    closed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    market: Mapped[Market] = relationship("Market")


class PaperAccount(Base):
    __tablename__ = "paper_account"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    starting_balance: Mapped[float] = mapped_column(Float, nullable=False)
    current_balance: Mapped[float] = mapped_column(Float, nullable=False)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    unrealized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    daily_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    peak_balance: Mapped[float] = mapped_column(Float, nullable=False)
    max_drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_updated: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)

    # Baseline equity at the start of the current LOCAL day; daily_pnl is computed
    # as (current_balance - daily_baseline_balance) so it includes unrealized.
    daily_baseline_balance: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    daily_baseline_date: Mapped[str] = mapped_column(String(10), default="", nullable=False)


class PerformanceSnapshot(Base):
    __tablename__ = "performance_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    balance: Mapped[float] = mapped_column(Float, nullable=False)
    win_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    profit_factor: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sharpe: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    open_positions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_exposure: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    taken_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class BotSettings(Base):
    __tablename__ = "settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    bot_paused: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    scan_interval_minutes: Mapped[int] = mapped_column(Integer, default=15, nullable=False)
    max_markets_to_research: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    min_edge: Mapped[float] = mapped_column(Float, default=0.04, nullable=False)
    min_confidence: Mapped[float] = mapped_column(Float, default=0.6, nullable=False)
    starting_balance: Mapped[float] = mapped_column(Float, default=10_000.0, nullable=False)
    max_position_pct: Mapped[float] = mapped_column(Float, default=0.05, nullable=False)
    max_total_exposure_pct: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    max_concurrent_positions: Mapped[int] = mapped_column(Integer, default=15, nullable=False)
    daily_loss_limit_pct: Mapped[float] = mapped_column(Float, default=0.15, nullable=False)
    max_drawdown_pct: Mapped[float] = mapped_column(Float, default=0.08, nullable=False)

    # Watchlist thresholds (softer than trade thresholds; informational only)
    watchlist_min_edge: Mapped[float] = mapped_column(Float, default=0.015, nullable=False)
    watchlist_confidence_threshold: Mapped[float] = mapped_column(Float, default=0.45, nullable=False)
    watchlist_expiration_hours: Mapped[int] = mapped_column(Integer, default=24, nullable=False)

    # Skip re-generating briefs / predictions for a market within this window.
    cooldown_minutes: Mapped[int] = mapped_column(Integer, default=60, nullable=False)

    last_cycle_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    api_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)  # placeholder

    # v1.5 LLM cost controls
    daily_llm_budget: Mapped[float] = mapped_column(Float, default=2.00, nullable=False)
    input_cost_per_million_tokens: Mapped[float] = mapped_column(Float, default=3.00, nullable=False)
    output_cost_per_million_tokens: Mapped[float] = mapped_column(Float, default=15.00, nullable=False)
    block_llm_when_budget_exceeded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # v1.6 — scale-in support. When True, the bot can ADD to an existing
    # same-side position on a market if the new entry's edge is materially
    # better than the best existing entry's edge. Opposite-side stacking on
    # the same market is still always blocked (no accidental hedging-flat).
    allow_scale_in: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    scale_in_min_edge_improvement: Mapped[float] = mapped_column(Float, default=0.05, nullable=False)
    max_positions_per_market: Mapped[int] = mapped_column(Integer, default=3, nullable=False)

    # v3 — quant equities strategy (paper)
    quant_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    quant_starting_balance: Mapped[float] = mapped_column(Float, default=10_000.0, nullable=False)
    quant_top_n: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    quant_cost_bps: Mapped[float] = mapped_column(Float, default=5.0, nullable=False)
    quant_universe: Mapped[str] = mapped_column(Text, default="", nullable=False)  # blank = strategy default
    # Strategy selection: "tvtrend" (validated winner) or "tfcsm" (defensive momentum)
    quant_strategy: Mapped[str] = mapped_column(String(16), default="tvtrend", nullable=False)
    quant_index: Mapped[str] = mapped_column(String(16), default="QQQ", nullable=False)
    quant_bond: Mapped[str] = mapped_column(String(16), default="IEF", nullable=False)
    quant_vol_target: Mapped[float] = mapped_column(Float, default=0.16, nullable=False)
    quant_vol_cap: Mapped[float] = mapped_column(Float, default=2.0, nullable=False)

    # v4 — crypto funding-rate carry
    crypto_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    crypto_starting_balance: Mapped[float] = mapped_column(Float, default=10_000.0, nullable=False)
    crypto_top_n: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    crypto_hurdle_apr: Mapped[float] = mapped_column(Float, default=0.06, nullable=False)
    crypto_per_position_pct: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    crypto_fee_bps: Mapped[float] = mapped_column(Float, default=3.0, nullable=False)
    crypto_universe: Mapped[str] = mapped_column(Text, default="", nullable=False)

    # v1.6.1 — block extreme-price markets to avoid the "dead market" trap:
    # a finished event still showing as active on Polymarket sits at
    # yes_price near 0 or 1 while waiting for resolution. Claude reads the
    # news, sees the outcome, predicts 0.95, edge looks massive, bot
    # gleefully buys 480k contracts at 0.001¢. These bounds skip both tails.
    min_yes_price: Mapped[float] = mapped_column(Float, default=0.05, nullable=False)
    max_yes_price: Mapped[float] = mapped_column(Float, default=0.95, nullable=False)

    # v2 — calibration shrinkage + sizing discipline
    base_kelly_fraction: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    base_trust_weight: Mapped[float] = mapped_column(Float, default=0.35, nullable=False)
    max_trust_weight: Mapped[float] = mapped_column(Float, default=0.85, nullable=False)
    trust_sample_k: Mapped[float] = mapped_column(Float, default=20.0, nullable=False)
    # Categories with >= this many resolved predictions AND realized Brier worse
    # than coin-flip get auto-skipped — demonstrated negative skill.
    category_skip_min_resolved: Mapped[int] = mapped_column(Integer, default=15, nullable=False)
    # Cross-platform divergence: minimum |price gap| to flag as a signal.
    divergence_min_gap: Mapped[float] = mapped_column(Float, default=0.05, nullable=False)


class WatchlistSignal(Base):
    __tablename__ = "watchlist_signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    market_title: Mapped[str] = mapped_column(Text, nullable=False)
    platform: Mapped[str] = mapped_column(String(32), nullable=False)
    side: Mapped[str] = mapped_column(String(4), nullable=False)  # YES / NO
    market_probability: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_probability: Mapped[float] = mapped_column(Float, nullable=False)
    edge: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bullish_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    bearish_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    reasoning_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    skip_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="ACTIVE", nullable=False, index=True)
    promoted_to_trade: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    paper_trade_id: Mapped[Optional[int]] = mapped_column(ForeignKey("paper_trades.id"), nullable=True)
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False, index=True)


# ---------- v1.5 analytics tables ----------


class PredictionResult(Base):
    __tablename__ = "prediction_results"
    __table_args__ = (UniqueConstraint("prediction_id", name="uq_prediction_result_pred"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), nullable=False, index=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    resolved_outcome: Mapped[str] = mapped_column(String(4), nullable=False)  # YES / NO
    was_correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    predicted_probability: Mapped[float] = mapped_column(Float, nullable=False)
    market_probability_at_prediction: Mapped[float] = mapped_column(Float, nullable=False)
    realized_edge: Mapped[float] = mapped_column(Float, nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False, index=True)
    resolution_source: Mapped[str] = mapped_column(String(32), default="market_price_proxy", nullable=False)
    resolution_delay_hours: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    resolved_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class ResearchSource(Base):
    __tablename__ = "research_sources"
    __table_args__ = (UniqueConstraint("url", name="uq_research_source_url"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="rss", nullable=False)  # rss / espn / other
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class SourceMention(Base):
    __tablename__ = "source_mentions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("research_sources.id"), nullable=False, index=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    research_brief_id: Mapped[int] = mapped_column(ForeignKey("research_briefs.id"), nullable=False, index=True)
    prediction_id: Mapped[Optional[int]] = mapped_column(ForeignKey("predictions.id"), nullable=True)
    article_title: Mapped[str] = mapped_column(Text, default="", nullable=False)
    article_url: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    article_published_at: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sentiment: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class SourcePerformance(Base):
    __tablename__ = "source_performance"
    __table_args__ = (UniqueConstraint("source_id", "category", name="uq_source_perf_source_cat"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("research_sources.id"), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), default="other", nullable=False)
    total_mentions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    linked_predictions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    resolved_predictions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    correct_predictions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_brier: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_edge: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_market_drift_1h: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_market_drift_4h: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_market_drift_24h: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    profitability_proxy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class LLMUsage(Base):
    __tablename__ = "llm_usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(32), default="anthropic", nullable=False)
    model: Mapped[str] = mapped_column(String(64), default="", nullable=False, index=True)
    operation: Mapped[str] = mapped_column(String(32), default="other", nullable=False, index=True)
    market_id: Mapped[Optional[int]] = mapped_column(ForeignKey("markets.id"), nullable=True)
    prediction_id: Mapped[Optional[int]] = mapped_column(ForeignKey("predictions.id"), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    success: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)


class PredictionDrift(Base):
    __tablename__ = "prediction_drifts"
    __table_args__ = (
        UniqueConstraint("prediction_id", "checkpoint_label", name="uq_drift_pred_checkpoint"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), nullable=False, index=True)
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    initial_market_probability: Mapped[float] = mapped_column(Float, nullable=False)
    current_market_probability: Mapped[float] = mapped_column(Float, nullable=False)
    drift_absolute: Mapped[float] = mapped_column(Float, nullable=False)
    drift_signed: Mapped[float] = mapped_column(Float, nullable=False)
    hours_since_prediction: Mapped[float] = mapped_column(Float, nullable=False)
    checkpoint_label: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    captured_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class MarketDivergence(Base):
    """A detected cross-platform price gap for the same (or near-same) event.

    This is the highest-quality edge signal in the system: when Kalshi and
    Polymarket price the same outcome differently, that gap is structural
    mispricing, not a forecast. The cheap leg is the trade candidate; we boost
    it to the front of the research queue.
    """

    __tablename__ = "market_divergences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    market_a_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    market_b_id: Mapped[int] = mapped_column(ForeignKey("markets.id"), nullable=False, index=True)
    source_a: Mapped[str] = mapped_column(String(32), nullable=False)
    source_b: Mapped[str] = mapped_column(String(32), nullable=False)
    question_a: Mapped[str] = mapped_column(Text, nullable=False)
    question_b: Mapped[str] = mapped_column(Text, nullable=False)
    yes_price_a: Mapped[float] = mapped_column(Float, nullable=False)
    yes_price_b: Mapped[float] = mapped_column(Float, nullable=False)
    gap: Mapped[float] = mapped_column(Float, nullable=False, index=True)  # |a - b|
    similarity: Mapped[float] = mapped_column(Float, nullable=False)  # 0-1 fuzzy match
    cheaper_source: Mapped[str] = mapped_column(String(32), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)


# ============================================================================
# Quant equities side — paper trading of the TFCSM momentum strategy
# ============================================================================


class StockAccount(Base):
    """Single-row paper account for the equities strategy, separate from the
    prediction-market PaperAccount."""

    __tablename__ = "stock_account"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    starting_balance: Mapped[float] = mapped_column(Float, nullable=False)
    cash: Mapped[float] = mapped_column(Float, nullable=False)
    equity: Mapped[float] = mapped_column(Float, nullable=False)  # cash + holdings MV
    invested: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    unrealized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    peak_equity: Mapped[float] = mapped_column(Float, nullable=False)
    max_drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    paper_start_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_rebalance_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_updated: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class StockPosition(Base):
    __tablename__ = "stock_positions"
    __table_args__ = (UniqueConstraint("ticker", name="uq_stock_position_ticker"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    shares: Mapped[float] = mapped_column(Float, nullable=False)
    avg_price: Mapped[float] = mapped_column(Float, nullable=False)
    current_price: Mapped[float] = mapped_column(Float, nullable=False)
    target_weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    market_value: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    unrealized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    opened_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class StockTrade(Base):
    __tablename__ = "stock_trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    side: Mapped[str] = mapped_column(String(4), nullable=False)  # BUY / SELL
    shares: Mapped[float] = mapped_column(Float, nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    cost: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    reason: Mapped[str] = mapped_column(String(64), default="rebalance", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)


class StockEquitySnapshot(Base):
    __tablename__ = "stock_equity_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    equity: Mapped[float] = mapped_column(Float, nullable=False)
    cash: Mapped[float] = mapped_column(Float, nullable=False)
    invested: Mapped[float] = mapped_column(Float, nullable=False)
    drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    taken_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)


class StockSignal(Base):
    """Latest computed signal set (one row per ticker per rebalance)."""

    __tablename__ = "stock_signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    rebalance_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    momentum_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    vol_annual: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    above_sma: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    abs_momentum: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    eligible: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    selected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)


class BacktestResult(Base):
    __tablename__ = "backtest_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    start_ts: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_ts: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    n_days: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_turnover: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cagr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    vol: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sharpe: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sortino: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    calmar: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    oos_cagr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    oos_sharpe: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    bench_cagr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    bench_sharpe: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    bench_max_drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    curve_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)


# ============================================================================
# Crypto funding-rate carry — delta-neutral harvest (paper)
# ============================================================================


class CryptoAccount(Base):
    __tablename__ = "crypto_account"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    starting_balance: Mapped[float] = mapped_column(Float, nullable=False)
    cash: Mapped[float] = mapped_column(Float, nullable=False)
    equity: Mapped[float] = mapped_column(Float, nullable=False)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fees_paid: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    peak_equity: Mapped[float] = mapped_column(Float, nullable=False)
    max_drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    paper_start_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_rebalance_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_updated: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class CryptoCarryPosition(Base):
    __tablename__ = "crypto_positions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    coin: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    inst_id: Mapped[str] = mapped_column(String(32), nullable=False)
    notional: Mapped[float] = mapped_column(Float, nullable=False)
    entry_funding_apr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    current_funding_apr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    accrued_funding: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fees: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status: Mapped[str] = mapped_column(String(8), default="OPEN", nullable=False, index=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)
    last_accrual_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    closed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class CryptoFundingSnapshot(Base):
    """Latest funding board — one row per coin, refreshed each run."""

    __tablename__ = "crypto_funding_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    coin: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    inst_id: Mapped[str] = mapped_column(String(32), nullable=False)
    funding_rate: Mapped[float] = mapped_column(Float, nullable=False)  # per 8h
    funding_apr: Mapped[float] = mapped_column(Float, nullable=False)
    mark_price: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    next_funding_time: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    selected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    taken_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False)


class CryptoEquitySnapshot(Base):
    __tablename__ = "crypto_equity_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    equity: Mapped[float] = mapped_column(Float, nullable=False)
    cash: Mapped[float] = mapped_column(Float, nullable=False)
    n_positions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    taken_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)


class CryptoTrade(Base):
    __tablename__ = "crypto_trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    coin: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(8), nullable=False)  # OPEN / CLOSE
    notional: Mapped[float] = mapped_column(Float, nullable=False)
    funding_apr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fee: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)


class CryptoBacktestResult(Base):
    __tablename__ = "crypto_backtest_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    n_periods: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    apr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    vol: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sharpe: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_drawdown: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    pct_periods_positive: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    start_ts: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_ts: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    curve_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=local_now, nullable=False, index=True)
