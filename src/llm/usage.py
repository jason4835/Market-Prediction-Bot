"""LLM call wrapper with usage tracking, cost estimation, and daily budget.

Every Claude call in the app goes through `track_messages_create()` so we
get a row in `llm_usage` for both successes and failures. Costs are derived
from configurable per-million-token rates in BotSettings.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.database import session_scope
from src.models import BotSettings, LLMUsage
from src.utils.logging import get_logger
from src.utils.time import local_now

log = get_logger(__name__)


class BudgetExceeded(RuntimeError):
    """Raised when block_llm_when_budget_exceeded is on and today's spend
    would push us over daily_llm_budget."""


def _today_window() -> tuple[datetime, datetime]:
    start = local_now().replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1)


def _cost_settings(db: Session) -> tuple[float, float, float, bool]:
    row = db.scalar(select(BotSettings).limit(1))
    if row is None:
        return 3.0, 15.0, 2.0, False
    return (
        float(row.input_cost_per_million_tokens),
        float(row.output_cost_per_million_tokens),
        float(row.daily_llm_budget),
        bool(row.block_llm_when_budget_exceeded),
    )


def estimate_cost(input_tokens: int, output_tokens: int, in_rate: float, out_rate: float) -> float:
    return (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate


def today_spend() -> float:
    start, end = _today_window()
    with session_scope() as db:
        total = db.scalar(
            select(func.coalesce(func.sum(LLMUsage.estimated_cost), 0.0)).where(
                LLMUsage.created_at >= start, LLMUsage.created_at < end
            )
        )
        return float(total or 0.0)


def check_budget_or_raise() -> None:
    """Called before a paid call. Raises BudgetExceeded if blocking is on
    and today's spend is already past the budget."""
    with session_scope() as db:
        in_rate, out_rate, budget, block = _cost_settings(db)
    if not block:
        return
    spent = today_spend()
    if spent >= budget:
        raise BudgetExceeded(
            f"Daily LLM budget reached: ${spent:.4f} / ${budget:.2f}. "
            f"Disable block_llm_when_budget_exceeded to override."
        )


def _log_usage(
    *,
    model: str,
    operation: str,
    input_tokens: int,
    output_tokens: int,
    success: bool,
    error_message: Optional[str] = None,
    market_id: Optional[int] = None,
    prediction_id: Optional[int] = None,
) -> None:
    try:
        with session_scope() as db:
            in_rate, out_rate, _budget, _block = _cost_settings(db)
            cost = estimate_cost(input_tokens, output_tokens, in_rate, out_rate)
            db.add(
                LLMUsage(
                    provider="anthropic",
                    model=model,
                    operation=operation,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                    estimated_cost=cost,
                    success=success,
                    error_message=(error_message[:1000] if error_message else None),
                    market_id=market_id,
                    prediction_id=prediction_id,
                )
            )
    except Exception as exc:
        log.warning("Failed to persist LLM usage row: %s", exc)


def track_messages_create(
    client,
    *,
    model: str,
    operation: str,
    market_id: Optional[int] = None,
    prediction_id: Optional[int] = None,
    **kwargs,
):
    """Wrap `client.messages.create(**kwargs)` with usage logging + budget gate.

    Returns the raw anthropic response on success. Re-raises on failure
    (after logging a usage row marked success=False).
    """
    check_budget_or_raise()
    try:
        msg = client.messages.create(model=model, **kwargs)
        usage = getattr(msg, "usage", None)
        in_tokens = getattr(usage, "input_tokens", 0) if usage is not None else 0
        out_tokens = getattr(usage, "output_tokens", 0) if usage is not None else 0
        _log_usage(
            model=model,
            operation=operation,
            input_tokens=int(in_tokens or 0),
            output_tokens=int(out_tokens or 0),
            success=True,
            market_id=market_id,
            prediction_id=prediction_id,
        )
        return msg
    except Exception as exc:
        _log_usage(
            model=model,
            operation=operation,
            input_tokens=0,
            output_tokens=0,
            success=False,
            error_message=str(exc),
            market_id=market_id,
            prediction_id=prediction_id,
        )
        raise
