from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.crypto.data import FundingQuote
from src.crypto.strategy import CarryParams, select_carry
from src.paper_trading.performance_metrics import (
    brier_score,
    max_drawdown,
    profit_factor,
)
from src.prediction.edge_calculator import half_spread, net_edge_for_side
from src.risk.kelly import fractional_kelly, full_kelly, quarter_kelly


def _quote(coin: str, apr: float) -> FundingQuote:
    return FundingQuote(coin, f"{coin}-USDT-SWAP", apr / (3 * 365), apr, None, 1.0)


def test_kelly_matches_the_binary_contract_formula() -> None:
    assert full_kelly(0.6, 0.5) == pytest.approx(0.2)
    assert quarter_kelly(0.6, 0.5) == pytest.approx(0.05)
    assert fractional_kelly(0.6, 0.5, 0.5) == pytest.approx(0.1)
    assert full_kelly(0.9, 0.0) == 0.0
    assert full_kelly(0.4, 0.5) == 0.0


def test_brier_and_drawdown_and_profit_factor() -> None:
    winner = SimpleNamespace(
        status="CLOSED", realized_pnl=1.0, side="YES", estimated_probability=0.7
    )
    assert brier_score([winner]) == pytest.approx(0.09)
    assert max_drawdown([1.0, 2.0, 1.0]) == pytest.approx(0.5)
    trades = [
        SimpleNamespace(realized_pnl=10.0),
        SimpleNamespace(realized_pnl=-4.0),
        SimpleNamespace(realized_pnl=-1.0),
    ]
    assert profit_factor(trades) == pytest.approx(2.0)


def test_net_edge_subtracts_half_the_spread() -> None:
    assert half_spread(0.52, 0.5) == pytest.approx(0.01)
    assert net_edge_for_side(0.6, 0.52, 0.5, "YES") == pytest.approx(0.07)
    assert net_edge_for_side(0.4, 0.52, 0.5, "NO") == pytest.approx(0.11)


def test_carry_keeps_a_held_coin_until_funding_fades() -> None:
    params = CarryParams(top_n=2, hurdle_apr=0.06, keep_frac=0.4, per_position_pct=0.25)
    quotes = [_quote("BTC", 0.03), _quote("ETH", 0.1), _quote("SOL", 0.07)]
    held = select_carry(quotes, params, held={"BTC"})
    assert set(held) == {"BTC", "ETH"}
    fresh = select_carry(quotes, params, held=set())
    assert "BTC" not in fresh
    assert set(fresh) == {"ETH", "SOL"}
