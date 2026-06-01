from __future__ import annotations

from typing import Literal

Side = Literal["YES", "NO"]


def calculate_edge(estimated_probability: float, market_price: float) -> float:
    """Signed edge for the YES side. Use abs() if you want magnitude."""
    return estimated_probability - market_price


def pick_side(estimated_probability: float, market_price: float) -> Side:
    return "YES" if estimated_probability >= market_price else "NO"


def signed_edge_for_side(estimated_probability: float, market_price: float, side: Side) -> float:
    if side == "YES":
        return estimated_probability - market_price
    return (1.0 - estimated_probability) - (1.0 - market_price)


def half_spread(yes_price: float, no_price: float) -> float:
    """The implied round-trip cost of crossing the book, halved (we only cross
    once, on entry). yes+no should sum to ~1.0; the excess is the spread."""
    spread = max(0.0, (yes_price + no_price) - 1.0)
    return spread / 2.0


def net_edge_for_side(
    estimated_probability: float, yes_price: float, no_price: float, side: Side
) -> float:
    """Edge after transaction cost. We enter at the ask, so the realistic edge
    is the raw edge minus the half-spread we pay to cross. A 4% raw edge on a
    market with a 4% spread is really ~2% — this is what should be gated and
    sized on, not the midpoint edge."""
    raw = signed_edge_for_side(estimated_probability, yes_price, side)
    return raw - half_spread(yes_price, no_price)


def is_tradeable(edge_magnitude: float, confidence: float, min_edge: float, min_confidence: float) -> bool:
    return edge_magnitude >= min_edge and confidence >= min_confidence
