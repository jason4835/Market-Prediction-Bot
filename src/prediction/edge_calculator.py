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


def is_tradeable(edge_magnitude: float, confidence: float, min_edge: float, min_confidence: float) -> bool:
    return edge_magnitude >= min_edge and confidence >= min_confidence
