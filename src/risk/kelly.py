from __future__ import annotations


def full_kelly(p: float, price: float) -> float:
    """Full Kelly fraction of bankroll for a binary contract bought at `price`.

    Payout odds: b = (1 - price) / price (win 1/price-1 per unit cost; lose 1).
    f* = (p*b - q) / b, clamped to [0, 1].
    """
    if price <= 0.0 or price >= 1.0:
        return 0.0
    b = (1.0 - price) / price
    q = 1.0 - p
    f = (p * b - q) / b
    return max(0.0, min(1.0, f))


def quarter_kelly(p: float, price: float) -> float:
    return 0.25 * full_kelly(p, price)
