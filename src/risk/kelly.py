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


def fractional_kelly(p: float, price: float, fraction: float) -> float:
    """Kelly fraction scaled by `fraction`. Fractional Kelly is the standard
    defense against estimation error: if your probability is uncertain (and an
    LLM's always is), bet a fraction of full Kelly to cut variance and reduce
    the cost of being wrong. We scale `fraction` further by demonstrated trust
    so unproven signals bet tiny."""
    return max(0.0, min(1.0, fraction)) * full_kelly(p, price)
