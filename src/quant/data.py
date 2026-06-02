"""EOD equity data — free, keyless, via Yahoo's chart endpoint.

This is the same source yfinance wraps; we hit it directly with httpx so we
carry no extra dependency and stay in control of caching/retries. Adjusted
close (splits + dividends) is used everywhere so total-return math is correct
for dividend payers and bond ETFs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
import numpy as np

from src.utils.logging import get_logger

log = get_logger(__name__)

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
_UA = {"User-Agent": "Mozilla/5.0 (compatible; pmbot/1.0)"}


@dataclass
class PricePanel:
    """Aligned adjusted-close matrix for a universe.

    dates:   list[int]            unix day timestamps (length T)
    tickers: list[str]            length N
    prices:  np.ndarray (T, N)    forward-filled adjclose; NaN before inception
    """

    dates: list[int]
    tickers: list[str]
    prices: np.ndarray

    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.tickers)

    def returns(self) -> np.ndarray:
        r = np.zeros_like(self.prices)
        r[1:] = self.prices[1:] / self.prices[:-1] - 1.0
        return np.nan_to_num(r)


def fetch_series(ticker: str, period1: int, period2: int, client: httpx.Client) -> dict[int, float]:
    """Return {unix_day: adjclose} for one ticker. Empty dict on failure."""
    try:
        resp = client.get(
            CHART_URL.format(ticker=ticker),
            params={"period1": period1, "period2": period2, "interval": "1d", "events": "div,split"},
            headers=_UA,
        )
        resp.raise_for_status()
        result = resp.json()["chart"]["result"][0]
        ts = result["timestamp"]
        adj = result["indicators"]["adjclose"][0]["adjclose"]
        return {int(u): float(p) for u, p in zip(ts, adj) if p is not None}
    except Exception as exc:
        log.warning("Yahoo fetch failed for %s: %s", ticker, exc)
        return {}


def fetch_panel(tickers: list[str], years: float = 20.0, anchor: str = "SPY") -> PricePanel:
    """Fetch and align an adjusted-close panel for the universe.

    The trading-day axis is taken from `anchor` (SPY by default — the most
    complete series). Each ticker is forward-filled onto that axis and left
    NaN before its inception, so the strategy's history checks work naturally.
    """
    now = int(time.time())
    period1 = now - int(years * 365.25 * 86400)
    uniq = list(dict.fromkeys([anchor] + tickers))  # ensure anchor present, dedupe

    series: dict[str, dict[int, float]] = {}
    with httpx.Client(timeout=25.0) as client:
        for t in uniq:
            series[t] = fetch_series(t, period1, now, client)

    if not series.get(anchor):
        # Fall back to the first ticker that returned data as the axis.
        for t in uniq:
            if series.get(t):
                anchor = t
                break

    axis = sorted(series.get(anchor, {}).keys())
    if not axis:
        return PricePanel([], tickers, np.zeros((0, len(tickers))))

    final_tickers = [t for t in tickers]  # preserve requested order
    P = np.full((len(axis), len(final_tickers)), np.nan)
    for j, t in enumerate(final_tickers):
        s = series.get(t, {})
        last = np.nan
        for i, d in enumerate(axis):
            if d in s:
                last = s[d]
            P[i, j] = last
    log.info("Quant data: %d tickers x %d trading days", len(final_tickers), len(axis))
    return PricePanel(axis, final_tickers, P)
