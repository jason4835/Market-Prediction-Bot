from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
STOOQ_CSV = "https://stooq.com/q/d/l/?s={symbol}&i=d"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; market-prediction-bot/1.0)"}


@dataclass
class PricePanel:
    dates: np.ndarray
    tickers: tuple[str, ...]
    prices: np.ndarray

    @property
    def length(self) -> int:
        return int(self.dates.shape[0])

    def column(self, ticker: str) -> np.ndarray:
        return self.prices[:, self.tickers.index(ticker)]

    def date_at(self, index: int) -> dt.date:
        value = self.dates[index]
        if isinstance(value, dt.datetime):
            return value.date()
        if isinstance(value, dt.date):
            return value
        return dt.date.fromisoformat(str(value)[:10])

    def index_on_or_after(self, day: dt.date) -> int:
        for i in range(self.length):
            if self.date_at(i) >= day:
                return i
        return self.length

    def index_on_or_before(self, day: dt.date) -> int:
        found = -1
        for i in range(self.length):
            if self.date_at(i) <= day:
                found = i
            else:
                break
        return found


def simple_returns(prices: np.ndarray) -> np.ndarray:
    returns = np.full(prices.shape, np.nan, dtype=float)
    previous = prices[:-1]
    current = prices[1:]
    valid = np.isfinite(previous) & np.isfinite(current) & (previous > 0)
    stepped = np.full(current.shape, np.nan, dtype=float)
    stepped[valid] = current[valid] / previous[valid] - 1.0
    returns[1:] = stepped
    return returns


def _yahoo_rows(
    ticker: str, start: dt.date, end: dt.date, client: httpx.Client
) -> list[tuple[dt.date, float]]:
    period1 = int(dt.datetime(start.year, start.month, start.day, tzinfo=dt.UTC).timestamp())
    period2 = int(dt.datetime(end.year, end.month, end.day, tzinfo=dt.UTC).timestamp())
    response = client.get(
        YAHOO_CHART.format(ticker=ticker),
        params={
            "period1": period1,
            "period2": period2,
            "interval": "1d",
            "events": "div,split",
        },
        headers=_HEADERS,
    )
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    stamps = result["timestamp"]
    closes = result["indicators"]["adjclose"][0]["adjclose"]
    rows: list[tuple[dt.date, float]] = []
    for stamp, price in zip(stamps, closes):
        if price is None:
            continue
        day = dt.datetime.fromtimestamp(int(stamp), tz=dt.UTC).date()
        rows.append((day, float(price)))
    return rows


def _stooq_symbol(ticker: str) -> str:
    if ticker.startswith("^"):
        return ticker[1:].lower() + ".us"
    return ticker.lower() + ".us"


def _stooq_rows(
    ticker: str, start: dt.date, end: dt.date, client: httpx.Client
) -> list[tuple[dt.date, float]]:
    response = client.get(STOOQ_CSV.format(symbol=_stooq_symbol(ticker)), headers=_HEADERS)
    response.raise_for_status()
    rows: list[tuple[dt.date, float]] = []
    reader = csv.DictReader(response.text.splitlines())
    for record in reader:
        if not record.get("Date") or not record.get("Close"):
            continue
        day = dt.date.fromisoformat(record["Date"])
        if day < start or day > end:
            continue
        close = float(record["Close"])
        if close <= 0:
            continue
        rows.append((day, close))
    return rows


def download_series(
    ticker: str, start: dt.date, end: dt.date
) -> tuple[list[tuple[dt.date, float]], str]:
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        try:
            rows = _yahoo_rows(ticker, start, end, client)
            if len(rows) > 100:
                return (rows, "yahoo_chart_adjclose")
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            rows = []
        rows = _stooq_rows(ticker, start, end, client)
        if len(rows) < 100:
            raise RuntimeError(f"no price history for {ticker}")
        return (rows, "stooq_close")


def _write_csv(path: Path, rows: list[tuple[dt.date, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "adj_close"])
        for day, price in rows:
            writer.writerow([day.isoformat(), f"{price:.8f}"])


def _read_csv(path: Path) -> list[tuple[dt.date, float]]:
    rows: list[tuple[dt.date, float]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            rows.append((dt.date.fromisoformat(record["date"]), float(record["adj_close"])))
    return rows


def _file_name(ticker: str) -> str:
    return ticker.replace("^", "") + ".csv"


def ensure_price_files(
    tickers: tuple[str, ...],
    price_dir: Path,
    start: dt.date,
    end: dt.date,
    refresh: bool,
) -> dict[str, str]:
    price_dir.mkdir(parents=True, exist_ok=True)
    sources: dict[str, str] = {}
    manifest_path = price_dir / "manifest.json"
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for ticker in tickers:
        path = price_dir / _file_name(ticker)
        if path.exists() and (not refresh):
            sources[ticker] = str(manifest.get(ticker, "cached_csv"))
            continue
        rows, source = download_series(ticker, start, end)
        _write_csv(path, rows)
        sources[ticker] = source
        manifest[ticker] = source
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return sources


def _align(rows: list[tuple[dt.date, float]], axis: list[dt.date]) -> np.ndarray:
    lookup = {day: price for day, price in rows}
    values = np.full(len(axis), np.nan, dtype=float)
    last = np.nan
    for i, day in enumerate(axis):
        if day in lookup:
            last = lookup[day]
        values[i] = last
    return values


def load_panel(tickers: tuple[str, ...], price_dir: Path, anchor: str) -> PricePanel:
    series = {ticker: _read_csv(price_dir / _file_name(ticker)) for ticker in tickers}
    anchor_days = [day for day, _ in series[anchor]]
    axis = sorted(set(anchor_days))
    prices = np.column_stack([_align(series[ticker], axis) for ticker in tickers])
    dates = np.array(axis, dtype=object)
    return PricePanel(dates=dates, tickers=tickers, prices=prices)


def load_opens(tickers: tuple[str, ...], price_dir: Path, axis: list[dt.date]) -> np.ndarray | None:
    columns = []
    found = False
    for ticker in tickers:
        path = price_dir / _file_name(ticker)
        rows = _read_open_rows(path)
        if rows:
            found = True
        columns.append(_align(rows, axis))
    if not found:
        return None
    return np.column_stack(columns)


def align_csv(path: Path, axis: list[dt.date]) -> np.ndarray:
    if not path.exists():
        return np.full(len(axis), np.nan, dtype=float)
    return _align(_read_csv(path), axis)


def _read_open_rows(path: Path) -> list[tuple[dt.date, float]]:
    if not path.exists():
        return []
    rows: list[tuple[dt.date, float]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "adj_open" not in reader.fieldnames:
            return []
        for record in reader:
            raw = record.get("adj_open") or ""
            if not raw:
                continue
            rows.append((dt.date.fromisoformat(record["date"]), float(raw)))
    return rows


def load_yield(price_dir: Path, symbol: str, axis: np.ndarray) -> np.ndarray:
    path = price_dir / _file_name(symbol)
    if not path.exists():
        return np.full(len(axis), np.nan, dtype=float)
    rows = _read_csv(path)
    return _align(
        rows,
        [day if isinstance(day, dt.date) else dt.date.fromisoformat(str(day)[:10]) for day in axis],
    )


def risk_free_daily(
    panel: PricePanel, yield_annual_pct: np.ndarray, cash_proxy: str
) -> tuple[np.ndarray, str]:
    length = panel.length
    rf = np.full(length, np.nan, dtype=float)
    source = "flat_zero"
    if np.isfinite(yield_annual_pct).sum() > 100:
        lagged = np.full(length, np.nan, dtype=float)
        lagged[1:] = yield_annual_pct[:-1]
        rf = lagged / 100.0 / 252.0
        source = "lagged_irx"
    if cash_proxy in panel.tickers:
        proxy_returns = simple_returns(panel.column(cash_proxy))
        for i in range(1, length):
            if not np.isfinite(rf[i]) and np.isfinite(proxy_returns[i - 1]):
                rf[i] = float(proxy_returns[i - 1])
                if source == "flat_zero":
                    source = "lagged_cash_proxy"
                elif source == "lagged_irx":
                    source = "lagged_irx_with_cash_proxy_gaps"
    rf = np.where(np.isfinite(rf), rf, 0.0)
    return (rf.astype(float), source)
