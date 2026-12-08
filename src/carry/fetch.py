from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from src.carry.config import CarryConfig

VISION = "https://data.binance.vision/data"
EIGHT_H_MS = 8 * 60 * 60 * 1000
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; market-prediction-bot/1.0)"}

PROBES = (
    ("binance_fapi", "https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit=1"),
    ("binance_spot", "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=8h&limit=1"),
    (
        "bybit",
        "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=BTCUSDT&limit=1",
    ),
    (
        "okx",
        "https://www.okx.com/api/v5/public/funding-rate-history?instId=BTC-USDT-SWAP&limit=1",
    ),
    (
        "deribit",
        "https://www.deribit.com/api/v2/public/get_funding_rate_history?instrument_name=BTC-PERPETUAL&start_timestamp=1733000000000&end_timestamp=1733100000000",
    ),
)


def _symbol(asset: str) -> str:
    return f"{asset.upper()}USDT"


def _months(start: dt.date, end: dt.date) -> list[str]:
    cursor = dt.date(start.year, start.month, 1)
    found: list[str] = []
    while cursor <= end:
        found.append(f"{cursor.year:04d}-{cursor.month:02d}")
        if cursor.month == 12:
            cursor = dt.date(cursor.year + 1, 1, 1)
        else:
            cursor = dt.date(cursor.year, cursor.month + 1, 1)
    return found


def _urls(symbol: str, month: str) -> dict[str, str]:
    return {
        "funding": (
            f"{VISION}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"
        ),
        "spot": f"{VISION}/spot/monthly/klines/{symbol}/8h/{symbol}-8h-{month}.zip",
        "mark": f"{VISION}/futures/um/monthly/markPriceKlines/{symbol}/8h/{symbol}-8h-{month}.zip",
        "last": f"{VISION}/futures/um/monthly/klines/{symbol}/8h/{symbol}-8h-{month}.zip",
    }


def _to_ms(stamp: int) -> int:
    value = stamp
    while value > 100_000_000_000_000:
        value //= 1000
    return value


def _round_time(stamp: int) -> int:
    return int(round(_to_ms(stamp) / EIGHT_H_MS) * EIGHT_H_MS)


def _zip_text(payload: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = archive.namelist()[0]
        return archive.read(name).decode("utf-8")


def _checksum(client: httpx.Client, url: str, payload: bytes) -> None:
    response = client.get(url + ".CHECKSUM", headers=_HEADERS)
    if response.status_code == 404:
        raise RuntimeError(f"missing checksum for {url}")
    response.raise_for_status()
    expected = response.text.strip().split()[0]
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise RuntimeError(f"checksum mismatch for {url}")


def _get_zip(client: httpx.Client, url: str) -> bytes | None:
    last: Exception | None = None
    for _attempt in range(3):
        try:
            response = client.get(url, headers=_HEADERS)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            _checksum(client, url, response.content)
            return response.content
        except (httpx.HTTPError, RuntimeError) as exc:
            last = exc
    if last is None:
        raise RuntimeError(f"failed to download {url}")
    raise last


def _parse_funding(text: str) -> dict[int, float]:
    rows = text.strip().splitlines()
    if not rows:
        return {}
    start = 1 if rows[0].lower().startswith("calc_time") else 0
    out: dict[int, float] = {}
    for line in rows[start:]:
        parts = line.split(",")
        if len(parts) < 3:
            continue
        stamp = _round_time(int(parts[0]))
        interval = int(float(parts[1]))
        if interval != 8:
            raise RuntimeError(f"funding interval is {interval}h, expected 8h")
        out[stamp] = float(parts[2])
    return out


def _parse_open(text: str) -> dict[int, float]:
    rows = text.strip().splitlines()
    if not rows:
        return {}
    start = 1 if not rows[0].split(",")[0].isdigit() else 0
    out: dict[int, float] = {}
    for line in rows[start:]:
        parts = line.split(",")
        if len(parts) < 2:
            continue
        stamp = _round_time(int(float(parts[0])))
        price = float(parts[1])
        if price <= 0.0:
            raise RuntimeError("nonpositive price in kline archive")
        out[stamp] = price
    return out


def _download_month(
    asset: str, month: str
) -> tuple[str, str, dict[int, float], dict[int, float], dict[int, float], dict[int, float]] | None:
    symbol = _symbol(asset)
    urls = _urls(symbol, month)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        funding_zip = _get_zip(client, urls["funding"])
        spot_zip = _get_zip(client, urls["spot"])
        mark_zip = _get_zip(client, urls["mark"])
        last_zip = _get_zip(client, urls["last"])
    if funding_zip is None or spot_zip is None:
        return None
    mark = _parse_open(_zip_text(mark_zip)) if mark_zip is not None else {}
    last = _parse_open(_zip_text(last_zip)) if last_zip is not None else {}
    return (
        asset,
        month,
        _parse_funding(_zip_text(funding_zip)),
        _parse_open(_zip_text(spot_zip)),
        mark,
        last,
    )


def _probe(client: httpx.Client) -> dict[str, str]:
    found: dict[str, str] = {}
    for name, url in PROBES:
        try:
            response = client.get(url, headers=_HEADERS)
            found[name] = f"http {response.status_code}"
        except httpx.HTTPError as exc:
            found[name] = exc.__class__.__name__
    return found


def _gap_count(stamps: list[int]) -> int:
    gaps = 0
    for index in range(1, len(stamps)):
        if stamps[index] - stamps[index - 1] != EIGHT_H_MS:
            gaps += 1
    return gaps


def ensure_panel(config: CarryConfig, refresh: bool) -> dict[str, object]:
    if config.panel_path.exists() and config.manifest_path.exists() and not refresh:
        return json.loads(config.manifest_path.read_text(encoding="utf-8"))
    config.carry_dir.mkdir(parents=True, exist_ok=True)
    months = _months(dt.date(2019, 9, 1), dt.date.today())
    jobs = [(asset, month) for asset in config.assets for month in months]
    funding: dict[str, dict[int, float]] = {asset: {} for asset in config.assets}
    spot: dict[str, dict[int, float]] = {asset: {} for asset in config.assets}
    mark: dict[str, dict[int, float]] = {asset: {} for asset in config.assets}
    last: dict[str, dict[int, float]] = {asset: {} for asset in config.assets}
    used_months: dict[str, list[str]] = {asset: [] for asset in config.assets}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_download_month, asset, month) for asset, month in jobs]
        for future in as_completed(futures):
            loaded = future.result()
            if loaded is None:
                continue
            asset, month, rates, spots, marks, lasts = loaded
            funding[asset].update(rates)
            spot[asset].update(spots)
            mark[asset].update(marks)
            last[asset].update(lasts)
            used_months[asset].append(month)
    perp_px: dict[str, dict[int, float]] = {asset: {} for asset in config.assets}
    for asset in config.assets:
        stamps = set(funding[asset]) & set(spot[asset])
        for stamp in stamps:
            if stamp in mark[asset]:
                perp_px[asset][stamp] = mark[asset][stamp]
            elif stamp in last[asset]:
                perp_px[asset][stamp] = last[asset][stamp]
    common: set[int] | None = None
    for asset in config.assets:
        stamps = set(perp_px[asset])
        common = stamps if common is None else common & stamps
    if not common:
        raise RuntimeError("no overlapping funding and price history")
    ordered = sorted(common)
    fallback = 0
    for asset in config.assets:
        for stamp in ordered:
            if stamp not in mark[asset]:
                fallback += 1
    config.panel_path.parent.mkdir(parents=True, exist_ok=True)
    with config.panel_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = ["time_ms"]
        for asset in config.assets:
            header.extend([f"{asset}_funding", f"{asset}_spot", f"{asset}_mark"])
        writer.writerow(header)
        for stamp in ordered:
            row: list[object] = [stamp]
            for asset in config.assets:
                row.extend(
                    [
                        f"{funding[asset][stamp]:.12g}",
                        f"{spot[asset][stamp]:.8f}",
                        f"{perp_px[asset][stamp]:.8f}",
                    ]
                )
            writer.writerow(row)
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        probes = _probe(client)
    digest = hashlib.sha256(config.panel_path.read_bytes()).hexdigest()
    first = dt.datetime.fromtimestamp(ordered[0] / 1000, tz=dt.UTC)
    end_time = dt.datetime.fromtimestamp(ordered[-1] / 1000, tz=dt.UTC)
    manifest: dict[str, object] = {
        "source": "data.binance.vision monthly USD-M fundingRate, spot 8h kline open, markPriceKlines 8h open, with USD-M last-price kline open where a mark bar is missing",
        "perp_price_fallbacks": fallback,
        "symbols": [_symbol(asset) for asset in config.assets],
        "rows": len(ordered),
        "start": first.isoformat(),
        "end": end_time.isoformat(),
        "gaps": _gap_count(ordered),
        "sha256": digest,
        "months": {asset: sorted(used_months[asset]) for asset in config.assets},
        "probes": probes,
        "rest_note": (
            "Binance fapi and spot REST returned a restricted-location response. "
            "Bybit returned a CloudFront country block. OKX answered but its public "
            "funding history is only the recent window. Deribit answered for the inverse "
            "perpetual, which settles funding continuously and was not mixed into this book."
        ),
    }
    config.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
