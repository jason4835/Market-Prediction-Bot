from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.carry.config import CarryConfig
from src.evaluation.panel import load_yield

HOUR_MS = 60 * 60 * 1000
EIGHT_H_MS = 8 * HOUR_MS


@dataclass(frozen=True)
class CarryPanel:
    time_ms: np.ndarray
    assets: tuple[str, ...]
    funding: np.ndarray
    spot: np.ndarray
    mark: np.ndarray
    rf: np.ndarray

    @property
    def length(self) -> int:
        return int(self.time_ms.shape[0])

    def column(self, asset: str) -> int:
        return self.assets.index(asset)

    def stamp(self, index: int) -> dt.datetime:
        return dt.datetime.fromtimestamp(int(self.time_ms[index]) / 1000, tz=dt.UTC)


def _utc_date(stamp: int) -> dt.date:
    return dt.datetime.fromtimestamp(stamp / 1000, tz=dt.UTC).date()


def _lagged_yield(days: list[dt.date], yield_pct: np.ndarray) -> dict[dt.date, float]:
    known: dict[dt.date, float] = {}
    last = 0.0
    seen = False
    for day, value in zip(days, yield_pct):
        if np.isfinite(value):
            last = float(value)
            seen = True
        if seen:
            known[day] = last
    return known


def _yield_before(known: dict[dt.date, float], ordered: list[dt.date], day: dt.date) -> float:
    prior = None
    for cursor in ordered:
        if cursor >= day:
            break
        if cursor in known:
            prior = cursor
    if prior is None:
        return 0.0
    return known[prior]


def load_panel(config: CarryConfig) -> CarryPanel:
    path = config.panel_path
    if not path.exists():
        raise RuntimeError("carry panel cache is missing")
    stamps: list[int] = []
    columns: dict[str, list[float]] = {}
    for asset in config.assets:
        columns[f"{asset}_funding"] = []
        columns[f"{asset}_spot"] = []
        columns[f"{asset}_mark"] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            stamps.append(int(record["time_ms"]))
            for key in columns:
                columns[key].append(float(record[key]))
    if len(stamps) < config.lookback + 10:
        raise RuntimeError("carry panel is too short")
    for index in range(1, len(stamps)):
        if stamps[index] - stamps[index - 1] != EIGHT_H_MS:
            raise RuntimeError("carry panel is not a continuous 8h grid")
    funding = np.column_stack([columns[f"{asset}_funding"] for asset in config.assets])
    spot = np.column_stack([columns[f"{asset}_spot"] for asset in config.assets])
    mark = np.column_stack([columns[f"{asset}_mark"] for asset in config.assets])
    if np.any(spot <= 0) or np.any(mark <= 0):
        raise RuntimeError("carry panel has a nonpositive price")
    dates = [_utc_date(stamp) for stamp in stamps]
    axis = sorted(set(dates))
    yield_pct = load_yield(config.price_dir, config.yield_symbol, np.array(axis, dtype=object))
    known = _lagged_yield(axis, yield_pct)
    ordered = [day for day in axis if day in known]
    rf = np.zeros(len(stamps), dtype=float)
    year_hours = float(config.year_days * 24)
    for index in range(1, len(stamps)):
        hours = (stamps[index] - stamps[index - 1]) / HOUR_MS
        rate = _yield_before(known, ordered, dates[index - 1])
        rf[index] = (rate / 100.0) * (hours / year_hours)
    return CarryPanel(
        time_ms=np.asarray(stamps, dtype=np.int64),
        assets=config.assets,
        funding=funding.astype(float),
        spot=spot.astype(float),
        mark=mark.astype(float),
        rf=rf,
    )


def index_on_or_after(panel: CarryPanel, day: dt.date) -> int:
    target = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp() * 1000)
    found = int(np.searchsorted(panel.time_ms, target, side="left"))
    if found >= panel.length:
        raise RuntimeError("panel does not cover the requested date")
    return found


def read_manifest(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("carry manifest is not an object")
    return payload
