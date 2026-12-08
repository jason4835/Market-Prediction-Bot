from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CarryConfig:
    assets: tuple[str, ...]
    spot_asset: str
    val_start: dt.date
    test_start: dt.date
    lookback: int
    keep_frac: float
    hurdles: tuple[float, ...]
    universes: tuple[tuple[str, ...], ...]
    margin_fraction: float
    maintenance_fraction: float
    drift_band: float
    spot_fee_bps: float
    spot_slippage_bps: float
    perp_fee_bps: float
    perp_slippage_bps: float
    periods_per_day: int
    year_days: int
    bootstrap_block: int
    bootstrap_draws: int
    bootstrap_seed: int
    full_margin_fraction: float
    full_maintenance_fraction: float
    carry_dir: Path
    price_dir: Path
    yield_symbol: str
    figure_dir: Path
    results_path: Path

    @property
    def periods_per_year(self) -> float:
        return float(self.periods_per_day * self.year_days)

    @property
    def spot_cost(self) -> float:
        return (self.spot_fee_bps + self.spot_slippage_bps) / 10000.0

    @property
    def perp_cost(self) -> float:
        return (self.perp_fee_bps + self.perp_slippage_bps) / 10000.0

    @property
    def panel_path(self) -> Path:
        return self.carry_dir / "panel.csv"

    @property
    def manifest_path(self) -> Path:
        return self.carry_dir / "manifest.json"


def _date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def load_config(path: Path | None = None) -> CarryConfig:
    file_path = Path(path or "config/carry.toml")
    payload = tomllib.loads(file_path.read_text(encoding="utf-8"))
    root = Path.cwd()
    universes = tuple(tuple(str(item) for item in row) for row in payload["universes"])
    return CarryConfig(
        assets=tuple(str(item) for item in payload["assets"]),
        spot_asset=str(payload["spot_asset"]),
        val_start=_date(str(payload["val_start"])),
        test_start=_date(str(payload["test_start"])),
        lookback=int(payload["lookback"]),
        keep_frac=float(payload["keep_frac"]),
        hurdles=tuple(float(item) for item in payload["hurdles"]),
        universes=universes,
        margin_fraction=float(payload["margin_fraction"]),
        maintenance_fraction=float(payload["maintenance_fraction"]),
        drift_band=float(payload["drift_band"]),
        spot_fee_bps=float(payload["spot_fee_bps"]),
        spot_slippage_bps=float(payload["spot_slippage_bps"]),
        perp_fee_bps=float(payload["perp_fee_bps"]),
        perp_slippage_bps=float(payload["perp_slippage_bps"]),
        periods_per_day=int(payload["periods_per_day"]),
        year_days=int(payload["year_days"]),
        bootstrap_block=int(payload["bootstrap_block"]),
        bootstrap_draws=int(payload["bootstrap_draws"]),
        bootstrap_seed=int(payload["bootstrap_seed"]),
        full_margin_fraction=float(payload["full_margin_fraction"]),
        full_maintenance_fraction=float(payload["full_maintenance_fraction"]),
        carry_dir=root / str(payload["carry_dir"]),
        price_dir=root / str(payload["price_dir"]),
        yield_symbol=str(payload["yield_symbol"]),
        figure_dir=root / str(payload["figure_dir"]),
        results_path=root / str(payload["results_path"]),
    )
