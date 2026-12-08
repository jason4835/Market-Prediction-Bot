from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalConfig:
    index: str
    bond: str
    benchmark: str
    cash_proxy: str
    yield_symbol: str
    train_start: dt.date
    val_start: dt.date
    test_start: dt.date
    commission_bps: float
    slippage_bps: float
    borrow_spread: float
    sma_windows: tuple[int, ...]
    vol_targets: tuple[float, ...]
    vol_caps: tuple[float, ...]
    vol_window: int
    rebalance_every: int
    alphas: tuple[float, ...]
    horizon: int
    min_train_samples: int
    refit_every: int
    random_seed: int
    random_paths: int
    price_dir: Path
    figure_dir: Path
    results_path: Path
    bootstrap_reps: int = 2000
    bootstrap_block: int = 21
    cscv_slices: int = 16
    spa_reps: int = 2000
    proxy_index: str = "^NDX"
    proxy_bond: str = "VFITX"
    proxy_select_start: dt.date = dt.date(1992, 1, 1)
    proxy_select_end: dt.date = dt.date(2000, 1, 1)
    history_start: dt.date = dt.date(2000, 1, 1)

    @property
    def cost_rate(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 10000.0

    @property
    def tickers(self) -> tuple[str, ...]:
        names = [self.index, self.benchmark, self.bond, self.cash_proxy]
        out: list[str] = []
        for name in names:
            if name not in out:
                out.append(name)
        return tuple(out)


def _date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def load_config(path: Path | None = None) -> EvalConfig:
    file_path = Path(path or "config/evaluation.toml")
    payload = tomllib.loads(file_path.read_text(encoding="utf-8"))
    root = Path.cwd()
    return EvalConfig(
        index=str(payload["index"]),
        bond=str(payload["bond"]),
        benchmark=str(payload["benchmark"]),
        cash_proxy=str(payload["cash_proxy"]),
        yield_symbol=str(payload["yield_symbol"]),
        train_start=_date(payload["train_start"]),
        val_start=_date(payload["val_start"]),
        test_start=_date(payload["test_start"]),
        commission_bps=float(payload["commission_bps"]),
        slippage_bps=float(payload["slippage_bps"]),
        borrow_spread=float(payload["borrow_spread"]),
        sma_windows=tuple(int(v) for v in payload["sma_windows"]),
        vol_targets=tuple(float(v) for v in payload["vol_targets"]),
        vol_caps=tuple(float(v) for v in payload["vol_caps"]),
        vol_window=int(payload["vol_window"]),
        rebalance_every=int(payload["rebalance_every"]),
        alphas=tuple(float(v) for v in payload["alphas"]),
        horizon=int(payload["horizon"]),
        min_train_samples=int(payload["min_train_samples"]),
        refit_every=int(payload["refit_every"]),
        random_seed=int(payload["random_seed"]),
        random_paths=int(payload["random_paths"]),
        price_dir=root / str(payload["price_dir"]),
        figure_dir=root / str(payload["figure_dir"]),
        results_path=root / str(payload["results_path"]),
        bootstrap_reps=int(payload.get("bootstrap_reps", 2000)),
        bootstrap_block=int(payload.get("bootstrap_block", 21)),
        cscv_slices=int(payload.get("cscv_slices", 16)),
        spa_reps=int(payload.get("spa_reps", 2000)),
        proxy_index=str(payload.get("proxy_index", "^NDX")),
        proxy_bond=str(payload.get("proxy_bond", "VFITX")),
        proxy_select_start=_date(str(payload.get("proxy_select_start", "1992-01-01"))),
        proxy_select_end=_date(str(payload.get("proxy_select_end", "2000-01-01"))),
        history_start=_date(str(payload.get("history_start", "2000-01-01"))),
    )
