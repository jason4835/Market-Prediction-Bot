from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings
from src.models import Base, BotSettings, PaperAccount, User
from src.utils.logging import get_logger

log = get_logger(__name__)


def _build_engine() -> Engine:
    settings = get_settings()
    url = settings.database_url
    if settings.is_sqlite:
        Path("data").mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False}, future=True)
    return create_engine(url, pool_pre_ping=True, future=True)


engine: Engine = _build_engine()
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


_PENDING_COLUMNS: list[tuple[str, str, str]] = [
    # (table, column, sql type with default)
    ("settings", "watchlist_min_edge", "DOUBLE PRECISION NOT NULL DEFAULT 0.015"),
    ("settings", "watchlist_confidence_threshold", "DOUBLE PRECISION NOT NULL DEFAULT 0.45"),
    ("settings", "watchlist_expiration_hours", "INTEGER NOT NULL DEFAULT 24"),
    ("settings", "cooldown_minutes", "INTEGER NOT NULL DEFAULT 60"),
    ("paper_account", "daily_baseline_balance", "DOUBLE PRECISION NOT NULL DEFAULT 0.0"),
    ("paper_account", "daily_baseline_date", "VARCHAR(10) NOT NULL DEFAULT ''"),
    # v1.5: categories on existing tables
    ("markets", "category", "VARCHAR(32) NOT NULL DEFAULT 'other'"),
    ("research_briefs", "category", "VARCHAR(32) NOT NULL DEFAULT 'other'"),
    ("predictions", "category", "VARCHAR(32) NOT NULL DEFAULT 'other'"),
    ("predictions", "initial_market_probability", "DOUBLE PRECISION NOT NULL DEFAULT 0.0"),
    ("paper_trades", "category", "VARCHAR(32) NOT NULL DEFAULT 'other'"),
    ("watchlist_signals", "category", "VARCHAR(32) NOT NULL DEFAULT 'other'"),
    # v1.5: LLM cost controls in settings
    ("settings", "daily_llm_budget", "DOUBLE PRECISION NOT NULL DEFAULT 2.00"),
    ("settings", "input_cost_per_million_tokens", "DOUBLE PRECISION NOT NULL DEFAULT 3.00"),
    ("settings", "output_cost_per_million_tokens", "DOUBLE PRECISION NOT NULL DEFAULT 15.00"),
    ("settings", "block_llm_when_budget_exceeded", "BOOLEAN NOT NULL DEFAULT FALSE"),
    # v1.6 scale-in
    ("settings", "allow_scale_in", "BOOLEAN NOT NULL DEFAULT TRUE"),
    ("settings", "scale_in_min_edge_improvement", "DOUBLE PRECISION NOT NULL DEFAULT 0.05"),
    ("settings", "max_positions_per_market", "INTEGER NOT NULL DEFAULT 3"),
    # v1.6.1 extreme-price filter
    ("settings", "min_yes_price", "DOUBLE PRECISION NOT NULL DEFAULT 0.05"),
    ("settings", "max_yes_price", "DOUBLE PRECISION NOT NULL DEFAULT 0.95"),
    # v2 calibration shrinkage + sizing discipline
    ("predictions", "effective_probability", "DOUBLE PRECISION NOT NULL DEFAULT 0.0"),
    ("predictions", "trust_weight", "DOUBLE PRECISION NOT NULL DEFAULT 0.0"),
    ("settings", "base_kelly_fraction", "DOUBLE PRECISION NOT NULL DEFAULT 0.25"),
    ("settings", "base_trust_weight", "DOUBLE PRECISION NOT NULL DEFAULT 0.35"),
    ("settings", "max_trust_weight", "DOUBLE PRECISION NOT NULL DEFAULT 0.85"),
    ("settings", "trust_sample_k", "DOUBLE PRECISION NOT NULL DEFAULT 20.0"),
    ("settings", "category_skip_min_resolved", "INTEGER NOT NULL DEFAULT 15"),
    ("settings", "divergence_min_gap", "DOUBLE PRECISION NOT NULL DEFAULT 0.05"),
    # v3 quant equities
    ("settings", "quant_enabled", "BOOLEAN NOT NULL DEFAULT TRUE"),
    ("settings", "quant_starting_balance", "DOUBLE PRECISION NOT NULL DEFAULT 10000.0"),
    ("settings", "quant_top_n", "INTEGER NOT NULL DEFAULT 5"),
    ("settings", "quant_cost_bps", "DOUBLE PRECISION NOT NULL DEFAULT 5.0"),
    ("settings", "quant_universe", "TEXT NOT NULL DEFAULT ''"),
    ("settings", "quant_strategy", "VARCHAR(16) NOT NULL DEFAULT 'tvtrend'"),
    ("settings", "quant_index", "VARCHAR(16) NOT NULL DEFAULT 'QQQ'"),
    ("settings", "quant_bond", "VARCHAR(16) NOT NULL DEFAULT 'IEF'"),
    ("settings", "quant_vol_target", "DOUBLE PRECISION NOT NULL DEFAULT 0.16"),
    ("settings", "quant_vol_cap", "DOUBLE PRECISION NOT NULL DEFAULT 2.0"),
    # v4 crypto carry
    ("settings", "crypto_enabled", "BOOLEAN NOT NULL DEFAULT TRUE"),
    ("settings", "crypto_starting_balance", "DOUBLE PRECISION NOT NULL DEFAULT 10000.0"),
    ("settings", "crypto_top_n", "INTEGER NOT NULL DEFAULT 5"),
    ("settings", "crypto_hurdle_apr", "DOUBLE PRECISION NOT NULL DEFAULT 0.06"),
    ("settings", "crypto_per_position_pct", "DOUBLE PRECISION NOT NULL DEFAULT 0.25"),
    ("settings", "crypto_fee_bps", "DOUBLE PRECISION NOT NULL DEFAULT 3.0"),
    ("settings", "crypto_universe", "TEXT NOT NULL DEFAULT ''"),
]


def _add_columns_if_missing() -> None:
    """Idempotent column-adds for existing databases.

    Base.metadata.create_all only creates *missing* tables; it does not add new
    columns to existing ones. For an MVP without Alembic, run ALTER TABLE per
    new column in its OWN transaction so a Postgres failure on one (e.g.
    "already exists") doesn't poison the rest.
    """
    sqlite = get_settings().is_sqlite
    for table, column, decl in _PENDING_COLUMNS:
        type_decl = decl
        if sqlite:
            type_decl = type_decl.replace("DOUBLE PRECISION", "REAL")
            type_decl = type_decl.replace("BOOLEAN", "INTEGER")
            type_decl = type_decl.replace("DEFAULT FALSE", "DEFAULT 0").replace("DEFAULT TRUE", "DEFAULT 1")
        try:
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {type_decl}"))
            log.info("Migrated: added %s.%s", table, column)
        except Exception as exc:
            msg = str(exc).lower()
            if "already exists" in msg or "duplicate column" in msg:
                continue
            # Log loudly — silent failures here are the v1.5 stat-card "—" mystery.
            log.warning("Migration ALTER failed for %s.%s: %s", table, column, exc)


def init_db() -> None:
    settings = get_settings()
    Base.metadata.create_all(bind=engine)
    _add_columns_if_missing()

    with session_scope() as db:
        # Seed paper account
        if db.scalar(select(PaperAccount).limit(1)) is None:
            db.add(
                PaperAccount(
                    starting_balance=settings.STARTING_BALANCE,
                    current_balance=settings.STARTING_BALANCE,
                    peak_balance=settings.STARTING_BALANCE,
                )
            )

        # Seed stock (quant equities) paper account
        from src.models import CryptoAccount, StockAccount

        if db.scalar(select(StockAccount).limit(1)) is None:
            bal = settings.STARTING_BALANCE
            db.add(
                StockAccount(
                    starting_balance=bal,
                    cash=bal,
                    equity=bal,
                    peak_equity=bal,
                )
            )

        # Seed crypto carry paper account
        if db.scalar(select(CryptoAccount).limit(1)) is None:
            bal = settings.STARTING_BALANCE
            db.add(CryptoAccount(starting_balance=bal, cash=bal, equity=bal, peak_equity=bal))

        # Seed bot settings row
        if db.scalar(select(BotSettings).limit(1)) is None:
            db.add(
                BotSettings(
                    scan_interval_minutes=settings.SCAN_INTERVAL_MINUTES,
                    max_markets_to_research=settings.MAX_MARKETS_TO_RESEARCH,
                    min_edge=settings.MIN_EDGE,
                    min_confidence=settings.MIN_CONFIDENCE,
                    starting_balance=settings.STARTING_BALANCE,
                    max_position_pct=settings.MAX_POSITION_PCT,
                    max_total_exposure_pct=settings.MAX_TOTAL_EXPOSURE_PCT,
                    max_concurrent_positions=settings.MAX_CONCURRENT_POSITIONS,
                    daily_loss_limit_pct=settings.DAILY_LOSS_LIMIT_PCT,
                    max_drawdown_pct=settings.MAX_DRAWDOWN_PCT,
                )
            )

    # Seed admin user (separate scope so above commits first)
    from src.auth import hash_password  # local import to avoid circular

    with session_scope() as db:
        has_user = db.scalar(select(User).limit(1))
        if has_user is None and settings.ADMIN_EMAIL and settings.ADMIN_PASSWORD:
            db.add(
                User(
                    email=settings.ADMIN_EMAIL.lower().strip(),
                    password_hash=hash_password(settings.ADMIN_PASSWORD),
                    is_admin=True,
                )
            )
            log.info("Seeded admin user %s", settings.ADMIN_EMAIL)
