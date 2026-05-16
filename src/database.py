from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, select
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


def init_db() -> None:
    settings = get_settings()
    Base.metadata.create_all(bind=engine)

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
