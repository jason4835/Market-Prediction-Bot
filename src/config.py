from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Core
    SECRET_KEY: str = "change-me-to-a-long-random-string"
    DATABASE_URL: str = ""
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"

    # Admin seed
    ADMIN_EMAIL: str = "admin@example.com"
    ADMIN_PASSWORD: str = "change-me"

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    SESSION_COOKIE_SECURE: bool = False
    LOG_LEVEL: str = "INFO"
    # All datetimes are stored naive in this timezone; daily P/L resets at local midnight.
    LOCAL_TZ: str = "America/New_York"

    # Market data
    KALSHI_API_KEY: str = ""
    KALSHI_API_SECRET: str = ""
    POLYMARKET_API_KEY: str = ""

    # Risk / sizing
    STARTING_BALANCE: float = 10_000.0
    MIN_EDGE: float = 0.04
    MIN_CONFIDENCE: float = 0.6
    MAX_POSITION_PCT: float = 0.05
    MAX_TOTAL_EXPOSURE_PCT: float = 0.5
    MAX_CONCURRENT_POSITIONS: int = 15
    DAILY_LOSS_LIMIT_PCT: float = 0.15
    MAX_DRAWDOWN_PCT: float = 0.08

    # Scanner filters
    MIN_VOLUME: float = 1000.0
    MIN_LIQUIDITY: float = 500.0
    MAX_DAYS_TO_EXPIRATION: int = 90
    MAX_SPREAD: float = 0.05

    # Scheduler
    SCAN_INTERVAL_MINUTES: int = 15
    MAX_MARKETS_TO_RESEARCH: int = 5

    # Research
    RSS_FEEDS: str = "https://feeds.reuters.com/reuters/topNews,https://feeds.bbci.co.uk/news/rss.xml"

    # Kalshi series tickers to scan. The generic open-markets feed is flooded
    # with auto-generated multi-leg parlay markets (KXMVE...) that never reach
    # the real liquid single markets, so we query curated series instead.
    # Comma-separated; override via env to add/remove. Weather + macro by default.
    KALSHI_SERIES: str = (
        "KXHIGHNY,KXHIGHLAX,KXHIGHCHI,KXHIGHMIA,KXHIGHAUS,KXHIGHDEN,KXHIGHPHIL,"
        "KXHIGHWASHDC,KXHIGHBOS,KXHIGHATL,"
        "KXCPIYOY,KXU3,KXFEDDECISION,KXBTCD,KXETHD"
    )

    @field_validator("RSS_FEEDS")
    @classmethod
    def _strip_feeds(cls, v: str) -> str:
        return v.strip()

    @property
    def rss_feed_list(self) -> list[str]:
        return [f.strip() for f in self.RSS_FEEDS.split(",") if f.strip()]

    @property
    def kalshi_series_list(self) -> list[str]:
        return [s.strip() for s in self.KALSHI_SERIES.split(",") if s.strip()]

    @property
    def database_url(self) -> str:
        url = (self.DATABASE_URL or "").strip()
        if not url:
            Path("data").mkdir(parents=True, exist_ok=True)
            return "sqlite:///data/bot.db"
        # Normalize legacy Heroku/Railway-style URLs
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+psycopg://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        return url

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
