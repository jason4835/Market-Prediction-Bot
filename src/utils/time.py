from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from src.config import get_settings


def get_local_tz() -> ZoneInfo:
    return ZoneInfo(get_settings().LOCAL_TZ)


def local_now() -> datetime:
    """Naive datetime in the configured local timezone.

    Everything in this app stores naive datetimes interpreted as LOCAL_TZ
    (default America/New_York). Daily P/L resets, scheduler tz, log
    timestamps, etc. all use this helper so behavior is consistent regardless
    of the host's UTC offset (e.g. Railway runs UTC).
    """
    return datetime.now(get_local_tz()).replace(tzinfo=None)


def utc_iso_to_local(s: str) -> datetime | None:
    """Parse an ISO string (with or without Z/offset) and return naive local."""
    if not s:
        return None
    try:
        s = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            # Already naive — assume local
            return dt
        return dt.astimezone(get_local_tz()).replace(tzinfo=None)
    except (TypeError, ValueError):
        return None
