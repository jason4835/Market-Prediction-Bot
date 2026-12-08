from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from src.config import get_settings


def get_local_tz() -> ZoneInfo:
    return ZoneInfo(get_settings().LOCAL_TZ)


def local_now() -> datetime:
    return datetime.now(get_local_tz()).replace(tzinfo=None)


def utc_iso_to_local(s: str) -> datetime | None:
    if not s:
        return None
    try:
        s = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            return dt
        return dt.astimezone(get_local_tz()).replace(tzinfo=None)
    except (TypeError, ValueError):
        return None
