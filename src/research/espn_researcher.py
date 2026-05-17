"""ESPN news + scoreboard fetcher for sports prediction markets.

Uses ESPN's public (undocumented but stable) site.api endpoints — no auth,
free. Detects the sport/league from the market question and returns
article-shaped items compatible with rss_researcher.fetch_articles.
"""

from __future__ import annotations

import re
from typing import Iterable

import httpx

from src.research.rss_researcher import _proper_nouns, _sanitize, _tokens
from src.utils.logging import get_logger

log = get_logger(__name__)

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports"

# (sport, league, display_name, detection_regex)
# Detection regex is case-insensitive against the market question.
LEAGUE_DETECTORS: list[tuple[str, str, str, str]] = [
    ("basketball", "nba",        "NBA",                  r"\bnba\b|\blebron\b|\bcurry\b|\bjokic\b"),
    ("basketball", "wnba",       "WNBA",                 r"\bwnba\b"),
    ("basketball", "mens-college-basketball", "NCAAB",   r"march\s*madness|ncaa\s*basketball|\bncaab\b"),
    ("football",   "nfl",        "NFL",                  r"\bnfl\b|super\s*bowl|\bmahomes\b|\bbrady\b"),
    ("football",   "college-football", "CFB",            r"college\s*football|\bcfb\b|\bncaaf\b"),
    ("baseball",   "mlb",        "MLB",                  r"\bmlb\b|world\s*series"),
    ("hockey",     "nhl",        "NHL",                  r"\bnhl\b|stanley\s*cup"),
    ("soccer",     "eng.1",      "Premier League",       r"premier\s*league|\bepl\b"),
    ("soccer",     "uefa.champions", "UCL",              r"champions\s*league|\bucl\b"),
    ("soccer",     "fifa.world",     "World Cup",        r"world\s*cup"),
    ("soccer",     "esp.1",      "La Liga",              r"la\s*liga"),
    ("soccer",     "ger.1",      "Bundesliga",           r"bundesliga"),
    ("soccer",     "ita.1",      "Serie A",              r"serie\s*a"),
    ("soccer",     "usa.1",      "MLS",                  r"\bmls\b"),
    ("mma",        "ufc",        "UFC",                  r"\bufc\b"),
    ("tennis",     "atp",        "ATP",                  r"\batp\b|wimbledon|french\s*open|australian\s*open"),
    ("tennis",     "wta",        "WTA",                  r"\bwta\b"),
    ("golf",       "pga",        "PGA",                  r"\bpga\b|the\s*masters\b"),
    ("racing",     "f1",         "F1",                   r"\bf1\b|formula\s*1|grand\s*prix"),
]


def detect_leagues(question: str) -> list[tuple[str, str, str]]:
    """Return list of (sport, league, display_name) tuples matched in the question."""
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sport, league, display, pattern in LEAGUE_DETECTORS:
        if re.search(pattern, question, flags=re.IGNORECASE):
            key = (sport, league)
            if key in seen:
                continue
            seen.add(key)
            out.append((sport, league, display))
    return out


def _fetch_json(url: str, params: dict | None = None) -> dict | None:
    try:
        with httpx.Client(timeout=12.0) as client:
            resp = client.get(url, params=params or {})
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        log.warning("ESPN fetch failed %s: %s", url, exc)
        return None


def _fetch_news(sport: str, league: str, display: str) -> list[dict]:
    payload = _fetch_json(f"{ESPN_BASE}/{sport}/{league}/news", params={"limit": 50})
    if not payload:
        return []
    articles = payload.get("articles") or []
    out: list[dict] = []
    for a in articles:
        headline = _sanitize(a.get("headline") or a.get("title") or "", 250)
        if not headline:
            continue
        description = _sanitize(a.get("description") or "", 600)
        link = ""
        links = a.get("links") or {}
        web = links.get("web") if isinstance(links, dict) else None
        if isinstance(web, dict):
            link = web.get("href") or ""
        out.append(
            {
                "title": headline,
                "summary": description,
                "link": link,
                "published": a.get("published") or a.get("lastModified") or "",
                "source": f"ESPN · {display}",
            }
        )
    return out


def _fetch_scoreboard(sport: str, league: str, display: str) -> list[dict]:
    """Pull recent/upcoming events as one synthetic 'article' of compact box scores."""
    payload = _fetch_json(f"{ESPN_BASE}/{sport}/{league}/scoreboard")
    if not payload:
        return []
    events = payload.get("events") or []
    if not events:
        return []
    lines: list[str] = []
    for ev in events[:20]:
        name = ev.get("shortName") or ev.get("name") or ""
        status = ((ev.get("status") or {}).get("type") or {}).get("description") or ""
        comps = ev.get("competitions") or []
        score_str = ""
        date_str = ev.get("date") or ""
        if comps:
            competitors = comps[0].get("competitors") or []
            scores = []
            for c in competitors:
                team = ((c.get("team") or {}).get("abbreviation")
                        or (c.get("team") or {}).get("displayName") or "?")
                scores.append(f"{team} {c.get('score', '')}".strip())
            score_str = " — ".join(scores)
        lines.append(f"{name} [{status}] {score_str} ({date_str})".strip())
    if not lines:
        return []
    summary = "; ".join(lines)
    return [
        {
            "title": f"{display} scoreboard snapshot",
            "summary": _sanitize(summary, 2000),
            "link": f"https://www.espn.com/{sport}/scoreboard",
            "published": "",
            "source": f"ESPN · {display} scoreboard",
        }
    ]


def fetch_sport_articles(question: str, max_total: int = 25) -> list[dict]:
    """Detect sport league(s) from the question and return matched ESPN news +
    a scoreboard summary. Empty list if no sport detected.

    Filtering uses the same proper-noun / token-overlap rule as the RSS path —
    so an NBA market about the Lakers will only return articles that mention
    "Lakers" (or another proper noun from the question), not every NBA story.
    """
    leagues = detect_leagues(question)
    if not leagues:
        return []

    needles = _tokens(question)
    proper = _proper_nouns(question)

    pool: list[dict] = []
    for sport, league, display in leagues:
        pool.extend(_fetch_news(sport, league, display))
        pool.extend(_fetch_scoreboard(sport, league, display))

    matches: list[dict] = []
    for a in pool:
        hay = _tokens(f"{a['title']} {a['summary']}")
        overlap = needles & hay
        proper_overlap = proper & hay
        # If the question has proper nouns, require at least one (so an NBA
        # question about "Lakers" doesn't get every NBA article). If it has
        # no proper nouns, accept league-news as-is — the user already
        # explicitly named the league, so all news for that league is relevant.
        if proper:
            if not proper_overlap:
                continue
        # Score by proper-noun matches first, then token overlap, then a small
        # bias for the scoreboard snapshot so it always tends to surface.
        scoreboard_bias = 2 if "scoreboard" in a["source"] else 0
        score = len(proper_overlap) * 3 + len(overlap) + scoreboard_bias
        matches.append({**a, "score": score})

    # If the question had no proper nouns, take everything in pool.
    if not proper:
        matches = [{**a, "score": ("scoreboard" in a["source"]) * 2 + 1} for a in pool]

    matches.sort(key=lambda m: m["score"], reverse=True)
    log.info(
        "ESPN: detected leagues=%s, %d articles in pool, %d after filter",
        [d for _, _, d in leagues], len(pool), len(matches),
    )
    return matches[:max_total]
