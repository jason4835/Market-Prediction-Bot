"""Deterministic keyword-based market category classifier.

Returns one of: sports, politics, macro, crypto, weather, breaking_news,
culture, other. Order matters — first hit wins so put more specific
categories first.
"""

from __future__ import annotations

import re

CATEGORIES = ["sports", "politics", "macro", "crypto", "weather", "breaking_news", "culture", "other"]

# Order = priority. First match wins.
_PATTERNS: list[tuple[str, str]] = [
    ("sports", r"\b(nba|nfl|mlb|nhl|ufc|wnba|atp|wta|pga|ncaa|epl|ucl|mls|f1|formula\s*1|grand\s*prix|"
               r"super\s*bowl|world\s*series|stanley\s*cup|march\s*madness|world\s*cup|"
               r"premier\s*league|champions\s*league|wimbledon|french\s*open|australian\s*open|us\s*open|"
               r"masters|the\s*open|olympics|olympic|tour\s*de\s*france|"
               r"lakers|celtics|warriors|knicks|heat|76ers|nuggets|bucks|"
               r"chiefs|patriots|cowboys|49ers|eagles|ravens|packers|"
               r"yankees|dodgers|red\s*sox|astros|"
               r"rangers|canadiens|maple\s*leafs|"
               r"manchester\s*(?:united|city)|liverpool|arsenal|chelsea|tottenham|real\s*madrid|barcelona|psg|bayern|"
               r"mahomes|brady|lebron|curry|jokic|messi|ronaldo|mbappe|verstappen|hamilton|djokovic|alcaraz|nadal|tiger)\b"),
    ("politics", r"\b(election|elections|president|presidential|senate|congress|congressional|governor|"
                 r"bill|veto|impeach|impeachment|court|scotus|supreme\s*court|"
                 r"democrat|democratic|republican|gop|primary|caucus|nominee|nomination|"
                 r"trump|biden|harris|pence|desantis|newsom|haley|kennedy|vance|"
                 r"netanyahu|putin|xi\b|zelensky|macron|merkel|sunak|starmer|modi)\b"),
    ("macro", r"\b(fed|federal\s*reserve|fomc|powell|rate\s*cut|rate\s*hike|interest\s*rate|interest\s*rates|"
              r"inflation|cpi|ppi|pce|core\s*inflation|"
              r"jobs|payrolls|nonfarm|unemployment|jobless|"
              r"recession|gdp|growth|treasury|yield|yields|"
              r"ecb|boe|boj|bank\s*of\s*(?:england|japan|canada))\b"),
    ("crypto", r"\b(bitcoin|btc|ethereum|eth|solana|sol|crypto|cryptocurrency|"
               r"binance|coinbase|stablecoin|defi|dao|nft|"
               r"etf\s*(?:approval|launch)|spot\s*etf|altcoin|memecoin|"
               r"vitalik|saylor|hayes\b)\b"),
    ("weather", r"\b(rain|rainfall|snow|snowfall|snowstorm|hurricane|tornado|"
                r"temperature|degrees|heat\s*wave|cold\s*snap|"
                r"weather|forecast|storm|blizzard|drought|flood)\b"),
    ("breaking_news", r"\b(ceasefire|peace\s*deal|treaty|"
                      r"war|invasion|conflict|attack|strike|airstrike|hostage|"
                      r"resignation|resign|step\s*down|"
                      r"indictment|indicted|arrest|arrested|charged|"
                      r"merger|acquisition|takeover|bankruptcy|chapter\s*11|"
                      r"death|died|dies|killed)\b"),
    ("culture", r"\b(movie|film|box\s*office|opening\s*weekend|"
                r"oscar|oscars|academy\s*award|"
                r"grammy|grammys|emmy|emmys|tony\s*award|golden\s*globe|"
                r"album|billboard|charts|"
                r"taylor\s*swift|beyonce|drake|kanye|kardashian|"
                r"netflix\s*release|disney\s*release|marvel|dc|"
                r"celebrity|wedding|divorce|baby)\b"),
]


def classify_market(question: str) -> str:
    """Return the best-matching category for a market question.

    Pure keyword matching, deterministic, runs in microseconds. Defaults to
    'other' when nothing matches.
    """
    if not question:
        return "other"
    q = question.lower()
    for cat, pattern in _PATTERNS:
        if re.search(pattern, q, flags=re.IGNORECASE):
            return cat
    return "other"
