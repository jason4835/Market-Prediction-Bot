from __future__ import annotations

import re

CATEGORIES = [
    "sports",
    "politics",
    "macro",
    "crypto",
    "weather",
    "breaking_news",
    "culture",
    "other",
]
_PATTERNS: list[tuple[str, str]] = [
    (
        "sports",
        "\\b(nba|nfl|mlb|nhl|ufc|wnba|atp|wta|pga|ncaa|epl|ucl|mls|f1|formula\\s*1|grand\\s*prix|super\\s*bowl|world\\s*series|stanley\\s*cup|march\\s*madness|world\\s*cup|premier\\s*league|champions\\s*league|wimbledon|french\\s*open|australian\\s*open|us\\s*open|masters|the\\s*open|olympics|olympic|tour\\s*de\\s*france|lakers|celtics|warriors|knicks|heat|76ers|nuggets|bucks|chiefs|patriots|cowboys|49ers|eagles|ravens|packers|yankees|dodgers|red\\s*sox|astros|rangers|canadiens|maple\\s*leafs|manchester\\s*(?:united|city)|liverpool|arsenal|chelsea|tottenham|real\\s*madrid|barcelona|psg|bayern|mahomes|brady|lebron|curry|jokic|messi|ronaldo|mbappe|verstappen|hamilton|djokovic|alcaraz|nadal|tiger)\\b",
    ),
    (
        "politics",
        "\\b(election|elections|president|presidential|senate|congress|congressional|governor|bill|veto|impeach|impeachment|court|scotus|supreme\\s*court|democrat|democratic|republican|gop|primary|caucus|nominee|nomination|trump|biden|harris|pence|desantis|newsom|haley|kennedy|vance|netanyahu|putin|xi\\b|zelensky|macron|merkel|sunak|starmer|modi)\\b",
    ),
    (
        "macro",
        "\\b(fed|federal\\s*reserve|fomc|powell|rate\\s*cut|rate\\s*hike|interest\\s*rate|interest\\s*rates|inflation|cpi|ppi|pce|core\\s*inflation|jobs|payrolls|nonfarm|unemployment|jobless|recession|gdp|growth|treasury|yield|yields|ecb|boe|boj|bank\\s*of\\s*(?:england|japan|canada))\\b",
    ),
    (
        "crypto",
        "\\b(bitcoin|btc|ethereum|eth|solana|sol|crypto|cryptocurrency|binance|coinbase|stablecoin|defi|dao|nft|etf\\s*(?:approval|launch)|spot\\s*etf|altcoin|memecoin|vitalik|saylor|hayes\\b)\\b",
    ),
    (
        "weather",
        "\\b(rain|rainfall|snow|snowfall|snowstorm|hurricane|tornado|temperature|degrees|heat\\s*wave|cold\\s*snap|weather|forecast|storm|blizzard|drought|flood)\\b",
    ),
    (
        "breaking_news",
        "\\b(ceasefire|peace\\s*deal|treaty|war|invasion|conflict|attack|strike|airstrike|hostage|resignation|resign|step\\s*down|indictment|indicted|arrest|arrested|charged|merger|acquisition|takeover|bankruptcy|chapter\\s*11|death|died|dies|killed)\\b",
    ),
    (
        "culture",
        "\\b(movie|film|box\\s*office|opening\\s*weekend|oscar|oscars|academy\\s*award|grammy|grammys|emmy|emmys|tony\\s*award|golden\\s*globe|album|billboard|charts|taylor\\s*swift|beyonce|drake|kanye|kardashian|netflix\\s*release|disney\\s*release|marvel|dc|celebrity|wedding|divorce|baby)\\b",
    ),
]


def classify_market(question: str) -> str:
    if not question:
        return "other"
    q = question.lower()
    for cat, pattern in _PATTERNS:
        if re.search(pattern, q, flags=re.IGNORECASE):
            return cat
    return "other"
