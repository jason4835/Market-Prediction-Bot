from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy.orm import Session

from src.config import get_settings
from src.models import Market, ResearchBrief
from src.research.espn_researcher import fetch_sport_articles
from src.research.rss_researcher import fetch_articles, wrap_untrusted
from src.research.sources import persist_mentions
from src.utils.logging import get_logger

log = get_logger(__name__)

_PROMPT_PATH = Path("prompts/research_brief_prompt.md")


def _load_prompt() -> str:
    if _PROMPT_PATH.exists():
        return _PROMPT_PATH.read_text(encoding="utf-8")
    return "MARKET QUESTION:\n{question}\n\nARTICLES:\n{articles}\n"


def _deterministic_brief(question: str, articles: list[dict]) -> dict:
    if not articles:
        return {
            "summary": "No relevant recent articles were found for this market.",
            "bull_narrative": "Without fresh evidence, lean on base rates for the YES outcome.",
            "bear_narrative": "Without fresh evidence, lean on base rates for the NO outcome.",
        }
    top = articles[:6]
    bullets = "; ".join(a["title"] for a in top if a.get("title"))
    return {
        "summary": f"Recent headlines related to the market: {bullets}.",
        "bull_narrative": "Coverage suggests there are factors that could push the YES outcome.",
        "bear_narrative": "Coverage also surfaces counter-factors that could push the NO outcome.",
    }


def _llm_brief(question: str, articles: list[dict]) -> dict | None:
    settings = get_settings()
    if not settings.ANTHROPIC_API_KEY:
        return None
    try:
        import anthropic  # local import keeps the module optional at import time
    except Exception:
        return None

    template = _load_prompt()
    user_msg = (
        template.replace("{question}", question)
        .replace("{articles}", wrap_untrusted(articles))
    )

    try:
        from src.llm.usage import track_messages_create

        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        msg = track_messages_create(
            client,
            model=settings.ANTHROPIC_MODEL,
            operation="research_brief",
            max_tokens=600,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = "".join(
            block.text for block in msg.content if getattr(block, "type", "") == "text"
        ).strip()
        # Strip code fences if any
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[1] if "\n" in text else text
            text = text.rsplit("```", 1)[0]
        data = json.loads(text)
        if not all(k in data for k in ("summary", "bull_narrative", "bear_narrative")):
            return None
        return {
            "summary": str(data["summary"])[:2000],
            "bull_narrative": str(data["bull_narrative"])[:1000],
            "bear_narrative": str(data["bear_narrative"])[:1000],
        }
    except Exception as exc:
        log.warning("LLM brief failed, falling back to deterministic: %s", exc)
        return None


def generate_brief(db: Session, market: Market) -> ResearchBrief:
    settings = get_settings()
    rss = fetch_articles(market.question, settings.rss_feed_list)
    espn = fetch_sport_articles(market.question)
    # ESPN first so sport-specific news + scoreboard win the top spots when
    # they exist; RSS fills the rest.
    articles = (espn + rss)[:30]

    data = _llm_brief(market.question, articles) or _deterministic_brief(market.question, articles)

    brief = ResearchBrief(
        market_id=market.id,
        summary=data["summary"],
        bull_narrative=data["bull_narrative"],
        bear_narrative=data["bear_narrative"],
        sources_json=json.dumps(
            [{"title": a.get("title", ""), "link": a.get("link", ""), "source": a.get("source", "")} for a in articles]
        ),
        category=market.category or "other",
    )
    db.add(brief)
    db.commit()
    db.refresh(brief)
    try:
        persist_mentions(db, market, brief, articles)
    except Exception as exc:
        log.warning("Source mentions persist failed (non-fatal): %s", exc)
    return brief
