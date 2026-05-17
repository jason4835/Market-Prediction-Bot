from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ValidationError

from src.config import get_settings
from src.models import Market, ResearchBrief
from src.utils.logging import get_logger

log = get_logger(__name__)

_PROMPT_PATH = Path("prompts/probability_estimation_prompt.md")


class PredictionResult(BaseModel):
    estimated_probability: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: str = ""
    main_bull_case: str = ""
    main_bear_case: str = ""
    key_uncertainties: list[str] = Field(default_factory=list)


def _load_prompt() -> str:
    if _PROMPT_PATH.exists():
        return _PROMPT_PATH.read_text(encoding="utf-8")
    return (
        "MARKET QUESTION: {question}\nCURRENT MARKET YES PRICE: {yes_price}\n"
        "RESEARCH BRIEF: {brief}\nHISTORICAL CONTEXT: {historical_context}\n"
    )


def _extract_text(msg) -> str:
    return "".join(
        block.text for block in msg.content if getattr(block, "type", "") == "text"
    ).strip()


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if "\n" in text:
            text = text.split("\n", 1)[1]
        if "```" in text:
            text = text.rsplit("```", 1)[0]
    return text.strip()


def _parse(text: str) -> PredictionResult:
    data = json.loads(_strip_fences(text))
    return PredictionResult(**data)


def estimate(
    market: Market,
    brief: ResearchBrief,
    historical_context: Optional[str] = None,
) -> PredictionResult:
    settings = get_settings()
    if not settings.ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Set it in your environment to run predictions."
        )

    try:
        import anthropic
    except Exception as exc:
        raise RuntimeError(f"anthropic SDK not available: {exc}") from exc

    brief_text = (
        f"summary: {brief.summary}\nbull: {brief.bull_narrative}\nbear: {brief.bear_narrative}"
    )
    template = _load_prompt()
    user_msg = (
        template.replace("{question}", market.question)
        .replace("{yes_price}", f"{market.yes_price:.4f}")
        .replace("{brief}", brief_text)
        .replace("{historical_context}", historical_context or "(none)")
    )

    from src.llm.usage import track_messages_create

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

    try:
        msg = track_messages_create(
            client,
            model=settings.ANTHROPIC_MODEL,
            operation="probability_prediction",
            market_id=market.id,
            max_tokens=800,
            messages=[{"role": "user", "content": user_msg}],
        )
        return _parse(_extract_text(msg))
    except (json.JSONDecodeError, ValidationError) as exc:
        log.warning("Prediction JSON invalid, retrying once: %s", exc)
        try:
            msg = track_messages_create(
                client,
                model=settings.ANTHROPIC_MODEL,
                operation="json_retry",
                market_id=market.id,
                max_tokens=800,
                messages=[
                    {"role": "user", "content": user_msg},
                    {
                        "role": "user",
                        "content": "Your previous reply was not valid JSON. Respond ONLY with a single JSON object matching the schema. No prose, no code fences.",
                    },
                ],
            )
            return _parse(_extract_text(msg))
        except Exception as exc2:
            log.exception("Prediction retry failed: %s", exc2)
            raise RuntimeError(f"LLM returned malformed JSON twice: {exc2}") from exc2
