from __future__ import annotations

import json
from pathlib import Path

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
    return "MARKET QUESTION: {question}\nCURRENT MARKET YES PRICE: {yes_price}\nRESEARCH BRIEF: {brief}\nHISTORICAL CONTEXT: {historical_context}\n"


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


def render_estimate_prompt(
    question: str, yes_price: float, brief_text: str, historical_context: str = "(none)"
) -> str:
    template = _load_prompt()
    return (
        template.replace("{question}", question)
        .replace("{yes_price}", f"{yes_price:.4f}")
        .replace("{brief}", brief_text)
        .replace("{historical_context}", historical_context)
    )


def _usage(msg) -> tuple[int, int]:
    usage = getattr(msg, "usage", None)
    if usage is None:
        return 0, 0
    return int(getattr(usage, "input_tokens", 0) or 0), int(getattr(usage, "output_tokens", 0) or 0)


def complete_estimate(
    user_msg: str, model: str | None = None
) -> tuple[PredictionResult, int, int, int]:
    settings = get_settings()
    if not settings.ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Set it in your environment to run predictions."
        )
    try:
        import anthropic
    except Exception as exc:
        raise RuntimeError(f"anthropic SDK not available: {exc}") from exc
    chosen = model or settings.ANTHROPIC_MODEL
    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    from src.llm.usage import track_messages_create

    msg = track_messages_create(
        client,
        model=chosen,
        operation="probability_prediction",
        max_tokens=800,
        messages=[{"role": "user", "content": user_msg}],
    )
    calls = 1
    input_tokens, output_tokens = _usage(msg)
    try:
        return _parse(_extract_text(msg)), input_tokens, output_tokens, calls
    except (json.JSONDecodeError, ValidationError) as exc:
        log.warning("Prediction JSON invalid, retrying once: %s", exc)
        retry = track_messages_create(
            client,
            model=chosen,
            operation="json_retry",
            max_tokens=800,
            messages=[
                {"role": "user", "content": user_msg},
                {
                    "role": "user",
                    "content": "Your previous reply was not valid JSON. Respond ONLY with a single JSON object matching the schema. No prose, no code fences.",
                },
            ],
        )
        calls = 2
        extra_in, extra_out = _usage(retry)
        try:
            parsed = _parse(_extract_text(retry))
        except Exception as exc2:
            log.exception("Prediction retry failed")
            raise RuntimeError(
                f"LLM returned malformed JSON twice: {type(exc2).__name__}"
            ) from exc2
        return parsed, input_tokens + extra_in, output_tokens + extra_out, calls


def estimate(
    market: Market, brief: ResearchBrief, historical_context: str | None = None
) -> PredictionResult:
    brief_text = (
        f"summary: {brief.summary}\nbull: {brief.bull_narrative}\nbear: {brief.bear_narrative}"
    )
    user_msg = render_estimate_prompt(
        market.question,
        float(market.yes_price),
        brief_text,
        historical_context or "(none)",
    )
    parsed, _input_tokens, _output_tokens, _calls = complete_estimate(user_msg)
    return parsed
