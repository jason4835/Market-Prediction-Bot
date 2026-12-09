from __future__ import annotations

_TEMPLATE = """You are a careful probabilistic forecaster. Estimate the probability that the question resolves YES.

{instructions}

MARKET QUESTION:
{question}

CURRENT MARKET YES PRICE: {price_line}

RESEARCH BRIEF:
{brief}

HISTORICAL CONTEXT:
(none)

Return a single JSON object and nothing else, with this shape:
{"estimated_probability": 0.0, "confidence": 0.0, "reasoning_summary": "one sentence"}

Rules:
- estimated_probability is a float in [0, 1].
- confidence is a float in [0, 1] and is not the same number as the probability.
- Do not include any text outside the JSON object.
"""

_MATCHED = (
    "Estimate the probability from the question and the research brief. "
    "If a market price is printed below, you may use it as one piece of evidence. "
    "If the price line says withheld, you have no price information: do not invent a price "
    "and do not substitute a guess of what traders believe."
)

_BASE_RATE = (
    "Start from an explicit base rate for this kind of event, then update that base rate "
    "using only the research brief. You are not told the market price. Do not invent a price "
    "and do not anchor on a guess of what traders believe."
)


def render_study_prompt(
    *,
    question: str,
    brief: str,
    price: float | None,
    instructions: str,
) -> str:
    price_line = "withheld" if price is None else f"{price:.4f}"
    return (
        _TEMPLATE.replace("{instructions}", instructions)
        .replace("{question}", question)
        .replace("{price_line}", price_line)
        .replace("{brief}", brief)
    )


def matched_instructions() -> str:
    return _MATCHED


def base_rate_instructions() -> str:
    return _BASE_RATE
