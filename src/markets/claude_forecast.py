from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from src.database import init_db
from src.markets.config import MarketStudyConfig
from src.markets.timing import parse_time, published_before
from src.prediction.probability_estimator import complete_estimate, render_estimate_prompt
from src.research.brief_generator import _deterministic_brief
from src.research.rss_researcher import _proper_nouns, _tokens, fetch_articles

INPUT_USD_PER_MILLION = 3.0
OUTPUT_USD_PER_MILLION = 15.0
SPEND_STOP_USD = 8.0
MAX_CALLS = 170
_SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")


def forecast_claude(records: list[dict[str, Any]], config: MarketStudyConfig) -> dict[str, Any]:
    init_db()
    post = _post_cutoff(records, config)
    cache = _load(config.llm_cache_path)
    by_id = {str(item["id"]): item for item in cache["forecasts"]}
    calls = int(cache.get("api_calls") or 0)
    retries = int(cache.get("retries") or 0)
    input_tokens = int(cache.get("input_tokens") or 0)
    output_tokens = int(cache.get("output_tokens") or 0)
    for index, row in enumerate(post, start=1):
        prompt, article_count = _prompt_for(row)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cached = by_id.get(str(row["id"]))
        if cached and cached.get("prompt_sha256") == digest and "probability" in cached:
            continue
        spent = _usd(input_tokens, output_tokens)
        if spent >= SPEND_STOP_USD or calls >= MAX_CALLS:
            cache["stopped"] = "budget_or_call_cap"
            _write(config.llm_cache_path, cache)
            break
        try:
            parsed, used_in, used_out, used_calls = _call(prompt, config.model_id)
        except Exception as exc:
            name = type(exc).__name__
            by_id[str(row["id"])] = {
                "id": str(row["id"]),
                "prompt_sha256": digest,
                "forecast_time": row["forecast_time"],
                "had_articles": article_count > 0,
                "n_articles": article_count,
                "article_source": "google_news_rss",
                "error": name,
            }
            calls += 1
            _store(cache, by_id, calls, retries, input_tokens, output_tokens, config)
            if name in {"AuthenticationError", "PermissionDeniedError"}:
                cache["stopped"] = "auth"
                _write(config.llm_cache_path, cache)
                break
            continue
        calls += used_calls
        retries += max(0, used_calls - 1)
        input_tokens += used_in
        output_tokens += used_out
        by_id[str(row["id"])] = {
            "id": str(row["id"]),
            "prompt_sha256": digest,
            "forecast_time": row["forecast_time"],
            "had_articles": article_count > 0,
            "n_articles": article_count,
            "article_source": "google_news_rss",
            "probability": parsed.estimated_probability,
            "confidence": parsed.confidence,
            "reasoning_summary": parsed.reasoning_summary,
            "main_bull_case": parsed.main_bull_case,
            "main_bear_case": parsed.main_bear_case,
            "key_uncertainties": parsed.key_uncertainties,
            "input_tokens": used_in,
            "output_tokens": used_out,
            "model_id": config.model_id,
        }
        _store(cache, by_id, calls, retries, input_tokens, output_tokens, config)
        print(
            f"{index}/{len(post)} articles={article_count} calls={calls} usd={_usd(input_tokens, output_tokens):.4f}",
            flush=True,
        )
    return _load(config.llm_cache_path)


def _call(prompt: str, model: str):
    try:
        return complete_estimate(prompt, model)
    except RuntimeError:
        raise
    except Exception as exc:
        if type(exc).__name__ in {"AuthenticationError", "PermissionDeniedError"}:
            raise
        return complete_estimate(prompt, model)


def _prompt_for(row: dict[str, Any]) -> tuple[str, int]:
    forecast = parse_time(row["forecast_time"])
    articles: list[dict[str, Any]] = []
    if forecast is not None:
        url = _news_url(str(row["question"]), forecast)
        if url:
            try:
                found = fetch_articles(str(row["question"]), [url], max_per_feed=20, max_total=20)
            except Exception:
                found = []
            articles = published_before(found, forecast)
    brief = _deterministic_brief(str(row["question"]), articles)
    text = (
        f"summary: {brief['summary']}\n"
        f"bull: {brief['bull_narrative']}\n"
        f"bear: {brief['bear_narrative']}"
    )
    prompt = render_estimate_prompt(str(row["question"]), float(row["yes_price"]), text, "(none)")
    return prompt, len(articles)


def _news_url(question: str, forecast: dt.datetime) -> str:
    terms = list(_proper_nouns(question))[:5] or list(_tokens(question))[:6]
    if not terms:
        return ""
    start = (forecast - dt.timedelta(days=14)).date().isoformat()
    end = (forecast + dt.timedelta(days=1)).date().isoformat()
    query = f"{' '.join(terms)} after:{start} before:{end}"
    return "https://news.google.com/rss/search?" + urlencode(
        {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    )


def _post_cutoff(records: list[dict[str, Any]], config: MarketStudyConfig) -> list[dict[str, Any]]:
    chosen = []
    for row in records:
        stamp = parse_time(row.get("resolution_time"))
        if stamp is None or stamp.date() < config.training_data_cutoff:
            continue
        chosen.append(row)
    chosen.sort(key=lambda row: str(row["forecast_time"]))
    return chosen


def _usd(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens / 1_000_000 * INPUT_USD_PER_MILLION
        + output_tokens / 1_000_000 * OUTPUT_USD_PER_MILLION
    )


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "model_id": "claude-sonnet-4-6",
            "input_usd_per_million": INPUT_USD_PER_MILLION,
            "output_usd_per_million": OUTPUT_USD_PER_MILLION,
            "api_calls": 0,
            "retries": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_usd": 0.0,
            "forecasts": [],
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _store(
    cache: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
    calls: int,
    retries: int,
    input_tokens: int,
    output_tokens: int,
    config: MarketStudyConfig,
) -> None:
    cache["model_id"] = config.model_id
    cache["input_usd_per_million"] = INPUT_USD_PER_MILLION
    cache["output_usd_per_million"] = OUTPUT_USD_PER_MILLION
    cache["api_calls"] = calls
    cache["retries"] = retries
    cache["input_tokens"] = input_tokens
    cache["output_tokens"] = output_tokens
    cache["estimated_usd"] = _usd(input_tokens, output_tokens)
    cache["forecasts"] = [by_id[key] for key in sorted(by_id)]
    _write(config.llm_cache_path, cache)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text)
