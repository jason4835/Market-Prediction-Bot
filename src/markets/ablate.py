from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.markets.articles import brief_text, kept_briefs
from src.markets.config import MarketStudyConfig
from src.markets.prompts import base_rate_instructions, matched_instructions, render_study_prompt
from src.markets.timing import parse_time

INPUT_USD_PER_MILLION = 3.0
OUTPUT_USD_PER_MILLION = 15.0
_SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")
_POINT_ARMS = (
    "app_anchor",
    "shown_news",
    "blind_news",
    "shown_none",
    "blind_none",
    "blind_base_rate",
)
_SAMPLE_ARM = "blind_news_k"
_DEFAULT_TOKENS = {
    "app_anchor": (650, 330),
    "compact": (600, 110),
}


def run_ablations(
    rows: list[dict[str, Any]],
    config: MarketStudyConfig,
    article_payload: dict[str, Any],
) -> dict[str, Any]:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")
    import anthropic

    post = _post(rows, config)
    llm_cache = _load_llm(config.llm_cache_path)
    ablation = _load_ablation(config.ablation_cache_path, config)
    articles = article_payload.get("articles") or {}
    spent = _spent(llm_cache, ablation)
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    means = _means_from_cache(llm_cache, ablation)
    k, _preview = _choose_plan(post, [], config, means, spent, llm_cache, ablation)
    ablation["consistency_k"] = k
    pilot = _pilot_rows(post, 6)
    print(
        json.dumps(
            {
                "stage": "pilot",
                "n": len(pilot),
                "consistency_k": k,
                "spent_usd": round(spent, 4),
                "budget_usd": config.study_budget_usd,
            }
        ),
        flush=True,
    )
    spent = _run_rows(client, pilot, config, llm_cache, ablation, articles, means, spent)
    if ablation.get("stopped"):
        return ablation
    selected = _select_rows(post, pilot, config, means, spent, k, llm_cache, ablation)
    rest = [row for row in selected if str(row["id"]) not in {str(item["id"]) for item in pilot}]
    estimate = _estimate_rows(rest, means, llm_cache, ablation, k)
    ablation["plan"] = {
        "n": len(selected),
        "consistency_k": k,
        "estimated_additional_usd": estimate,
        "spent_before_rest_usd": spent,
        "budget_usd": config.study_budget_usd,
    }
    _write_ablation(config.ablation_cache_path, ablation)
    print(
        json.dumps(
            {
                "stage": "plan",
                "n": len(selected),
                "rest": len(rest),
                "consistency_k": k,
                "estimated_additional_usd": round(estimate, 4),
                "spent_usd": round(spent, 4),
                "budget_usd": config.study_budget_usd,
            }
        ),
        flush=True,
    )
    if estimate > config.study_budget_usd - spent:
        ablation["stopped"] = "plan_over_budget"
        _write_ablation(config.ablation_cache_path, ablation)
        return ablation
    _run_rows(client, rest, config, llm_cache, ablation, articles, means, spent)
    return _load_ablation(config.ablation_cache_path, config)


def _run_rows(
    client: Any,
    rows: list[dict[str, Any]],
    config: MarketStudyConfig,
    llm_cache: dict[str, Any],
    ablation: dict[str, Any],
    articles: dict[str, Any],
    means: dict[str, list[float]],
    spent: float,
) -> float:
    del spent
    k = int(ablation.get("consistency_k") or config.consistency_k)
    lock = threading.Lock()
    state = {"reserved": 0.0, "stop": None}

    def room() -> float:
        return config.study_budget_usd - _spent(llm_cache, ablation) - state["reserved"]

    def one(index: int, row: dict[str, Any]) -> None:
        market_id = str(row["id"])
        with lock:
            if state["stop"]:
                return
            calls = _missing_calls(market_id, llm_cache, ablation, k)
            if not calls:
                return
            reserve = _worst_case(calls)
            if reserve > room():
                state["stop"] = "budget"
                return
            state["reserved"] += reserve
        record = articles.get(market_id)
        try:
            for arm, _sample_index in calls:
                if state["stop"] == "auth":
                    break
                prompt = _prompt_for(row, arm, record)
                temperature, max_tokens = _settings_for(arm)
                try:
                    parsed, used_in, used_out, used_calls = _complete(
                        client, prompt, config.model_id, temperature, max_tokens
                    )
                except Exception as exc:
                    with lock:
                        _store_error(
                            llm_cache, ablation, arm, row, prompt, type(exc).__name__, config
                        )
                        if type(exc).__name__ in {"AuthenticationError", "PermissionDeniedError"}:
                            state["stop"] = "auth"
                    continue
                with lock:
                    _store_success(
                        llm_cache,
                        ablation,
                        arm,
                        row,
                        prompt,
                        parsed,
                        used_in,
                        used_out,
                        used_calls,
                        temperature,
                        config,
                    )
                    _update_mean(means, arm, used_in, used_out)
        finally:
            with lock:
                state["reserved"] = max(0.0, state["reserved"] - reserve)
                current = _spent(llm_cache, ablation)
        print(f"study {index}/{len(rows)} spent={current:.4f} id={market_id}", flush=True)

    workers = 4 if len(rows) > 8 else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda item: one(*item), list(enumerate(rows, start=1))))
    if state["stop"]:
        ablation["stopped"] = state["stop"]
        print(
            json.dumps(
                {
                    "stage": "stop",
                    "reason": state["stop"],
                    "spent_usd": round(_spent(llm_cache, ablation), 4),
                }
            ),
            flush=True,
        )
    _write_ablation(config.ablation_cache_path, ablation)
    _write_llm(config.llm_cache_path, llm_cache)
    return _spent(llm_cache, ablation)


def _complete(
    client: Any,
    prompt: str,
    model: str,
    temperature: float | None,
    max_tokens: int,
):
    from src.prediction.probability_estimator import _extract_text, _parse

    message, used_in, used_out = _create(client, prompt, model, temperature, max_tokens, None)
    calls = 1
    try:
        return _parse(_extract_text(message)), used_in, used_out, calls
    except Exception:
        reminder = (
            "Your previous reply was not valid JSON. Respond ONLY with a single JSON object "
            "matching the schema. No prose, no code fences."
        )
        retry, extra_in, extra_out = _create(
            client, prompt, model, temperature, max_tokens, reminder
        )
        calls = 2
        parsed = _parse(_extract_text(retry))
        return parsed, used_in + extra_in, used_out + extra_out, calls


def _create(
    client: Any,
    prompt: str,
    model: str,
    temperature: float | None,
    max_tokens: int,
    reminder: str | None,
):
    messages = [{"role": "user", "content": prompt}]
    if reminder:
        messages.append({"role": "user", "content": reminder})
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    del temperature
    message = client.messages.create(**kwargs)
    usage = getattr(message, "usage", None)
    used_in = int(getattr(usage, "input_tokens", 0) or 0) if usage is not None else 0
    used_out = int(getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
    return message, used_in, used_out


def _prompt_for(row: dict[str, Any], arm: str, record: dict[str, Any] | None) -> str:
    from src.prediction.probability_estimator import render_estimate_prompt

    question = str(row["question"])
    price = float(row["yes_price"])
    use_news = arm not in {"shown_none", "blind_none"}
    articles = kept_briefs(record) if use_news else []
    text = brief_text(question, articles)
    if arm == "app_anchor":
        return render_estimate_prompt(question, price, text, "(none)")
    if arm == "blind_base_rate":
        return render_study_prompt(
            question=question,
            brief=text,
            price=None,
            instructions=base_rate_instructions(),
        )
    blinded = arm.startswith("blind")
    return render_study_prompt(
        question=question,
        brief=text,
        price=None if blinded else price,
        instructions=matched_instructions(),
    )


def _settings_for(arm: str) -> tuple[float | None, int]:
    if arm == "app_anchor":
        return None, 800
    if arm == _SAMPLE_ARM:
        return 1.0, 220
    return 0.0, 220


def _missing_calls(
    market_id: str, llm_cache: dict[str, Any], ablation: dict[str, Any], k: int
) -> list[tuple[str, int]]:
    calls = []
    if not _has_point(llm_cache, ablation, "app_anchor", market_id):
        calls.append(("app_anchor", 0))
    for arm in _POINT_ARMS:
        if arm == "app_anchor":
            continue
        if not _has_point(llm_cache, ablation, arm, market_id):
            calls.append((arm, 0))
    have = len(_samples(ablation, market_id))
    for index in range(have, k):
        calls.append((_SAMPLE_ARM, index))
    return calls


def _has_point(
    llm_cache: dict[str, Any], ablation: dict[str, Any], arm: str, market_id: str
) -> bool:
    if arm == "app_anchor":
        row = _llm_by_id(llm_cache).get(market_id)
        return bool(row and "probability" in row)
    row = (ablation.get("arms") or {}).get(arm, {}).get(market_id)
    return bool(row and "probability" in row)


def _samples(ablation: dict[str, Any], market_id: str) -> list[dict[str, Any]]:
    row = (ablation.get("arms") or {}).get(_SAMPLE_ARM, {}).get(market_id) or {}
    samples = row.get("samples") or []
    return [sample for sample in samples if "probability" in sample]


def _store_success(
    llm_cache: dict[str, Any],
    ablation: dict[str, Any],
    arm: str,
    row: dict[str, Any],
    prompt: str,
    parsed: Any,
    used_in: int,
    used_out: int,
    used_calls: int,
    temperature: float | None,
    config: MarketStudyConfig,
) -> None:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    market_id = str(row["id"])
    if arm == "app_anchor":
        _llm_by_id(llm_cache)[market_id] = {
            "id": market_id,
            "prompt_sha256": digest,
            "forecast_time": row.get("forecast_time"),
            "probability": parsed.estimated_probability,
            "confidence": parsed.confidence,
            "reasoning_summary": str(parsed.reasoning_summary)[:500],
            "main_bull_case": str(parsed.main_bull_case)[:400],
            "main_bear_case": str(parsed.main_bear_case)[:400],
            "key_uncertainties": [str(item)[:200] for item in parsed.key_uncertainties][:6],
            "input_tokens": used_in,
            "output_tokens": used_out,
            "model_id": config.model_id,
            "arm": arm,
        }
        _add_llm_usage(llm_cache, used_in, used_out, used_calls)
        _write_llm(config.llm_cache_path, llm_cache)
        return
    arms = ablation.setdefault("arms", {})
    if arm == _SAMPLE_ARM:
        bucket = arms.setdefault(arm, {})
        current = bucket.get(market_id) or {
            "id": market_id,
            "prompt_sha256": digest,
            "forecast_time": row.get("forecast_time"),
            "samples": [],
        }
        current.setdefault("samples", [])
        current.pop("error", None)
        current["samples"].append(
            {
                "probability": parsed.estimated_probability,
                "confidence": parsed.confidence,
                "input_tokens": used_in,
                "output_tokens": used_out,
            }
        )
        bucket[market_id] = current
    else:
        arms.setdefault(arm, {})[market_id] = {
            "id": market_id,
            "prompt_sha256": digest,
            "forecast_time": row.get("forecast_time"),
            "probability": parsed.estimated_probability,
            "confidence": parsed.confidence,
            "reasoning_summary": str(parsed.reasoning_summary)[:400],
            "input_tokens": used_in,
            "output_tokens": used_out,
            "temperature": temperature,
            "model_id": config.model_id,
        }
    _add_ablation_usage(ablation, used_in, used_out, used_calls)
    _write_ablation(config.ablation_cache_path, ablation)


def _store_error(
    llm_cache: dict[str, Any],
    ablation: dict[str, Any],
    arm: str,
    row: dict[str, Any],
    prompt: str,
    name: str,
    config: MarketStudyConfig,
) -> None:
    safe = _redact(name)
    market_id = str(row["id"])
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if arm == "app_anchor":
        current = _llm_by_id(llm_cache).get(market_id) or {"id": market_id}
        if "probability" not in current:
            current.update({"prompt_sha256": digest, "error": safe, "arm": arm})
            _llm_by_id(llm_cache)[market_id] = current
        _add_llm_usage(llm_cache, 0, 0, 1)
        _write_llm(config.llm_cache_path, llm_cache)
        return
    bucket = ablation.setdefault("arms", {}).setdefault(arm, {})
    current = bucket.get(market_id) or {"id": market_id, "prompt_sha256": digest}
    current["error"] = safe
    bucket[market_id] = current
    _add_ablation_usage(ablation, 0, 0, 1)
    _write_ablation(config.ablation_cache_path, ablation)


def _select_rows(
    rows: list[dict[str, Any]],
    pilot: list[dict[str, Any]],
    config: MarketStudyConfig,
    means: dict[str, list[float]],
    spent: float,
    k: int,
    llm_cache: dict[str, Any],
    ablation: dict[str, Any],
) -> list[dict[str, Any]]:
    remaining = config.study_budget_usd - spent
    chosen = [dict(row) for row in pilot]
    pools: dict[str, list[dict[str, Any]]] = {}
    pilot_ids = {str(row["id"]) for row in pilot}
    for row in rows:
        if str(row["id"]) in pilot_ids:
            continue
        pools.setdefault(str(row["category"]), []).append(row)
    for name in pools:
        pools[name] = sorted(pools[name], key=lambda row: str(row["forecast_time"]))
    guard = 0
    while guard < len(rows) + 5:
        guard += 1
        counts: dict[str, int] = {}
        for row in chosen:
            counts[str(row["category"])] = counts.get(str(row["category"]), 0) + 1
        eligible = [name for name, pool in pools.items() if pool]
        if not eligible:
            break
        eligible.sort(key=lambda name: (counts.get(name, 0), name))
        pool = pools[eligible[0]]
        row = pool.pop(0)
        cost = _estimate_rows([row], means, llm_cache, ablation, k) * 1.15
        if cost > remaining:
            continue
        remaining -= cost
        chosen.append(row)
    return chosen


def _choose_plan(
    rows: list[dict[str, Any]],
    pilot: list[dict[str, Any]],
    config: MarketStudyConfig,
    means: dict[str, list[float]],
    spent: float,
    llm_cache: dict[str, Any],
    ablation: dict[str, Any],
) -> tuple[int, list[dict[str, Any]]]:
    selected = pilot
    chosen_k = 1
    for k in (config.consistency_k, 3, 1):
        selected = _select_rows(rows, pilot, config, means, spent, k, llm_cache, ablation)
        chosen_k = k
        if len(selected) >= min(len(rows), 180) or k == 1:
            break
    return chosen_k, selected


def _estimate_rows(
    rows: list[dict[str, Any]],
    means: dict[str, list[float]],
    llm_cache: dict[str, Any],
    ablation: dict[str, Any],
    k: int,
) -> float:
    total = 0.0
    for row in rows:
        for arm, _index in _missing_calls(str(row["id"]), llm_cache, ablation, k):
            used_in, used_out = _mean_tokens(means, arm)
            total += _usd(used_in, used_out)
    return total


def _worst_case(calls: list[tuple[str, int]]) -> float:
    total = 0.0
    for arm, _index in calls:
        if arm == "app_anchor":
            total += _usd(900, 800)
        else:
            total += _usd(900, 220)
    return total


def _mean_tokens(means: dict[str, list[float]], arm: str) -> tuple[float, float]:
    key = "app_anchor" if arm == "app_anchor" else "compact"
    bucket = means.get(key)
    if bucket and bucket[2] > 0:
        return bucket[0] / bucket[2], bucket[1] / bucket[2]
    return _DEFAULT_TOKENS[key]


def _update_mean(means: dict[str, list[float]], arm: str, used_in: int, used_out: int) -> None:
    key = "app_anchor" if arm == "app_anchor" else "compact"
    bucket = means.setdefault(key, [0.0, 0.0, 0.0])
    bucket[0] += used_in
    bucket[1] += used_out
    bucket[2] += 1


def _means_from_cache(
    llm_cache: dict[str, Any], ablation: dict[str, Any]
) -> dict[str, list[float]]:
    means = {"app_anchor": [0.0, 0.0, 0.0], "compact": [0.0, 0.0, 0.0]}
    for row in _llm_by_id(llm_cache).values():
        if "probability" in row and row.get("input_tokens"):
            _update_mean(
                means, "app_anchor", int(row["input_tokens"]), int(row.get("output_tokens") or 0)
            )
    for arm, bucket in (ablation.get("arms") or {}).items():
        if not isinstance(bucket, dict):
            continue
        for row in bucket.values():
            if not isinstance(row, dict):
                continue
            if "probability" in row and row.get("input_tokens"):
                _update_mean(
                    means, arm, int(row["input_tokens"]), int(row.get("output_tokens") or 0)
                )
            for sample in row.get("samples") or []:
                if sample.get("input_tokens"):
                    _update_mean(
                        means,
                        _SAMPLE_ARM,
                        int(sample["input_tokens"]),
                        int(sample.get("output_tokens") or 0),
                    )
    return means


def _pilot_rows(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["category"]), []).append(row)
    picked = []
    for name in sorted(groups):
        if len(picked) >= count:
            break
        ordered = sorted(groups[name], key=lambda row: str(row["forecast_time"]))
        picked.append(ordered[len(ordered) // 2])
    return picked


def _post(rows: list[dict[str, Any]], config: MarketStudyConfig) -> list[dict[str, Any]]:
    chosen = []
    for row in rows:
        stamp = parse_time(row.get("resolution_time"))
        if stamp is None or stamp.date() < config.training_data_cutoff:
            continue
        chosen.append(row)
    chosen.sort(key=lambda row: str(row["forecast_time"]))
    return chosen


def _usd(used_in: float, used_out: float) -> float:
    return (
        used_in / 1_000_000 * INPUT_USD_PER_MILLION + used_out / 1_000_000 * OUTPUT_USD_PER_MILLION
    )


def _spent(llm_cache: dict[str, Any], ablation: dict[str, Any]) -> float:
    return float(llm_cache.get("estimated_usd") or 0.0) + float(
        ablation.get("estimated_usd") or 0.0
    )


def _add_llm_usage(cache: dict[str, Any], used_in: int, used_out: int, calls: int) -> None:
    cache["input_tokens"] = int(cache.get("input_tokens") or 0) + used_in
    cache["output_tokens"] = int(cache.get("output_tokens") or 0) + used_out
    cache["api_calls"] = int(cache.get("api_calls") or 0) + calls
    cache["estimated_usd"] = _usd(int(cache["input_tokens"]), int(cache["output_tokens"]))
    cache["input_usd_per_million"] = INPUT_USD_PER_MILLION
    cache["output_usd_per_million"] = OUTPUT_USD_PER_MILLION


def _add_ablation_usage(cache: dict[str, Any], used_in: int, used_out: int, calls: int) -> None:
    cache["input_tokens"] = int(cache.get("input_tokens") or 0) + used_in
    cache["output_tokens"] = int(cache.get("output_tokens") or 0) + used_out
    cache["api_calls"] = int(cache.get("api_calls") or 0) + calls
    cache["estimated_usd"] = _usd(int(cache["input_tokens"]), int(cache["output_tokens"]))


def _llm_by_id(cache: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "_by_id" not in cache:
        cache["_by_id"] = {
            str(item["id"]): item for item in cache.get("forecasts") or [] if isinstance(item, dict)
        }
    return cache["_by_id"]


def _load_llm(path: Any) -> dict[str, Any]:
    if not path.exists():
        return {
            "model_id": "claude-sonnet-4-6",
            "forecasts": [],
            "api_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_usd": 0.0,
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _write_llm(path: Any, cache: dict[str, Any]) -> None:
    by_id = _llm_by_id(cache)
    payload = {key: value for key, value in cache.items() if key != "_by_id"}
    payload["forecasts"] = [by_id[key] for key in sorted(by_id)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_ablation(path: Any, config: MarketStudyConfig) -> dict[str, Any]:
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.setdefault("arms", {})
        payload.setdefault("consistency_k", config.consistency_k)
        return payload
    return {
        "model_id": config.model_id,
        "input_usd_per_million": INPUT_USD_PER_MILLION,
        "output_usd_per_million": OUTPUT_USD_PER_MILLION,
        "budget_usd": config.study_budget_usd,
        "api_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_usd": 0.0,
        "consistency_k": config.consistency_k,
        "stopped": None,
        "arms": {},
    }


def _write_ablation(path: Any, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")


def _redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text)
