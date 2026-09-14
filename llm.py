# llm.py
"""
The single place every LLM call goes through.

Extracted from rag_core so that utils.py (intent parsing) and
knowledge_graph.py (triple extraction) use the same pooling, quota handling and
accounting. Previously each made its own bare client call, which meant a
rate-limit refusal there retried immediately and bypassed the fallback chain
entirely.

Two rules this module exists to enforce:

1. NEVER retry a quota refusal. Rate limits are reported per model, and every
   retry spends more of an allowance the provider has just said is gone. A
   single question once produced three 429s in 132ms because generic
   `except Exception` fallbacks treated a 429 as "this parameter is
   unsupported, try again without it".

2. Rate limits are PER MODEL, so exhausting one does not exhaust the others.
   Walking a chain of models multiplies the daily allowance instead of sharing
   one — which is what lets a second question succeed after the first has used
   up the primary model's budget.

Depends only on config, factory and cache. Never import rag_core or utils here.
"""

import re
import logging
from typing import List, Dict, Optional

import config
from factory import llm_clients, LLM_CHAIN
from cache import (record_token_usage, record_model_tokens,
                   mark_model_exhausted, model_available_in)


class QuotaExceeded(Exception):
    """The provider refused for quota reasons, not because the request was bad."""

    def __init__(self, message: str, retry_after: Optional[str] = None,
                 scope: str = "quota", model: Optional[str] = None):
        super().__init__(message)
        self.retry_after = retry_after
        self.scope = scope          # "per-minute" | "per-day" | "quota"
        self.model = model


_RETRY_AFTER_RE = re.compile(r"try again in ([0-9hms.]+)", re.IGNORECASE)


def as_quota_error(exc: Exception) -> Optional[QuotaExceeded]:
    """Recognise a rate-limit / quota refusal, or return None."""
    text = str(exc)
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None)
    if status != 429 and "rate_limit" not in text and "429" not in text:
        return None

    m = _RETRY_AFTER_RE.search(text)
    # The provider writes "try again in 29m21.696s." — the sentence-ending
    # period must not become part of the duration shown to the user.
    retry_after = m.group(1).rstrip(".") if m else None

    low = text.lower()
    if "per day" in low or "(tpd)" in low or "tokens per day" in low:
        scope = "per-day"
    elif "per minute" in low or "(tpm)" in low:
        scope = "per-minute"
    else:
        scope = "quota"
    return QuotaExceeded(text, retry_after=retry_after, scope=scope)


def is_bad_parameter(exc: Exception) -> bool:
    """A 400-class complaint about an argument we can drop and retry."""
    if as_quota_error(exc):
        return False
    text = str(exc).lower()
    return any(k in text for k in (
        "unsupported", "unrecognized", "not supported", "invalid_request",
        "unknown parameter", "does not support", "invalid parameter",
    ))


def parse_retry_seconds(retry_after: Optional[str]) -> Optional[float]:
    """'29m21.696s' / '2.5s' / '1h5m' -> seconds."""
    if not retry_after:
        return None
    total, found = 0.0, False
    for value, unit in re.findall(r"([0-9.]+)\s*([hms])", retry_after):
        try:
            total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
            found = True
        except ValueError:
            continue
    return total if found else None


def _call_one(client, model: str, base: dict, json_mode: bool):
    """
    One model attempt, dropping optional parameters it does not support.

    Parameter fallbacks fire ONLY for 400-class complaints. A quota refusal is
    raised straight through so the caller can move to the next model.
    """
    payload = dict(base, model=model)

    if config.LLM_REASONING_EFFORT:
        try:
            return client.chat.completions.create(
                **payload, reasoning_effort=config.LLM_REASONING_EFFORT
            )
        except Exception as e:
            quota = as_quota_error(e)
            if quota:
                quota.model = model
                raise quota from e
            if not is_bad_parameter(e):
                raise
            logging.debug(f"{model}: reasoning_effort unsupported; retrying without it.")

    try:
        return client.chat.completions.create(**payload)
    except Exception as e:
        quota = as_quota_error(e)
        if quota:
            quota.model = model
            raise quota from e
        if json_mode and is_bad_parameter(e):
            logging.debug(f"{model}: JSON mode unsupported; retrying without it.")
            payload.pop("response_format", None)
            return client.chat.completions.create(**payload)
        raise


def create(messages: List[Dict], temperature: float, max_tokens: int,
           stream: bool = False, json_mode: bool = False,
           providers: Optional[List[str]] = None):
    """
    Call the first available model in the fallback chain.

    A model that refuses on quota is benched for its stated reset period and the
    next is tried. QuotaExceeded is raised only when every model is unavailable.

    `providers` restricts the chain to those providers for this call only — it
    never widens it. An OFFLINE job (FAQ generation, page summarisation) passes
    `["local"]` so it runs entirely on an unmetered endpoint instead of spending
    the 200,000 token/day allowance that live questions need (invariant 32).
    Restricting to a provider that is not configured raises QuotaExceeded, which
    is correct: the caller asked for something this deployment cannot do.
    """
    base = dict(messages=messages, temperature=temperature,
                max_tokens=max_tokens, stream=stream)
    if json_mode:
        base["response_format"] = {"type": "json_object"}

    try:
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        estimated = int(prompt_chars / config.CHARS_PER_TOKEN) + max_tokens
    except Exception:
        estimated = max_tokens

    last_quota: Optional[QuotaExceeded] = None
    benched: List[str] = []
    primary = LLM_CHAIN[0]["model"] if LLM_CHAIN else None

    for entry in LLM_CHAIN:
        model, provider = entry["model"], entry["provider"]
        if providers and provider not in providers:
            continue
        client = llm_clients.get(provider)
        if client is None:
            continue

        wait = model_available_in(model)
        if wait > 0:
            benched.append(f"{model} ({wait / 60:.0f}m)")
            continue

        try:
            result = _call_one(client, model, base, json_mode)
            if model != primary:
                logging.info(f"[LLM] Answered with fallback model {model}.")
            record_token_usage(estimated)
            record_model_tokens(model, estimated)
            return result
        except QuotaExceeded as q:
            last_quota = q
            seconds = (parse_retry_seconds(q.retry_after)
                       or (config.QUOTA_COOLDOWN_DAILY if q.scope == "per-day"
                           else config.QUOTA_COOLDOWN_DEFAULT))
            mark_model_exhausted(model, seconds, reason=q.scope)
            logging.info(f"[LLM] {model} out of quota ({q.scope}); trying the next model.")
            continue
        except Exception as e:
            # A model-specific failure must not sink the query while others remain.
            logging.warning(f"[LLM] {model} failed ({type(e).__name__}: {e}); "
                            "trying the next model.")
            continue

    if benched:
        logging.error(f"[LLM] All models unavailable. Benched: {', '.join(benched)}")
    if last_quota:
        raise last_quota
    raise RuntimeError("No language model in the fallback chain could be reached.")


def chat(messages: List[Dict], temperature: float, max_tokens: int,
         json_mode: bool = False, providers: Optional[List[str]] = None):
    """Non-streaming completion through the pool."""
    return create(messages, temperature, max_tokens, stream=False,
                  json_mode=json_mode, providers=providers)


def quota_message(q: QuotaExceeded) -> str:
    """
    What the user sees when every model's allowance is gone.

    Names the limit, when it clears, and what to do — a bare "an error occurred"
    leaves someone staring at a broken product with no idea it will work again.
    """
    when = f" The soonest resets in about **{q.retry_after}**." if q.retry_after else ""
    if q.scope == "per-day":
        return (
            "**Every available model has used up its daily allowance.**"
            f"{when}\n\n"
            "Previously asked questions still answer instantly from the cache. "
            "To add capacity: set `OPENROUTER_API_KEY` to bring more models into "
            "the pool, or upgrade the Groq plan at "
            "https://console.groq.com/settings/billing"
        )
    if q.scope == "per-minute":
        return (
            "**Too many requests just now.** Every model in the pool is at its "
            f"per-minute limit.{when} Please wait a moment and ask again."
        )
    return (
        "**The language models are temporarily unavailable** because an account "
        f"limit was reached.{when} Please try again shortly."
    )


def pool_status() -> list:
    """[(model, provider, seconds_until_available, tokens_today), ...] for the UI."""
    from cache import model_tokens_today
    out = []
    for entry in LLM_CHAIN:
        model = entry["model"]
        out.append((model, entry["provider"], model_available_in(model),
                    model_tokens_today(model)))
    return out
