"""
Model pool: quota classification, cooldowns and failover.

Two behaviours this protects:

1. A 429 is never retried. Rate limits are reported per model and every retry
   spends more of an allowance the provider has just said is gone. One question
   once produced three 429s in 132ms because generic `except Exception`
   fallbacks read a quota refusal as "this parameter is unsupported".

2. Rate limits are PER MODEL, so exhausting one leaves the others usable.
   Walking the chain is what lets a second question succeed after the first has
   used up the primary model's daily budget.
"""
import ast
import logging

import pytest

logging.disable(logging.CRITICAL)


def _load():
    """llm.py imports factory (torch); load its pure helpers by AST instead."""
    import re as _re
    import typing as _t
    tree = ast.parse(open("llm.py", encoding="utf-8").read())
    ns = {"re": _re, "logging": logging, "Optional": _t.Optional, "List": _t.List,
          "Dict": _t.Dict}
    wanted = {"QuotaExceeded", "as_quota_error", "is_bad_parameter",
              "parse_retry_seconds", "quota_message", "_RETRY_AFTER_RE"}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<llm>", "exec"), ns)
    return ns


NS = _load()
as_quota = NS["as_quota_error"]
is_bad_param = NS["is_bad_parameter"]
parse_secs = NS["parse_retry_seconds"]
quota_message = NS["quota_message"]
QuotaExceeded = NS["QuotaExceeded"]

TPD = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model "
       "`openai/gpt-oss-120b` ... on tokens per day (TPD): Limit 200000, Used "
       "199700, Requested 4378. Please try again in 29m21.696s.', "
       "'code': 'rate_limit_exceeded'}}")
TPM = ("Error code: 429 - {'error': {'message': 'Rate limit reached ... on tokens "
       "per minute (TPM): Limit 8000, Requested 9930. Please try again in 2.5s.'}}")


# ---------------------------------------------------------------
# Classification
# ---------------------------------------------------------------
def test_daily_and_minute_limits_are_distinguished():
    assert as_quota(Exception(TPD)).scope == "per-day"
    assert as_quota(Exception(TPM)).scope == "per-minute"


def test_retry_time_is_extracted_without_the_sentence_period():
    assert as_quota(Exception(TPD)).retry_after == "29m21.696s"
    assert as_quota(Exception(TPM)).retry_after == "2.5s"


def test_status_code_alone_is_enough():
    class E(Exception):
        status_code = 429
    assert as_quota(E("opaque")) is not None


@pytest.mark.parametrize("other", [
    "Connection timed out",
    "Error code: 400 - unknown parameter 'foo'",
    "Error code: 500 - internal server error",
])
def test_other_errors_are_not_misread_as_quota(other):
    assert as_quota(Exception(other)) is None


def test_quota_is_never_a_parameter_error():
    """The regression: this is what caused the triple 429."""
    assert is_bad_param(Exception(TPD)) is False
    assert is_bad_param(Exception(TPM)) is False


@pytest.mark.parametrize("msg", [
    "unknown parameter 'reasoning_effort'",
    "response_format is not supported for this model",
    "invalid_request_error: unrecognized argument",
])
def test_real_parameter_errors_still_allow_the_retry(msg):
    assert is_bad_param(Exception(msg)) is True


# ---------------------------------------------------------------
# Cooldown arithmetic
# ---------------------------------------------------------------
@pytest.mark.parametrize("text,seconds", [
    ("2.5s", 2.5),
    ("45s", 45),
    ("29m21.696s", 29 * 60 + 21.696),
    ("1h5m", 3900),
    ("2h", 7200),
])
def test_retry_durations_convert_to_seconds(text, seconds):
    assert parse_secs(text) == pytest.approx(seconds)


@pytest.mark.parametrize("bad", [None, "", "soon", "later"])
def test_unparseable_durations_return_none(bad):
    """Caller then applies a scope-appropriate default rather than guessing."""
    assert parse_secs(bad) is None


# ---------------------------------------------------------------
# User-facing message
# ---------------------------------------------------------------
def test_daily_message_points_at_adding_capacity():
    m = quota_message(as_quota(Exception(TPD)))
    assert "daily allowance" in m.lower()
    assert "29m21.696s" in m
    assert "OPENROUTER_API_KEY" in m      # how to widen the pool
    assert "cache" in m.lower()           # what still works meanwhile


def test_per_minute_message_says_wait_not_upgrade():
    m = quota_message(as_quota(Exception(TPM)))
    assert "wait" in m.lower()
    assert "daily allowance" not in m.lower()


def test_message_without_a_reset_time_reads_cleanly():
    m = quota_message(QuotaExceeded("429", retry_after=None, scope="quota"))
    assert "None" not in m
    assert "temporarily unavailable" in m.lower()


def test_quota_messages_stay_out_of_the_answer_cache():
    """Caching one would outlive the limit it describes."""
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    markers = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_FAILURE_MARKERS":
            markers = [e.value for e in node.value.elts]
    assert markers, "_FAILURE_MARKERS not found"
    for text in (quota_message(as_quota(Exception(TPD))),
                 quota_message(as_quota(Exception(TPM)))):
        assert any(m in text[:300].lower() for m in markers)


# ---------------------------------------------------------------
# Chain configuration
# ---------------------------------------------------------------
def test_chain_has_more_than_one_model():
    """A single-model chain cannot fail over, which is the whole point."""
    import config
    assert len(config.LLM_FALLBACK_CHAIN) >= 2


def test_chain_entries_are_well_formed():
    import config
    for e in config.LLM_FALLBACK_CHAIN:
        assert e.get("provider") and e.get("model")


def test_broken_model_is_not_in_the_chain():
    """qwen3.6-27b leaks its raw <think> block into answer content."""
    import config
    assert not any("qwen3.6" in e["model"] for e in config.LLM_FALLBACK_CHAIN)


def test_daily_cooldown_is_much_longer_than_the_minute_one():
    """A per-day refusal means hours; do not keep probing it every two minutes."""
    import config
    assert config.QUOTA_COOLDOWN_DAILY >= 10 * config.QUOTA_COOLDOWN_DEFAULT
