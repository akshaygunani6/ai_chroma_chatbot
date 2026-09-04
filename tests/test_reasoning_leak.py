"""
Leaked chain-of-thought must never reach the user.

Two models were caught doing this while benchmarking the fallback pool:
  * qwen/qwen3.6-27b            writes a literal <think> block
  * nvidia/nemotron-3.5-lightning opens with "Here's a thinking process:"
    followed by numbered deliberation

Both are excluded from the chain, but free-tier model quality shifts week to
week, so the guard is enforced at runtime rather than trusted to the model list.
"""
import ast
import logging

import pytest

logging.disable(logging.CRITICAL)


def _load():
    import re as _re
    import typing as _t
    tree = ast.parse(open("rag_core.py", encoding="utf-8").read())
    ns = {"re": _re, "logging": logging, "Generator": _t.Generator}
    wanted = {"strip_reasoning_preamble", "_drop_leaked_reasoning",
              "_REASONING_OPENERS", "_REASONING_CLOSERS", "_LEAK_PROBE_CHARS"}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rag_core>", "exec"), ns)
    return ns["strip_reasoning_preamble"], ns["_drop_leaked_reasoning"]


strip, drop_stream = _load()

REAL_ANSWER = ("**NIPPON INDIA Large Cap** leads with a 10-year SIP return of "
               "17.04 percent, followed by MIRAE ASSET at 16.93 percent. " * 4)


# ---------------------------------------------------------------
# Tagged blocks
# ---------------------------------------------------------------
def test_think_tags_are_removed():
    text = f"<think>\nThe user wants funds. Let me check the table.\n</think>\n\n{REAL_ANSWER}"
    assert strip(text).startswith("**NIPPON INDIA")
    assert "<think>" not in strip(text)


@pytest.mark.parametrize("tag", ["think", "thinking", "reasoning"])
def test_all_tag_variants(tag):
    text = f"<{tag}>deliberation here</{tag}>\n\n{REAL_ANSWER}"
    assert "deliberation" not in strip(text)


# ---------------------------------------------------------------
# Untagged preambles (the nemotron case)
# ---------------------------------------------------------------
def test_regression_nemotron_thinking_process():
    """The exact opener observed from nvidia/nemotron-3.5-lightning."""
    text = ("Here's a thinking process:\n"
            "1. **Analyze User Input:** the user provides a context table.\n"
            "2. **Constraints:** answer using only the context.\n"
            "\n"
            + REAL_ANSWER)
    out = strip(text)
    assert "thinking process" not in out.lower()
    assert "Analyze User Input" not in out
    assert out.startswith("**NIPPON INDIA")


@pytest.mark.parametrize("opener", [
    "Here's a thinking process:",
    "Here is my thinking process:",
    "Let me think through this step by step:",
    "**Thinking:**",
])
def test_untagged_openers_are_stripped(opener):
    text = f"{opener}\nSome deliberation lines here.\n\n{REAL_ANSWER}"
    assert "deliberation" not in strip(text)


# ---------------------------------------------------------------
# Must not damage legitimate answers
# ---------------------------------------------------------------
def test_normal_answer_is_untouched():
    assert strip(REAL_ANSWER) == REAL_ANSWER


def test_answer_that_merely_mentions_thinking_is_kept():
    """Conservative: only a leading marker triggers stripping."""
    text = ("Design thinking is a process for solving problems.\n\n"
            "It has five stages: empathise, define, ideate, prototype, test.")
    assert strip(text) == text


def test_answer_discussing_reasoning_mid_text_is_kept():
    text = f"{REAL_ANSWER}\n\nHere's a thinking process you could follow next."
    assert strip(text) == text


@pytest.mark.parametrize("empty", ["", None])
def test_degenerate_input(empty):
    assert strip(empty) == empty


def test_preamble_with_no_following_content_is_left_alone():
    """Never return an empty answer — a bad strip is worse than a leak."""
    text = "Here's a thinking process: I should look at the table."
    assert strip(text) == text


# ---------------------------------------------------------------
# Streaming wrapper
# ---------------------------------------------------------------
def run(chunks):
    return "".join(drop_stream(iter(chunks)))


def test_streaming_strips_a_leak_split_across_chunks():
    chunks = ["Here's a think", "ing process:\n1. consider the table\n\n"] + \
             [REAL_ANSWER[i:i + 40] for i in range(0, len(REAL_ANSWER), 40)]
    out = run(chunks)
    assert "thinking process" not in out.lower()
    assert "NIPPON INDIA" in out


def test_streaming_passes_clean_answers_through_unchanged():
    chunks = [REAL_ANSWER[i:i + 30] for i in range(0, len(REAL_ANSWER), 30)]
    assert run(chunks) == REAL_ANSWER


def test_short_clean_answer_is_not_lost():
    """Answers below the probe size must still be emitted."""
    assert run(["The CEO is Vivek Dhawan."]) == "The CEO is Vivek Dhawan."


def test_empty_stream_yields_nothing():
    assert run([]) == ""
