"""Unit tests for paper configuration constants and verbatim appendix prompts."""

import pytest

from underspec_robustness.config import (
    CANDIDATE_MODELS,
    DEFAULT_EXECUTION_CONFIG,
    MODEL_ROLES,
    OUTPUT_TOKEN_BUDGETS,
    WEAKNESS_BANDS,
)
from underspec_robustness.prompts import PROMPT_FILES, load_prompt, render_prompt


def test_exact_paper_constants():
    assert OUTPUT_TOKEN_BUDGETS == (256, 512, 1024, 2048, 4096, 8192, 16384)
    assert len(OUTPUT_TOKEN_BUDGETS) == 7
    assert CANDIDATE_MODELS == (
        "openai/gpt-oss-20b",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
    )
    assert MODEL_ROLES["benchmark_construction"] == "llama-3.3-70b-versatile"
    assert MODEL_ROLES["user_simulator"] == "llama-3.1-8b-instant"
    assert MODEL_ROLES["final_judge"] == "llama-3.3-70b-versatile"
    assert DEFAULT_EXECUTION_CONFIG.temperature == 0.0
    assert DEFAULT_EXECUTION_CONFIG.max_interactive_turns == 5
    assert DEFAULT_EXECUTION_CONFIG.max_api_retries == 6
    assert DEFAULT_EXECUTION_CONFIG.max_empty_retries == 3
    assert DEFAULT_EXECUTION_CONFIG.request_timeout_s == 60.0
    assert DEFAULT_EXECUTION_CONFIG.post_call_delay_s == 2.0


def test_weakness_band_boundaries():
    assert WEAKNESS_BANDS["low"].contains(0.20)
    assert not WEAKNESS_BANDS["low"].contains(0.40)
    assert WEAKNESS_BANDS["moderate"].contains(0.40)
    assert not WEAKNESS_BANDS["moderate"].contains(0.60)
    assert WEAKNESS_BANDS["high"].contains(0.60)
    assert not WEAKNESS_BANDS["high"].contains(0.80)


def test_all_eight_verbatim_prompts_load():
    assert len(PROMPT_FILES) == 8
    for key in PROMPT_FILES:
        text = load_prompt(key)
        assert len(text.strip()) > 100


def test_render_prompt_substitutes_and_validates():
    rendered = render_prompt(
        "rubric_extraction",
        {"ORIGINAL_QUESTION": "Find x if 2x = 6.", "GOLD_ANSWER": "3"},
    )
    assert "Find x if 2x = 6." in rendered
    assert "Gold answer: 3" in rendered
    assert "{{ORIGINAL_QUESTION}}" not in rendered

    with pytest.raises(ValueError, match="Missing template variables"):
        render_prompt("rubric_extraction", {"ORIGINAL_QUESTION": "Only question"})
