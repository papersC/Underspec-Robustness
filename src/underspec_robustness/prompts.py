"""Loader and renderer for verbatim prompt templates from Appendix A and B."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

PROMPT_FILES = {
    "rubric_extraction": "benchmark_construction/rubric_extraction.txt",
    "weak_query_generation": "benchmark_construction/weak_query_generation.txt",
    "weak_query_quality_check": "benchmark_construction/weak_query_quality_check.txt",
    "weak_query_revision": "benchmark_construction/weak_query_revision.txt",
    "candidate_assistant_system": "interactive_evaluation/candidate_assistant_system.txt",
    "user_simulator_system": "interactive_evaluation/user_simulator_system.txt",
    "user_simulator_turn": "interactive_evaluation/user_simulator_turn.txt",
    "final_interaction_judge": "interactive_evaluation/final_interaction_judge.txt",
}

_PLACEHOLDER_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def default_prompts_dir() -> Path:
    """Locate the repository-level prompts/ directory."""
    candidate = Path(__file__).resolve().parents[2] / "prompts"
    if candidate.is_dir():
        return candidate
    cwd_candidate = Path.cwd() / "prompts"
    if cwd_candidate.is_dir():
        return cwd_candidate
    raise FileNotFoundError(
        f"Could not locate prompts directory at {candidate} or {cwd_candidate}."
    )


def load_prompt(name: str, prompts_dir: Path | None = None) -> str:
    """Load a verbatim prompt template by key."""
    if name not in PROMPT_FILES:
        valid = ", ".join(sorted(PROMPT_FILES))
        raise KeyError(f"Unknown prompt '{name}'. Valid keys: {valid}")
    base = prompts_dir if prompts_dir is not None else default_prompts_dir()
    path = base / PROMPT_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(
    name: str,
    variables: Mapping[str, str] | None = None,
    prompts_dir: Path | None = None,
) -> str:
    """Render a prompt template, checking that all {{PLACEHOLDER}} keys are supplied."""
    template = load_prompt(name, prompts_dir=prompts_dir)
    vars_map = dict(variables or {})
    required = set(_PLACEHOLDER_RE.findall(template))
    missing = sorted(required - set(vars_map.keys()))
    if missing:
        raise ValueError(
            f"Missing template variables for prompt '{name}': {', '.join(missing)}"
        )

    def _replace(match: re.Match[str]) -> str:
        return str(vars_map[match.group(1)])

    return _PLACEHOLDER_RE.sub(_replace, template)
