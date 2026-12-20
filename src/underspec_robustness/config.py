"""Exact experimental configurations from the manuscript."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class WeaknessBand:
    """Half-open weakness interval [lower, upper) over W_m = m_i / T_i."""

    name: str
    lower: float
    upper: float

    def contains(self, score: float) -> bool:
        return self.lower <= score < self.upper


WEAKNESS_BANDS: Dict[str, WeaknessBand] = {
    "low": WeaknessBand(name="low", lower=0.20, upper=0.40),
    "moderate": WeaknessBand(name="moderate", lower=0.40, upper=0.60),
    "high": WeaknessBand(name="high", lower=0.60, upper=0.80),
}

# Seven per-step output-token budgets evaluated in the paper (Table 3 / Section 3.5).
OUTPUT_TOKEN_BUDGETS: Tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384)

# Candidate assistant models evaluated in the paper (Table 2).
CANDIDATE_MODELS: Tuple[str, ...] = (
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
)

# Functional model roles (Table 2).
MODEL_ROLES: Dict[str, str] = {
    "benchmark_construction": "llama-3.3-70b-versatile",
    "user_simulator": "llama-3.1-8b-instant",
    "final_judge": "llama-3.3-70b-versatile",
}

# Seven Math500 categories reported in Section 4.1.
MATH500_CATEGORIES: Tuple[str, ...] = (
    "Algebra",
    "Intermediate Algebra",
    "Prealgebra",
    "Number Theory",
    "Precalculus",
    "Geometry",
    "Counting & Probability",
)


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token USD pricing for internal cost-efficiency tracking."""

    input_per_million_usd: float
    output_per_million_usd: float

    def compute_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1_000_000.0) * self.input_per_million_usd
            + (output_tokens / 1_000_000.0) * self.output_per_million_usd
        )


# Default illustrative pricing table (override via CLI/config with current provider rates).
DEFAULT_PRICING: Dict[str, ModelPricing] = {
    "openai/gpt-oss-20b": ModelPricing(input_per_million_usd=0.075, output_per_million_usd=0.30),
    "qwen/qwen3-32b": ModelPricing(input_per_million_usd=0.29, output_per_million_usd=0.59),
    "openai/gpt-oss-120b": ModelPricing(input_per_million_usd=0.15, output_per_million_usd=0.60),
}


@dataclass(frozen=True)
class ExecutionConfig:
    """Inference and execution configuration matching Table 3 of the manuscript."""

    base_url: str = "https://api.groq.com/openai/v1"
    temperature: float = 0.0
    max_interactive_turns: int = 5
    single_shot_turns: int = 1
    max_generation_attempts: int = 5
    request_timeout_s: float = 60.0
    max_api_retries: int = 6
    max_empty_retries: int = 3
    post_call_delay_s: float = 2.0
    backoff_base_s: float = 1.0
    simulator_max_tokens: int = 512
    judge_max_tokens: int = 1024
    construction_max_tokens: int = 2048
    output_budgets: Tuple[int, ...] = OUTPUT_TOKEN_BUDGETS
    candidate_models: Tuple[str, ...] = CANDIDATE_MODELS
    model_roles: Dict[str, str] = field(default_factory=lambda: dict(MODEL_ROLES))


DEFAULT_EXECUTION_CONFIG = ExecutionConfig()
