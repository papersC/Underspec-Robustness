"""Underspec-Robustness: Fixed-start interactive QA evaluation framework."""

from .config import (
    CANDIDATE_MODELS,
    DEFAULT_EXECUTION_CONFIG,
    MODEL_ROLES,
    OUTPUT_TOKEN_BUDGETS,
    WEAKNESS_BANDS,
    ExecutionConfig,
    ModelPricing,
    WeaknessBand,
)

__all__ = [
    "CANDIDATE_MODELS",
    "DEFAULT_EXECUTION_CONFIG",
    "MODEL_ROLES",
    "OUTPUT_TOKEN_BUDGETS",
    "WEAKNESS_BANDS",
    "ExecutionConfig",
    "ModelPricing",
    "WeaknessBand",
]
__version__ = "1.0.0"
