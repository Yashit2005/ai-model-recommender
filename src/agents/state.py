"""Shared state schema passed between LangGraph nodes."""
from typing import TypedDict


class RouterState(TypedDict, total=False):
    # -- input --
    raw_text: str
    cost_weight: float
    latency_weight: float
    confidence_weight: float
    context_tokens: int | None
    explore: bool

    # -- intake agent output --
    task_type: str
    task_type_confidence: float
    complexity: float
    est_prompt_tokens: int

    # -- meta-learner agent output --
    meta_predictions: list[dict]  # one row per candidate model

    # -- bandit agent output --
    bandit_samples: dict  # model_id -> sampled metrics

    # -- cost/latency reconciliation agent output --
    candidates: list[dict]  # merged rows ready for scoring

    # -- optimizer agent output --
    ranked: list[dict]

    # -- routing / gating --
    needs_clarification: bool
    warnings: list[str]

    # -- explainer agent output --
    explanation: str
    recommendation: str
    top_alternatives: list[dict]
