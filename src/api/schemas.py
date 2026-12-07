from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    task_description: str = Field(..., min_length=3, description="Free-text description of the task/prompt.")
    cost_weight: float = Field(0.34, ge=0, le=1)
    latency_weight: float = Field(0.33, ge=0, le=1)
    confidence_weight: float = Field(0.33, ge=0, le=1)
    context_tokens: int | None = Field(
        None, ge=1, description="Optional context size in tokens to filter incompatible windows and scale cost/latency."
    )
    explore: bool = Field(
        False, description="If true, draws one stochastic Thompson sample from the bandit posteriors; if false (default), uses deterministic posterior means."
    )


class CandidateResult(BaseModel):
    rank: int
    model_id: str
    provider: str
    tier: str
    context_window: int | None = None
    utility: float
    quality: float
    confidence: float
    cost_usd: float
    latency_ms: float
    pareto_optimal: bool
    n_pulls: int


class RecommendResponse(BaseModel):
    task_type: str
    task_type_confidence: float
    complexity: float
    est_prompt_tokens: int
    recommendation: str
    explanation: str
    needs_clarification: bool
    warnings: list[str]
    ranked: list[CandidateResult]


class FeedbackRequest(BaseModel):
    task_type: str
    model_id: str
    quality: float = Field(..., ge=0, le=1)
    confidence: float = Field(..., ge=0, le=1)
    cost_usd: float = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0)
