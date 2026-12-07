"""FastAPI backend exposing the LangGraph multi-agent COMPASS pipeline.

Run locally with:
    uvicorn src.api.main:app --reload

The GitHub Pages demo (docs/) runs a distilled version of this logic entirely
client-side (see src/export/export_client_bundle.py) so it works with zero
backend -- this API is for running the *real* trained meta-learner + live
Bayesian bandit (with posteriors that persist and improve across requests via
POST /feedback), e.g. when demoing locally or wiring up a real LLM-calling
client.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.agents.bandit_agent import get_router
from src.agents.graph import recommend
from src.api.schemas import FeedbackRequest, RecommendRequest, RecommendResponse

app = FastAPI(
    title="COMPASS API",
    description="Meta-learned, Bayesian-bandit LLM router optimizing for cost, latency, and response confidence.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def post_recommend(req: RecommendRequest):
    result = recommend(
        raw_text=req.task_description,
        cost_weight=req.cost_weight,
        latency_weight=req.latency_weight,
        confidence_weight=req.confidence_weight,
        context_tokens=req.context_tokens,
        explore=req.explore,
    )
    return RecommendResponse(
        task_type=result["task_type"],
        task_type_confidence=result["task_type_confidence"],
        complexity=result["complexity"],
        est_prompt_tokens=result["est_prompt_tokens"],
        recommendation=result["recommendation"],
        explanation=result["explanation"],
        needs_clarification=result["needs_clarification"],
        warnings=result["warnings"],
        ranked=result["ranked"],
    )


@app.post("/feedback")
def post_feedback(req: FeedbackRequest):
    """Closes the online-learning loop: record a real observed outcome for a
    (task_type, model) arm so the Bayesian bandit's posterior narrows/shifts."""
    router = get_router()
    if req.task_type not in router.contexts or req.model_id not in router.contexts[req.task_type]:
        raise HTTPException(400, "Unknown task_type/model_id combination -- call /recommend for this task_type first.")
    router.update(req.task_type, req.model_id, req.quality, req.confidence, req.cost_usd, req.latency_ms)
    arm = router.contexts[req.task_type][req.model_id]
    return {
        "status": "updated",
        "n_pulls": arm.n_pulls,
        "posterior_mean_quality": arm.quality.mean,
        "posterior_mean_confidence": arm.confidence.mean,
    }


@app.get("/models")
def list_models():
    from src.bandit import CATALOG_BY_ID
    return list(CATALOG_BY_ID.values())
