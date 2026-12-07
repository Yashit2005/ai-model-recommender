"""CostLatencyAgent: reconciles the bandit's stochastic cost/latency samples
against a deterministic estimate computed directly from the model catalog's
declared pricing/latency curve at the intake agent's token and complexity
estimates.

Blending toward the deterministic catalog estimate damps early-posterior noise
while letting the blend shift smoothly toward the learned ratio as n_pulls
grows. Also surfaces provider, tier, and context_window metadata.
"""
from src.agents.state import RouterState
from src.catalog import CATALOG_BY_ID, expected_cost_and_latency

BLEND_TOWARD_CATALOG = 0.6


def cost_latency_agent(state: RouterState) -> dict:
    est_tokens = state.get("context_tokens") or state["est_prompt_tokens"]
    complexity = state["complexity"]
    task_type = state["task_type"]
    candidates = []
    for model_id, sample in state["bandit_samples"].items():
        det_cost, det_latency = expected_cost_and_latency(
            model_id, est_tokens, complexity, task_type, CATALOG_BY_ID
        )
        confidence_in_sample = min(0.85, sample["n_pulls"] / (sample["n_pulls"] + 10))
        w_catalog = BLEND_TOWARD_CATALOG * (1 - confidence_in_sample)

        blended_cost = w_catalog * det_cost + (1 - w_catalog) * sample["cost_usd"]
        blended_latency = w_catalog * det_latency + (1 - w_catalog) * sample["latency_ms"]

        cat = CATALOG_BY_ID[model_id]
        candidates.append({
            "model_id": model_id,
            "quality": sample["quality"],
            "confidence": sample["confidence"],
            "cost_usd": blended_cost,
            "latency_ms": blended_latency,
            "posterior_mean_quality": sample["posterior_mean_quality"],
            "posterior_std_quality": sample["posterior_std_quality"],
            "n_pulls": sample["n_pulls"],
            "provider": cat["provider"],
            "tier": cat["tier"],
            "context_window": cat["context_window"],
        })
    return {"candidates": candidates}
