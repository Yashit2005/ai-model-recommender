"""CostLatencyAgent: reconciles the bandit's stochastic cost/latency samples
against a deterministic estimate computed directly from the model catalog's
declared pricing/latency curve at the intake agent's token estimate.

The bandit's posterior sample is useful for exploration, but early on (few
pulls) it can be noisy for cost/latency specifically since those posteriors
start wide. Blending 60% toward the deterministic catalog estimate and 40%
toward the sampled value damps that early-noise without throwing away the
bandit's ability to shift its estimate as real usage data narrows the
posterior over time (as n_pulls grows the sampled value naturally tightens
around the true mean, so the blend converges to the learned estimate).
"""
from src.agents.state import RouterState
from src.bandit import CATALOG_BY_ID

BLEND_TOWARD_CATALOG = 0.6


def _deterministic_estimate(model_id: str, est_tokens: int) -> tuple[float, float]:
    cat = CATALOG_BY_ID[model_id]
    output_tokens = est_tokens * 0.9
    cost = (est_tokens / 1000) * cat["cost_per_1k_input"] + (output_tokens / 1000) * cat["cost_per_1k_output"]
    latency = cat["base_latency_ms"] + cat["latency_per_1k_tokens_ms"] * (output_tokens / 1000)
    return cost, latency


def cost_latency_agent(state: RouterState) -> dict:
    est_tokens = state["est_prompt_tokens"]
    candidates = []
    for model_id, sample in state["bandit_samples"].items():
        det_cost, det_latency = _deterministic_estimate(model_id, est_tokens)
        # posteriors that have seen more pulls get trusted more; scale the
        # blend weight toward the (increasingly reliable) sampled value.
        confidence_in_sample = min(0.85, sample["n_pulls"] / (sample["n_pulls"] + 10))
        w_catalog = BLEND_TOWARD_CATALOG * (1 - confidence_in_sample)

        blended_cost = w_catalog * det_cost + (1 - w_catalog) * sample["cost_usd"]
        blended_latency = w_catalog * det_latency + (1 - w_catalog) * sample["latency_ms"]

        candidates.append({
            "model_id": model_id,
            "quality": sample["quality"],
            "confidence": sample["confidence"],
            "cost_usd": blended_cost,
            "latency_ms": blended_latency,
            "posterior_mean_quality": sample["posterior_mean_quality"],
            "posterior_std_quality": sample["posterior_std_quality"],
            "n_pulls": sample["n_pulls"],
            "provider": CATALOG_BY_ID[model_id]["provider"],
            "tier": CATALOG_BY_ID[model_id]["tier"],
        })
    return {"candidates": candidates}
