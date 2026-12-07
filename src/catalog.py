"""Shared model catalog loader and deterministic cost/latency curve helpers."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "models_catalog.json"

with open(CATALOG_PATH) as f:
    CATALOG = json.load(f)

MODELS: list[dict] = CATALOG["models"]
CATALOG_BY_ID: dict[str, dict] = {m["id"]: m for m in MODELS}

# Quality decay with instance complexity [0, 1] per model tier.
TIER_RESILIENCE: dict[str, float] = {
    "reasoning": 0.06,
    "flagship": 0.12,
    "open-weight": 0.21,
    "efficient": 0.30,
}

# Reasoning models emit internal thinking tokens (billed as output tokens);
# efficient models tend to be more concise.
TIER_OUTPUT_MULT: dict[str, float] = {
    "reasoning": 1.45,
    "flagship": 1.00,
    "open-weight": 1.00,
    "efficient": 0.85,
}

# Relative verbosity by task type (e.g. classification needs very few output
# tokens, whereas code generation or multi-step proofs emit much longer outputs).
TASK_OUTPUT_MULT: dict[str, float] = {
    "code_generation": 1.35,
    "summarization": 0.70,
    "creative_writing": 1.45,
    "math_reasoning": 1.35,
    "qa_factual": 1.00,
    "translation": 1.05,
    "classification": 0.25,
    "sentiment_analysis": 0.25,
    "data_extraction": 0.60,
    "conversational": 0.95,
}


def expected_output_tokens(
    tier: str,
    task_type: str,
    complexity: float,
    prompt_tokens: int,
) -> float:
    """Expected completion tokens (including thinking tokens for reasoning tier)."""
    task_mult = TASK_OUTPUT_MULT.get(task_type, 1.0)
    tier_mult = TIER_OUTPUT_MULT.get(tier, 1.0)
    raw = prompt_tokens * task_mult * (0.6 + 0.8 * complexity) * tier_mult
    return float(min(4000.0, max(15.0, raw)))


def expected_cost_and_latency(
    model_id: str,
    prompt_tokens: int,
    complexity: float = 0.5,
    task_type: str = "qa_factual",
    catalog_by_id: dict[str, dict] | None = None,
) -> tuple[float, float]:
    """Deterministic cost (USD) and latency (ms) from catalog pricing/latency curves."""
    cat = (catalog_by_id or CATALOG_BY_ID)[model_id]
    tier = cat.get("tier", "flagship")
    out_tokens = expected_output_tokens(tier, task_type, complexity, prompt_tokens)
    cost = (
        (prompt_tokens / 1000.0) * cat["cost_per_1k_input"]
        + (out_tokens / 1000.0) * cat["cost_per_1k_output"]
    )
    latency = (
        cat["base_latency_ms"] + cat["latency_per_1k_tokens_ms"] * (out_tokens / 1000.0)
    ) * (1.0 + 0.25 * complexity)
    return float(cost), float(latency)
