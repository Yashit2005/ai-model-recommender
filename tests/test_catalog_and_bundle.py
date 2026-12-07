import json
from pathlib import Path

from src.catalog import CATALOG_BY_ID, MODELS, TIER_RESILIENCE

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TASKS = {
    "code_generation", "summarization", "creative_writing", "math_reasoning",
    "qa_factual", "translation", "classification", "sentiment_analysis",
    "data_extraction", "conversational",
}


def test_catalog_contains_latest_models_and_valid_schema():
    assert len(MODELS) >= 20
    ids = {m["id"] for m in MODELS}
    for required in [
        "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-luna",
        "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
        "gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen",
        "deepseek-v4.1-flash", "deepseek-v4-pro",
        "grok-4.7", "llama-4-maverick", "llama-4-scout",
        "mistral-large-4", "qwen4-max", "command-a", "glm-5.4",
    ]:
        assert required in ids

    for m in MODELS:
        assert m["tier"] in TIER_RESILIENCE
        assert m["context_window"] > 0
        assert m["cost_per_1k_input"] > 0
        assert m["cost_per_1k_output"] > 0
        assert m["base_latency_ms"] > 0
        assert m["latency_per_1k_tokens_ms"] > 0
        assert set(m["base_quality"].keys()) == EXPECTED_TASKS
        assert all(0 < q <= 1.0 for q in m["base_quality"].values())


def test_client_bundle_matches_catalog():
    bundle_path = ROOT / "docs" / "data" / "model_bundle.json"
    assert bundle_path.exists()
    with open(bundle_path) as f:
        bundle = json.load(f)
    assert bundle["version"] >= 2
    assert len(bundle["catalog"]) == len(CATALOG_BY_ID)
    assert len(bundle["complexity_grid"]) == 5
    assert "output_multipliers" in bundle
    expected_rows = len(EXPECTED_TASKS) * len(bundle["complexity_grid"]) * len(CATALOG_BY_ID)
    assert len(bundle["meta_predictions"]) == expected_rows
