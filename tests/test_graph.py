from src.agents.graph import recommend
from src.bandit import CATALOG_BY_ID


def test_recommend_returns_full_schema():
    result = recommend(
        "Write a Python function that reverses a linked list.",
        cost_weight=0.3, latency_weight=0.3, confidence_weight=0.4,
    )
    assert result["task_type"] == "code_generation"
    assert result["recommendation"] in CATALOG_BY_ID
    assert isinstance(result["explanation"], str) and len(result["explanation"]) > 0
    assert len(result["ranked"]) == len(CATALOG_BY_ID)
    assert result["ranked"][0]["rank"] == 1


def test_recommend_ranking_respects_extreme_cost_weight():
    result = recommend(
        "Classify this customer ticket into a support category.",
        cost_weight=1.0, latency_weight=0.0, confidence_weight=0.0,
    )
    ranked = result["ranked"]
    top_cost = ranked[0]["cost_usd"]
    assert all(top_cost <= row["cost_usd"] + 1e-9 for row in ranked[:3])


def test_gibberish_input_triggers_clarification_or_still_returns_result():
    # Ambiguous / low-signal input shouldn't crash the graph; it should either
    # flag needs_clarification or still return a best-effort ranked result.
    result = recommend("asdf qwer zxcv", cost_weight=0.33, latency_weight=0.33, confidence_weight=0.34)
    assert "recommendation" in result
    assert isinstance(result["needs_clarification"], bool)


def test_weights_default_to_roughly_equal_when_all_zero():
    result = recommend("Solve this equation.", cost_weight=0.0, latency_weight=0.0, confidence_weight=0.0)
    assert len(result["ranked"]) == len(CATALOG_BY_ID)


def test_recommend_respects_context_tokens_filter():
    result = recommend(
        "Extract entities from this long filing.",
        cost_weight=0.34, latency_weight=0.33, confidence_weight=0.33,
        context_tokens=300_000,
    )
    assert len(result["ranked"]) < len(CATALOG_BY_ID)
    assert all(row["context_window"] >= 300_000 for row in result["ranked"])
    assert any("Filtered out" in w for w in result["warnings"])


def test_recommend_is_deterministic_by_default():
    prompt = "Write a Python function that merges two sorted linked lists."
    picks = [
        recommend(prompt, cost_weight=0.34, latency_weight=0.33, confidence_weight=0.33)["recommendation"]
        for _ in range(5)
    ]
    assert len(set(picks)) == 1
