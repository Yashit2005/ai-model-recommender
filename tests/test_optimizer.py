import pandas as pd
import pytest

from src.optimizer import Weights, is_pareto_optimal, score_candidates, explain_choice


def make_df():
    return pd.DataFrame([
        {"model_id": "cheap_fast_meh", "quality": 0.6, "confidence": 0.6, "cost_usd": 0.0001, "latency_ms": 200},
        {"model_id": "balanced", "quality": 0.8, "confidence": 0.8, "cost_usd": 0.001, "latency_ms": 800},
        {"model_id": "best_quality_expensive_slow", "quality": 0.95, "confidence": 0.95, "cost_usd": 0.02, "latency_ms": 3000},
        {"model_id": "strictly_dominated", "quality": 0.5, "confidence": 0.5, "cost_usd": 0.01, "latency_ms": 2000},
    ])


def test_weights_normalize_to_one():
    w = Weights.normalized(cost=2, latency=1, confidence=1)
    assert pytest.approx(w.cost + w.latency + w.confidence, abs=1e-9) == 1.0
    assert pytest.approx(w.cost, abs=1e-9) == 0.5


def test_pareto_frontier_excludes_dominated_point():
    df = make_df()
    pareto = is_pareto_optimal(df)
    dominated_idx = df.index[df["model_id"] == "strictly_dominated"][0]
    assert pareto[dominated_idx] == False  # noqa: E712
    # the other three are each best on at least one axis -> pareto-optimal
    for name in ["cheap_fast_meh", "balanced", "best_quality_expensive_slow"]:
        idx = df.index[df["model_id"] == name][0]
        assert pareto[idx] == True  # noqa: E712


def test_cost_sensitive_weights_favor_cheap_model():
    df = make_df()
    w = Weights.normalized(cost=1.0, latency=0.0, confidence=0.0)
    ranked = score_candidates(df, w)
    assert ranked.iloc[0]["model_id"] == "cheap_fast_meh"


def test_confidence_sensitive_weights_favor_best_quality_model():
    df = make_df()
    w = Weights.normalized(cost=0.0, latency=0.0, confidence=1.0)
    ranked = score_candidates(df, w)
    assert ranked.iloc[0]["model_id"] == "best_quality_expensive_slow"


def test_rank_and_utility_columns_present_and_sorted_desc():
    df = make_df()
    w = Weights.normalized(cost=0.34, latency=0.33, confidence=0.33)
    ranked = score_candidates(df, w)
    assert list(ranked["rank"]) == [1, 2, 3, 4]
    assert (ranked["utility"].diff().dropna() <= 1e-9).all()


def test_explain_choice_returns_nonempty_string_mentioning_top_model():
    df = make_df()
    w = Weights.normalized(cost=0.34, latency=0.33, confidence=0.33)
    ranked = score_candidates(df, w)
    text = explain_choice(ranked, w)
    assert ranked.iloc[0]["model_id"] in text
