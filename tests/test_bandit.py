import numpy as np
import pandas as pd
import pytest

from src.bandit import BetaPosterior, LogNormalPosterior, ThompsonSamplingRouter, _beta_from_moments


@pytest.fixture
def fake_catalog_entries():
    """Temporarily injects two synthetic models into the module-level
    CATALOG_BY_ID singleton, and removes them afterward so other test
    modules (e.g. test_graph.py) still see the real catalog."""
    import src.bandit as bandit_mod
    added = {}
    for model_id, entry in {
        "model_a": {"tier": "flagship", "cost_per_1k_input": 0.001, "cost_per_1k_output": 0.002,
                     "base_latency_ms": 500, "latency_per_1k_tokens_ms": 50},
        "model_b": {"tier": "efficient", "cost_per_1k_input": 0.0001, "cost_per_1k_output": 0.0002,
                     "base_latency_ms": 200, "latency_per_1k_tokens_ms": 20},
    }.items():
        if model_id not in bandit_mod.CATALOG_BY_ID:
            bandit_mod.CATALOG_BY_ID[model_id] = entry
            added[model_id] = entry
    yield
    for model_id in added:
        del bandit_mod.CATALOG_BY_ID[model_id]


def test_beta_from_moments_recovers_mean():
    alpha, beta = _beta_from_moments(mean=0.8, std=0.05)
    assert 0.75 < alpha / (alpha + beta) < 0.85


def test_beta_posterior_update_moves_mean_toward_observations():
    post = BetaPosterior(alpha=2, beta=2)  # mean = 0.5
    start_mean = post.mean
    for _ in range(50):
        post.update(0.95)
    assert post.mean > start_mean
    assert post.mean > 0.85


def test_beta_posterior_variance_shrinks_with_more_data():
    post = BetaPosterior(alpha=2, beta=2)
    std_before = post.std
    for _ in range(200):
        post.update(0.7)
    assert post.std < std_before


def test_lognormal_posterior_update_shifts_mean_toward_observation():
    post = LogNormalPosterior(mu0=np.log(0.01), tau2=0.5, obs_var=0.05)
    for _ in range(30):
        post.update(0.001)  # much cheaper than the prior mean
    assert post.mean < 0.01


def test_router_sample_round_returns_all_models(fake_catalog_entries):
    model_ids = ["model_a", "model_b"]
    router = ThompsonSamplingRouter(model_ids, seed=1)
    samples = router.sample_round("qa_factual", meta_predictions=None, est_tokens=100)
    assert set(samples.keys()) == set(model_ids)
    for row in samples.values():
        assert 0.0 <= row["quality"] <= 1.0
        assert 0.0 <= row["confidence"] <= 1.0
        assert row["cost_usd"] > 0
        assert row["latency_ms"] > 0


def test_router_update_increments_pull_count(fake_catalog_entries):
    model_ids = ["model_a", "model_b"]
    router = ThompsonSamplingRouter(model_ids, seed=2)
    router.sample_round("qa_factual", meta_predictions=None, est_tokens=100)
    router.update("qa_factual", "model_a", quality=0.9, confidence=0.9, cost_usd=0.001, latency_ms=400)
    assert router.contexts["qa_factual"]["model_a"].n_pulls == 1


def test_router_adapts_cost_to_changing_est_tokens(fake_catalog_entries):
    model_ids = ["model_a", "model_b"]
    router = ThompsonSamplingRouter(model_ids, seed=3)
    short_sample = router.sample_round("qa_factual", meta_predictions=None, est_tokens=50, complexity=0.3)
    long_sample = router.sample_round("qa_factual", meta_predictions=None, est_tokens=2000, complexity=0.3)
    assert long_sample["model_a"]["cost_usd"] > short_sample["model_a"]["cost_usd"] * 5


def test_router_adapts_to_midstream_quality_regression(fake_catalog_entries):
    model_ids = ["model_a", "model_b"]
    meta = pd.DataFrame([
        {"model_id": "model_a", "pred_quality": 0.90, "pred_confidence": 0.90, "prior_uncertainty": 0.03},
        {"model_id": "model_b", "pred_quality": 0.78, "pred_confidence": 0.78, "prior_uncertainty": 0.03},
    ])
    router = ThompsonSamplingRouter(model_ids, seed=4)
    for _ in range(8):
        router.sample_round("code_generation", meta_predictions=meta, est_tokens=200, complexity=0.5)
        router.update("code_generation", "model_a", quality=0.35, confidence=0.38, cost_usd=0.001, latency_ms=500)
    assert router.contexts["code_generation"]["model_a"].quality.mean < 0.70


def test_router_sample_round_deterministic_when_explore_false(fake_catalog_entries):
    model_ids = ["model_a", "model_b"]
    router = ThompsonSamplingRouter(model_ids, seed=5)
    s1 = router.sample_round("qa_factual", meta_predictions=None, est_tokens=200, complexity=0.5, explore=False)
    s2 = router.sample_round("qa_factual", meta_predictions=None, est_tokens=200, complexity=0.5, explore=False)
    assert s1 == s2
