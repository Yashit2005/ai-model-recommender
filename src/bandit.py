"""
Bayesian bandit router: Thompson Sampling over LLMs, contextualized by task_type,
warm-started with informative priors from the meta-learner (src/meta_learner.py).

Why bandits on top of a meta-learner: the meta-learner gives a single point
prediction ("my best guess is model X scores 0.83 quality"), but real deployed
routing needs to keep *learning* from production outcomes and hedge against
being wrong. Thompson Sampling solves the explore/exploit trade-off natively:
each round we sample one plausible value from each model's posterior belief
and act greedily on the sample. Models we're uncertain about get sampled
optimistically sometimes (exploration); models with tight, high posteriors win
consistently (exploitation) -- no separate epsilon-greedy schedule needed.

Per (task_type, model) arm we track four independent posteriors:
  - quality    ~ Beta(alpha, beta)         (bounded [0,1] outcome)
  - confidence ~ Beta(alpha, beta)         (bounded [0,1] outcome)
  - cost       ~ Normal(mu, sigma^2) in log-space (positive, heavy-tailed)
  - latency    ~ Normal(mu, sigma^2) in log-space (positive, heavy-tailed)

The meta-learner's predicted mean + residual uncertainty is converted into
Beta pseudo-counts (method-of-moments) for quality/confidence, and into a
Normal prior mean/variance (from the model's declared catalog pricing/latency)
for cost/latency -- so a brand-new task_type still gets a sensible prior
instead of a flat, uninformative one ("cold-start via meta-learning").
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

with open(DATA_DIR / "models_catalog.json") as f:
    _CATALOG = json.load(f)
CATALOG_BY_ID = {m["id"]: m for m in _CATALOG["models"]}


def _beta_from_moments(mean: float, std: float, min_count: float = 4.0, max_count: float = 60.0):
    mean = min(max(mean, 0.02), 0.98)
    var = max(std ** 2, 1e-4)
    var = min(var, mean * (1 - mean) - 1e-4) if mean * (1 - mean) > 1e-4 else 1e-4
    total = mean * (1 - mean) / var - 1
    total = float(np.clip(total, min_count, max_count))
    alpha = mean * total
    beta = (1 - mean) * total
    return max(alpha, 0.5), max(beta, 0.5)


@dataclass
class BetaPosterior:
    alpha: float
    beta: float

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.beta(self.alpha, self.beta))

    def update(self, observed: float, weight: float = 1.0):
        observed = min(max(observed, 1e-4), 1 - 1e-4)
        self.alpha += weight * observed
        self.beta += weight * (1 - observed)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def std(self) -> float:
        a, b = self.alpha, self.beta
        return math.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1)))


@dataclass
class LogNormalPosterior:
    """Conjugate Normal-Normal update on log(value), known observation variance."""
    mu0: float
    tau2: float  # prior variance
    obs_var: float = 0.05
    n: int = field(default=1)

    def sample(self, rng: np.random.Generator) -> float:
        val = rng.normal(self.mu0, math.sqrt(self.tau2))
        return float(math.exp(val))

    def update(self, observed_value: float):
        x = math.log(max(observed_value, 1e-8))
        # conjugate Normal-Normal posterior update
        post_var = 1.0 / (1.0 / self.tau2 + 1.0 / self.obs_var)
        post_mu = post_var * (self.mu0 / self.tau2 + x / self.obs_var)
        self.mu0, self.tau2 = post_mu, post_var
        self.n += 1

    @property
    def mean(self) -> float:
        return math.exp(self.mu0 + self.tau2 / 2)


@dataclass
class ArmPosteriors:
    model_id: str
    quality: BetaPosterior
    confidence: BetaPosterior
    cost: LogNormalPosterior
    latency: LogNormalPosterior
    n_pulls: int = 0


class ThompsonSamplingRouter:
    """One independent set of arm posteriors per task_type context."""

    def __init__(self, model_ids: list[str], seed: int = 7):
        self.model_ids = model_ids
        self.rng = np.random.default_rng(seed)
        self.contexts: dict[str, dict[str, ArmPosteriors]] = {}

    def _new_arm(self, model_id: str, task_type: str, meta_pred_row=None, est_tokens: int = 200) -> ArmPosteriors:
        cat = CATALOG_BY_ID[model_id]
        if meta_pred_row is not None:
            q_a, q_b = _beta_from_moments(meta_pred_row["pred_quality"], max(meta_pred_row["prior_uncertainty"], 0.03))
            c_a, c_b = _beta_from_moments(meta_pred_row["pred_confidence"], max(meta_pred_row["prior_uncertainty"], 0.03))
        else:
            q_a, q_b = _beta_from_moments(0.7, 0.15)
            c_a, c_b = _beta_from_moments(0.7, 0.15)

        expected_cost = (est_tokens / 1000) * cat["cost_per_1k_input"] + \
                         (est_tokens * 0.9 / 1000) * cat["cost_per_1k_output"]
        expected_latency = cat["base_latency_ms"] + cat["latency_per_1k_tokens_ms"] * (est_tokens * 0.9 / 1000)

        return ArmPosteriors(
            model_id=model_id,
            quality=BetaPosterior(q_a, q_b),
            confidence=BetaPosterior(c_a, c_b),
            cost=LogNormalPosterior(mu0=math.log(max(expected_cost, 1e-6)), tau2=0.35, obs_var=0.08),
            latency=LogNormalPosterior(mu0=math.log(max(expected_latency, 1.0)), tau2=0.15, obs_var=0.05),
        )

    def get_or_init_context(self, task_type: str, meta_predictions=None, est_tokens: int = 200) -> dict[str, ArmPosteriors]:
        if task_type not in self.contexts:
            arms = {}
            for model_id in self.model_ids:
                row = None
                if meta_predictions is not None:
                    match = meta_predictions[meta_predictions["model_id"] == model_id]
                    if len(match):
                        row = match.iloc[0]
                arms[model_id] = self._new_arm(model_id, task_type, row, est_tokens)
            self.contexts[task_type] = arms
        return self.contexts[task_type]

    def sample_round(self, task_type: str, meta_predictions=None, est_tokens: int = 200) -> dict:
        arms = self.get_or_init_context(task_type, meta_predictions, est_tokens)
        samples = {}
        for model_id, arm in arms.items():
            samples[model_id] = {
                "quality": arm.quality.sample(self.rng),
                "confidence": arm.confidence.sample(self.rng),
                "cost_usd": arm.cost.sample(self.rng),
                "latency_ms": arm.latency.sample(self.rng),
                "posterior_mean_quality": arm.quality.mean,
                "posterior_std_quality": arm.quality.std,
                "n_pulls": arm.n_pulls,
            }
        return samples

    def update(self, task_type: str, model_id: str, quality: float, confidence: float, cost_usd: float, latency_ms: float):
        arm = self.contexts[task_type][model_id]
        arm.quality.update(quality)
        arm.confidence.update(confidence)
        arm.cost.update(cost_usd)
        arm.latency.update(latency_ms)
        arm.n_pulls += 1
