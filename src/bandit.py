"""
Bayesian bandit router: contextual Thompson Sampling over LLMs, keyed by
task_type and conditioned dynamically on each request's meta-learner
predictions and token estimate.

Why bandits on top of a meta-learner: the meta-learner gives a single point
prediction ("my best guess is model X scores 0.83 quality for this complexity"),
but real deployed routing needs to keep *learning* from production outcomes and
hedge against provider drift. Thompson Sampling solves the explore/exploit
trade-off natively: each round we combine the current request's contextual
meta-learner prediction with the arm's online-learned residual shift and sample
from the resulting Beta/LogNormal posteriors.

Per (task_type, model) arm we track:
  - quality / confidence ~ Beta(alpha, beta) centered on contextual
    (meta_pred + online_residual_shift) with shrinking/adaptive posterior std
  - cost / latency ratios ~ LogNormal(mu, sigma^2) relative to the catalog's
    complexity- and task-aware expected curve, so costs scale accurately across
    varying prompt lengths while still adapting if real pricing/latency drifts.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from src.catalog import CATALOG_BY_ID, expected_cost_and_latency


def _beta_from_moments(
    mean: float,
    std: float,
    min_count: float = 4.0,
    max_count: float = 400.0,
):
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
    cost_ratio: LogNormalPosterior
    latency_ratio: LogNormalPosterior
    n_pulls: int = 0
    n_eff: float = 0.0
    sum_resid_quality: float = 0.0
    sum_resid_confidence: float = 0.0
    surprise_boost: float = 0.0
    last_pred_quality: float = 0.7
    last_pred_confidence: float = 0.7
    last_prior_std: float = 0.05
    last_expected_cost: float = 0.001
    last_expected_latency: float = 500.0


class ThompsonSamplingRouter:
    """Contextual Thompson Sampling over LLMs, one set of adaptive arm beliefs per task_type."""

    PRIOR_STRENGTH = 3.0
    DISCOUNT = 0.94
    ANOMALY_DISCOUNT = 0.55

    def __init__(self, model_ids: list[str], seed: int = 7):
        self.model_ids = model_ids
        self.rng = np.random.default_rng(seed)
        self.contexts: dict[str, dict[str, ArmPosteriors]] = {}

    def _new_arm(
        self,
        model_id: str,
        task_type: str,
        meta_pred_row=None,
        est_tokens: int = 200,
        complexity: float = 0.5,
    ) -> ArmPosteriors:
        if meta_pred_row is not None:
            base_q = float(meta_pred_row["pred_quality"])
            base_c = float(meta_pred_row["pred_confidence"])
            base_std = max(float(meta_pred_row["prior_uncertainty"]), 0.02)
        else:
            base_q, base_c, base_std = 0.7, 0.7, 0.15

        q_a, q_b = _beta_from_moments(base_q, base_std)
        c_a, c_b = _beta_from_moments(base_c, base_std)
        expected_cost, expected_latency = expected_cost_and_latency(
            model_id, est_tokens, complexity, task_type, CATALOG_BY_ID
        )

        return ArmPosteriors(
            model_id=model_id,
            quality=BetaPosterior(q_a, q_b),
            confidence=BetaPosterior(c_a, c_b),
            cost=LogNormalPosterior(mu0=math.log(max(expected_cost, 1e-6)), tau2=0.04, obs_var=0.03),
            latency=LogNormalPosterior(mu0=math.log(max(expected_latency, 1.0)), tau2=0.02, obs_var=0.02),
            cost_ratio=LogNormalPosterior(mu0=0.0, tau2=0.02, obs_var=0.03),
            latency_ratio=LogNormalPosterior(mu0=0.0, tau2=0.015, obs_var=0.02),
            last_pred_quality=base_q,
            last_pred_confidence=base_c,
            last_prior_std=base_std,
            last_expected_cost=expected_cost,
            last_expected_latency=expected_latency,
        )

    def get_or_init_context(
        self,
        task_type: str,
        meta_predictions=None,
        est_tokens: int = 200,
        complexity: float = 0.5,
    ) -> dict[str, ArmPosteriors]:
        if task_type not in self.contexts:
            arms = {}
            for model_id in self.model_ids:
                row = None
                if meta_predictions is not None:
                    match = meta_predictions[meta_predictions["model_id"] == model_id]
                    if len(match):
                        row = match.iloc[0]
                arms[model_id] = self._new_arm(model_id, task_type, row, est_tokens, complexity)
            self.contexts[task_type] = arms
        return self.contexts[task_type]

    def _refresh_arm_for_request(
        self,
        arm: ArmPosteriors,
        task_type: str,
        meta_pred_row,
        est_tokens: int,
        complexity: float,
    ) -> tuple[float, float]:
        """Re-center the arm's Beta posteriors on the current request's
        meta-learner prediction plus the arm's online-learned residual shift."""
        expected_cost, expected_latency = expected_cost_and_latency(
            arm.model_id, est_tokens, complexity, task_type, CATALOG_BY_ID
        )
        if meta_pred_row is not None:
            base_q = float(meta_pred_row["pred_quality"])
            base_c = float(meta_pred_row["pred_confidence"])
            base_std = max(float(meta_pred_row["prior_uncertainty"]), 0.02)
        else:
            base_q = arm.last_pred_quality
            base_c = arm.last_pred_confidence
            base_std = arm.last_prior_std

        denom = self.PRIOR_STRENGTH + arm.n_eff
        shift_q = arm.sum_resid_quality / denom
        shift_c = arm.sum_resid_confidence / denom

        mean_q = min(max(base_q + shift_q, 0.01), 0.99)
        mean_c = min(max(base_c + shift_c, 0.01), 0.99)
        eff_std = max(
            0.012,
            base_std * math.sqrt(self.PRIOR_STRENGTH / denom) + arm.surprise_boost,
        )

        q_a, q_b = _beta_from_moments(mean_q, eff_std)
        c_a, c_b = _beta_from_moments(mean_c, eff_std)
        arm.quality = BetaPosterior(q_a, q_b)
        arm.confidence = BetaPosterior(c_a, c_b)
        arm.last_pred_quality = base_q
        arm.last_pred_confidence = base_c
        arm.last_prior_std = base_std
        arm.last_expected_cost = expected_cost
        arm.last_expected_latency = expected_latency
        return expected_cost, expected_latency

    def sample_round(
        self,
        task_type: str,
        meta_predictions=None,
        est_tokens: int = 200,
        complexity: float = 0.5,
        explore: bool = True,
    ) -> dict:
        arms = self.get_or_init_context(task_type, meta_predictions, est_tokens, complexity)
        meta_by_id = {}
        if meta_predictions is not None and len(meta_predictions):
            meta_by_id = {
                row["model_id"]: row for _, row in meta_predictions.iterrows()
            }

        samples = {}
        for model_id, arm in arms.items():
            row = meta_by_id.get(model_id)
            expected_cost, expected_latency = self._refresh_arm_for_request(
                arm, task_type, row, est_tokens, complexity
            )
            if explore:
                q_val = arm.quality.sample(self.rng)
                c_val = arm.confidence.sample(self.rng)
                cost_val = expected_cost * arm.cost_ratio.sample(self.rng)
                lat_val = expected_latency * arm.latency_ratio.sample(self.rng)
            else:
                q_val = arm.quality.mean
                c_val = arm.confidence.mean
                cost_val = expected_cost * math.exp(arm.cost_ratio.mu0)
                lat_val = expected_latency * math.exp(arm.latency_ratio.mu0)
            samples[model_id] = {
                "quality": q_val,
                "confidence": c_val,
                "cost_usd": cost_val,
                "latency_ms": lat_val,
                "posterior_mean_quality": arm.quality.mean,
                "posterior_std_quality": arm.quality.std,
                "n_pulls": arm.n_pulls,
            }
        return samples

    def update(
        self,
        task_type: str,
        model_id: str,
        quality: float,
        confidence: float,
        cost_usd: float,
        latency_ms: float,
    ):
        arm = self.contexts[task_type][model_id]
        resid_q = quality - arm.last_pred_quality
        resid_c = confidence - arm.last_pred_confidence

        prev_shift_q = arm.sum_resid_quality / (self.PRIOR_STRENGTH + arm.n_eff)
        surprise = abs(resid_q - prev_shift_q)
        anomaly_thresh = max(0.12, 3.0 * arm.last_prior_std)
        if surprise > anomaly_thresh:
            discount = self.ANOMALY_DISCOUNT
            arm.surprise_boost = min(0.08, 0.5 * surprise)
        else:
            discount = self.DISCOUNT
            arm.surprise_boost *= 0.7

        arm.n_eff = discount * arm.n_eff + 1.0
        arm.sum_resid_quality = discount * arm.sum_resid_quality + resid_q
        arm.sum_resid_confidence = discount * arm.sum_resid_confidence + resid_c

        denom = self.PRIOR_STRENGTH + arm.n_eff
        mean_q = min(max(arm.last_pred_quality + arm.sum_resid_quality / denom, 0.01), 0.99)
        mean_c = min(max(arm.last_pred_confidence + arm.sum_resid_confidence / denom, 0.01), 0.99)
        eff_std = max(
            0.012,
            arm.last_prior_std * math.sqrt(self.PRIOR_STRENGTH / denom) + arm.surprise_boost,
        )
        q_a, q_b = _beta_from_moments(mean_q, eff_std)
        c_a, c_b = _beta_from_moments(mean_c, eff_std)
        arm.quality = BetaPosterior(q_a, q_b)
        arm.confidence = BetaPosterior(c_a, c_b)

        arm.cost_ratio.update(cost_usd / max(arm.last_expected_cost, 1e-8))
        arm.latency_ratio.update(latency_ms / max(arm.last_expected_latency, 1.0))
        arm.cost.update(cost_usd)
        arm.latency.update(latency_ms)
        arm.n_pulls += 1
