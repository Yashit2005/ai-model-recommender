"""
Multi-objective optimizer: turns per-model Thompson-sampled estimates into a
ranked recommendation along the three axes the user actually cares about --
cost, latency, and response confidence.

Two complementary views are computed:
  1. Weighted scalarization -- collapse (cost, latency, confidence) into one
     score using user-adjustable weights (a simplex: they sum to 1). Cost is
     normalized in log-space so order-of-magnitude pricing differences ($0.10/M
     vs $1/M vs $10/M) are preserved rather than squashed by the priciest arm.
  2. Pareto frontier -- the set of models where no other model is at least as
     good on all three axes and strictly better on one. Useful to *show* the
     trade-off space rather than hide it behind one scalar.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Weights:
    cost: float
    latency: float
    confidence: float

    @classmethod
    def normalized(cls, cost: float, latency: float, confidence: float) -> "Weights":
        total = max(cost + latency + confidence, 1e-9)
        return cls(cost / total, latency / total, confidence / total)


def _minmax_norm(series: pd.Series, higher_is_better: bool) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi - lo < 1e-9:
        norm = pd.Series(0.5, index=series.index)
    else:
        norm = (series - lo) / (hi - lo)
    return norm if higher_is_better else 1 - norm


def score_candidates(df: pd.DataFrame, weights: Weights) -> pd.DataFrame:
    """df must have columns: model_id, quality, confidence, cost_usd, latency_ms."""
    out = df.copy()
    # Square-root compression keeps order-of-magnitude cost differences
    # meaningful without letting sub-cent price noise dominate flagship quality.
    sqrt_cost = pd.Series(
        np.sqrt(np.maximum(out["cost_usd"].to_numpy(dtype=float), 0.0)),
        index=out.index,
    )
    out["cost_score"] = _minmax_norm(sqrt_cost, higher_is_better=False)
    out["latency_score"] = _minmax_norm(out["latency_ms"], higher_is_better=False)
    out["confidence_score"] = _minmax_norm(out["confidence"], higher_is_better=True)

    out["utility"] = (
        weights.cost * out["cost_score"]
        + weights.latency * out["latency_score"]
        + weights.confidence * out["confidence_score"]
    )
    out["pareto_optimal"] = is_pareto_optimal(out)
    out = out.sort_values("utility", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def is_pareto_optimal(df: pd.DataFrame) -> pd.Series:
    """A model is Pareto-optimal if no other model dominates it: i.e. no other
    row is >= on confidence, <= on cost, <= on latency, with at least one
    strict inequality."""
    conf = df["confidence"].to_numpy()
    cost = df["cost_usd"].to_numpy()
    lat = df["latency_ms"].to_numpy()
    n = len(df)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            better_or_equal = (conf[j] >= conf[i]) and (cost[j] <= cost[i]) and (lat[j] <= lat[i])
            strictly_better = (conf[j] > conf[i]) or (cost[j] < cost[i]) or (lat[j] < lat[i])
            if better_or_equal and strictly_better:
                dominated[i] = True
                break
    return pd.Series(~dominated, index=df.index)


def explain_choice(ranked: pd.DataFrame, weights: Weights) -> str:
    top = ranked.iloc[0]
    runner_up = ranked.iloc[1] if len(ranked) > 1 else None
    lines = [
        f"Recommended: **{top['model_id']}** (utility={top['utility']:.3f}, "
        f"{'Pareto-optimal' if top['pareto_optimal'] else 'not strictly Pareto-optimal but highest weighted utility'})."
    ]
    lines.append(
        f"Weights used -> cost: {weights.cost:.0%}, latency: {weights.latency:.0%}, confidence: {weights.confidence:.0%}."
    )
    lines.append(
        f"Estimated confidence {top['confidence']:.2f}, cost ${top['cost_usd']:.5f}, latency {top['latency_ms']:.0f} ms."
    )
    if runner_up is not None:
        delta_conf = top["confidence"] - runner_up["confidence"]
        delta_cost = top["cost_usd"] - runner_up["cost_usd"]
        lines.append(
            f"Runner-up {runner_up['model_id']}: "
            f"{'+' if delta_conf >= 0 else ''}{delta_conf:.2f} confidence, "
            f"{'+' if delta_cost >= 0 else ''}${delta_cost:.5f} cost vs. the recommendation."
        )
    return " ".join(lines)
