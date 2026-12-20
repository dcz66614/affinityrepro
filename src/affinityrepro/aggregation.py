"""Target-aware aggregation (BOOK §7.2).

Pooled Pearson, per-target Pearson, macro (equal-weight) mean,
n-weighted mean and Fisher-z weighted mean are distinct statistics
and are always named distinctly. Pooled Pearson is computed on the
concatenated pairs; it is never a target average.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .metrics import MetricResult, compute_metrics
from .schema import (
    STATUS_NO_VALID_TARGETS,
    STATUS_OK,
    STATUS_UNDEFINED_BOUNDARY,
    AnalysisConfig,
    MetricValue,
    TargetMetric,
)


@dataclass
class AggregateValue:
    """One target-level aggregate with weights and exclusion accounting."""

    value: float | None
    status: str
    n_targets_valid: int
    n_targets_excluded: int
    n_pairs: int
    weights: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "status": self.status,
            "n_targets_valid": int(self.n_targets_valid),
            "n_targets_excluded": int(self.n_targets_excluded),
            "n_pairs": int(self.n_pairs),
            "weights": [[t, w] for t, w in self.weights],
        }


@dataclass
class AggregateResult:
    """All aggregation views for one (model_id, run_id) group."""

    model_id: str
    run_id: str
    per_target: tuple[TargetMetric, ...]
    pooled_pearson: MetricValue
    pooled_kendall: MetricValue
    pooled_mae: MetricValue
    pooled_rmse: MetricValue
    macro_r: AggregateValue
    n_weighted_r: AggregateValue
    fisher_z_r: AggregateValue
    target_count: int
    valid_target_count: int
    excluded_targets: tuple[tuple[str, str], ...]
    n_total: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "run_id": self.run_id,
            "per_target": [t.to_dict() for t in self.per_target],
            "pooled_pearson": self.pooled_pearson.to_dict(),
            "pooled_kendall": self.pooled_kendall.to_dict(),
            "pooled_mae": self.pooled_mae.to_dict(),
            "pooled_rmse": self.pooled_rmse.to_dict(),
            "macro_r": self.macro_r.to_dict(),
            "n_weighted_r": self.n_weighted_r.to_dict(),
            "fisher_z_r": self.fisher_z_r.to_dict(),
            "target_count": int(self.target_count),
            "valid_target_count": int(self.valid_target_count),
            "excluded_targets": [[t, s] for t, s in self.excluded_targets],
            "n_total": int(self.n_total),
        }


def _valid_targets(metrics: MetricResult) -> tuple[list[TargetMetric], list[tuple[str, str]]]:
    valid: list[TargetMetric] = []
    excluded: list[tuple[str, str]] = []
    for t in metrics.per_target:
        if t.pearson_r.status == STATUS_OK and t.pearson_r.value is not None:
            valid.append(t)
        else:
            excluded.append((t.target_id, t.pearson_r.status))
    return valid, excluded


def macro_mean(valid: list[TargetMetric]) -> AggregateValue:
    """Equal-weight mean of per-target r (BOOK §7.2C)."""
    n_pairs = sum(t.n for t in valid)
    if not valid:
        return AggregateValue(None, STATUS_NO_VALID_TARGETS, 0, 0, 0)
    value = sum(float(t.pearson_r.value) for t in valid) / len(valid)
    weights = tuple((t.target_id, 1.0 / len(valid)) for t in valid)
    return AggregateValue(value, STATUS_OK, len(valid), 0, n_pairs, weights)


def n_weighted_mean(valid: list[TargetMetric]) -> AggregateValue:
    """Sample-size-weighted mean of per-target r (BOOK §7.2D)."""
    n_pairs = sum(t.n for t in valid)
    if not valid or n_pairs == 0:
        return AggregateValue(None, STATUS_NO_VALID_TARGETS, 0, 0, 0)
    value = sum(t.n * float(t.pearson_r.value) for t in valid) / n_pairs
    weights = tuple((t.target_id, t.n / n_pairs) for t in valid)
    return AggregateValue(value, STATUS_OK, len(valid), 0, n_pairs, weights)


def fisher_z_mean(valid: list[TargetMetric], n_excluded_invalid: int = 0) -> AggregateValue:
    """Fisher-z weighted mean (BOOK §7.2E).

    Only targets with n_t > 3 and |r_t| < 1 participate. A boundary
    correlation (|r_t| >= 1) is never silently clipped: the aggregate
    reports UNDEFINED_BOUNDARY.
    """
    boundary = [t for t in valid if abs(float(t.pearson_r.value)) >= 1.0]
    eligible = [t for t in valid if t.n > 3 and abs(float(t.pearson_r.value)) < 1.0]
    # n_pairs counts only targets that actually participate in the
    # Fisher-z mean (n_t > 3, |r| < 1), not every valid target (R1 F11).
    n_pairs = sum(t.n for t in eligible)
    excluded = n_excluded_invalid + (len(valid) - len(eligible))
    if boundary:
        return AggregateValue(None, STATUS_UNDEFINED_BOUNDARY, len(eligible), excluded, n_pairs)
    if not eligible:
        return AggregateValue(None, STATUS_NO_VALID_TARGETS, 0, excluded, n_pairs)
    denom = sum(t.n - 3 for t in eligible)
    z = sum((t.n - 3) * math.atanh(float(t.pearson_r.value)) for t in eligible) / denom
    weights = tuple((t.target_id, (t.n - 3) / denom) for t in eligible)
    return AggregateValue(math.tanh(z), STATUS_OK, len(eligible), excluded, n_pairs, weights)


def aggregate_targets(metrics: MetricResult, config: AnalysisConfig) -> AggregateResult:
    """Combine per-target metrics into the five named views (BOOK §7.2)."""
    valid, excluded = _valid_targets(metrics)
    macro = macro_mean(valid)
    macro.n_targets_excluded = len(excluded)
    n_weighted = n_weighted_mean(valid)
    n_weighted.n_targets_excluded = len(excluded)
    fisher = fisher_z_mean(valid, n_excluded_invalid=len(excluded))
    return AggregateResult(
        model_id=metrics.model_id,
        run_id=metrics.run_id,
        per_target=metrics.per_target,
        pooled_pearson=metrics.pooled_pearson,
        pooled_kendall=metrics.pooled_kendall,
        pooled_mae=metrics.pooled_mae,
        pooled_rmse=metrics.pooled_rmse,
        macro_r=macro,
        n_weighted_r=n_weighted,
        fisher_z_r=fisher,
        target_count=len(metrics.per_target),
        valid_target_count=len(valid),
        excluded_targets=tuple(excluded),
        n_total=metrics.n_total,
    )


def aggregate_all(transformed_df: pd.DataFrame, config: AnalysisConfig) -> dict[tuple[str, str], AggregateResult]:
    """Metrics + aggregation for every (model_id, run_id) group."""
    results: dict[tuple[str, str], AggregateResult] = {}
    for (model_id, run_id), group in transformed_df.groupby(["model_id", "run_id"], sort=True):
        metrics = compute_metrics(group, config, model_id=str(model_id), run_id=str(run_id))
        results[(str(model_id), str(run_id))] = aggregate_targets(metrics, config)
    return results
