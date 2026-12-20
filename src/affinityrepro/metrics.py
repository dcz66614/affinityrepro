"""Metric kernel: Pearson, Kendall tau-b, MAE, RMSE (BOOK §7.1, §7.3).

Invalid inputs yield explicit statuses, never fabricated numbers:
n < 3 or constant input makes Pearson undefined (BOOK §7.1).
MAE/RMSE are only valued when transformed label/prediction units are
declared consistent (BOOK §7.3); otherwise UNITS_MISMATCH.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .schema import (
    STATUS_CONSTANT_INPUT,
    STATUS_INSUFFICIENT_N,
    STATUS_NON_FINITE_INPUT,
    STATUS_OK,
    STATUS_UNITS_MISMATCH,
    AnalysisConfig,
    MetricValue,
    TargetMetric,
    n_warnings,
)
from .transforms import effective_output_unit


def _as_float_array(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def pearson_r(x, y) -> MetricValue:
    """Pearson r with BOOK §7.1 guards (n>=3, both sides non-constant)."""
    xa = _as_float_array(x)
    ya = _as_float_array(y)
    n = int(len(xa))
    warn = n_warnings(n)
    if n == 0 or len(ya) != n:
        return MetricValue(None, n, STATUS_INSUFFICIENT_N, warn)
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return MetricValue(None, n, STATUS_NON_FINITE_INPUT, warn)
    if n < 3:
        return MetricValue(None, n, STATUS_INSUFFICIENT_N, warn)
    # Exact-constancy guard before centering: for non-dyadic constants
    # (e.g. 0.1) mean subtraction leaves a tiny non-zero sxx from rounding,
    # so the sxx == 0.0 test alone would fabricate a numeric r (R1 F1).
    if np.all(xa == xa[0]) or np.all(ya == ya[0]):
        return MetricValue(None, n, STATUS_CONSTANT_INPUT, warn)
    xc = xa - xa.mean()
    yc = ya - ya.mean()
    sxx = float(np.dot(xc, xc))
    syy = float(np.dot(yc, yc))
    if sxx == 0.0 or syy == 0.0:
        return MetricValue(None, n, STATUS_CONSTANT_INPUT, warn)
    r = float(np.dot(xc, yc) / math.sqrt(sxx * syy))
    if r > 1.0 and r - 1.0 < 1e-12:
        r = 1.0
    elif r < -1.0 and -1.0 - r < 1e-12:
        r = -1.0
    return MetricValue(r, n, STATUS_OK, warn)


def kendall_tau_b(x, y) -> MetricValue:
    """Kendall tau-b (BOOK §7.3). Requires n>=3 and non-constant input."""
    xa = _as_float_array(x)
    ya = _as_float_array(y)
    n = int(len(xa))
    warn = n_warnings(n)
    if n == 0 or len(ya) != n:
        return MetricValue(None, n, STATUS_INSUFFICIENT_N, warn)
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return MetricValue(None, n, STATUS_NON_FINITE_INPUT, warn)
    if n < 3:
        return MetricValue(None, n, STATUS_INSUFFICIENT_N, warn)
    if np.all(xa == xa[0]) or np.all(ya == ya[0]):
        return MetricValue(None, n, STATUS_CONSTANT_INPUT, warn)
    tau = float(stats.kendalltau(xa, ya, variant="b").statistic)
    if not math.isfinite(tau):
        return MetricValue(None, n, STATUS_CONSTANT_INPUT, warn)
    return MetricValue(tau, n, STATUS_OK, warn)


def mae(x, y) -> MetricValue:
    """Mean absolute error of prediction x vs label y (n>=1)."""
    xa = _as_float_array(x)
    ya = _as_float_array(y)
    n = int(len(xa))
    if n == 0 or len(ya) != n:
        return MetricValue(None, n, STATUS_INSUFFICIENT_N, n_warnings(n))
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return MetricValue(None, n, STATUS_NON_FINITE_INPUT, n_warnings(n))
    return MetricValue(float(np.mean(np.abs(xa - ya))), n, STATUS_OK, n_warnings(n))


def rmse(x, y) -> MetricValue:
    """Root mean squared error of prediction x vs label y (n>=1)."""
    xa = _as_float_array(x)
    ya = _as_float_array(y)
    n = int(len(xa))
    if n == 0 or len(ya) != n:
        return MetricValue(None, n, STATUS_INSUFFICIENT_N, n_warnings(n))
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        return MetricValue(None, n, STATUS_NON_FINITE_INPUT, n_warnings(n))
    return MetricValue(float(np.sqrt(np.mean((xa - ya) ** 2))), n, STATUS_OK, n_warnings(n))


@dataclass
class MetricResult:
    """Per-target and pooled metrics for one (model_id, run_id) group."""

    model_id: str
    run_id: str
    per_target: tuple[TargetMetric, ...]
    pooled_pearson: MetricValue
    pooled_kendall: MetricValue
    pooled_mae: MetricValue
    pooled_rmse: MetricValue
    n_total: int
    units_consistent: bool
    label_output_unit: str
    prediction_output_unit: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "run_id": self.run_id,
            "per_target": [t.to_dict() for t in self.per_target],
            "pooled_pearson": self.pooled_pearson.to_dict(),
            "pooled_kendall": self.pooled_kendall.to_dict(),
            "pooled_mae": self.pooled_mae.to_dict(),
            "pooled_rmse": self.pooled_rmse.to_dict(),
            "n_total": int(self.n_total),
            "units_consistent": self.units_consistent,
            "label_output_unit": self.label_output_unit,
            "prediction_output_unit": self.prediction_output_unit,
        }


def _units_gate(value: MetricValue, consistent: bool) -> MetricValue:
    if consistent or value.status != STATUS_OK:
        return value
    return MetricValue(None, value.n, STATUS_UNITS_MISMATCH, value.warning_codes)


def compute_metrics(df: pd.DataFrame, config: AnalysisConfig,
                    model_id: str = "model_1", run_id: str = "run_1") -> MetricResult:
    """Compute per-target and pooled metrics on transformed data.

    ``df`` must contain target_id, label_t and prediction_t columns for a
    single (model_id, run_id) group (output of transforms.apply_transforms).
    Pooled statistics are computed on the concatenated pairs directly
    (BOOK §7.2A) and are never a target average.
    """
    label_unit = effective_output_unit(config.label_transform, config.label_unit)
    pred_unit = effective_output_unit(config.prediction_transform, config.prediction_unit)
    consistent = label_unit == pred_unit and label_unit != "UNKNOWN"

    per_target: list[TargetMetric] = []
    for target_id, group in df.groupby("target_id", sort=True):
        pred = group["prediction_t"].to_numpy(dtype=float)
        lab = group["label_t"].to_numpy(dtype=float)
        per_target.append(TargetMetric(
            target_id=str(target_id),
            n=int(len(group)),
            pearson_r=pearson_r(pred, lab),
            kendall_tau=kendall_tau_b(pred, lab),
            mae=_units_gate(mae(pred, lab), consistent),
            rmse=_units_gate(rmse(pred, lab), consistent),
        ))

    pred_all = df["prediction_t"].to_numpy(dtype=float)
    lab_all = df["label_t"].to_numpy(dtype=float)
    return MetricResult(
        model_id=model_id,
        run_id=run_id,
        per_target=tuple(per_target),
        pooled_pearson=pearson_r(pred_all, lab_all),
        pooled_kendall=kendall_tau_b(pred_all, lab_all),
        pooled_mae=_units_gate(mae(pred_all, lab_all), consistent),
        pooled_rmse=_units_gate(rmse(pred_all, lab_all), consistent),
        n_total=int(len(df)),
        units_consistent=consistent,
        label_output_unit=label_unit,
        prediction_output_unit=pred_unit,
    )
