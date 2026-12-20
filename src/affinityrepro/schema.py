"""Schema and configuration contracts for AffinityRepro (BOOK §6, §10).

Frozen identifiers:
- input:  affinityrepro.input/v1
- config: affinityrepro.config/v1
- report: affinityrepro.report/v1

All result states are explicit strings; invalid or missing data never
produces a silent numeric pass (fail-closed discipline).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

SCHEMA_INPUT = "affinityrepro.input/v1"
SCHEMA_CONFIG = "affinityrepro.config/v1"
SCHEMA_REPORT = "affinityrepro.report/v1"

# BOOK §4.3 MVP data-scale limits. Exceeding them is an explicit error,
# never a silent truncation.
MAX_ROWS = 50000
MAX_TARGETS = 200
MAX_MODEL_RUNS = 5

TRANSFORM_NAMES = frozenset({
    "identity",
    "log10",
    "negative_log10",
    "pIC50_from_M",
    "pIC50_from_uM",
    "pIC50_from_nM",
    "affine",
    "boltz2_mw_v1",
})

BOOTSTRAP_METHODS = frozenset({
    "target_stratified_pair",
    "target_cluster",
    "paired",
})

AGGREGATION_NAMES = frozenset({
    "pooled",
    "per_target",
    "macro",
    "n_weighted",
    "fisher_z",
})

# Metric / result status codes (BOOK §5.4, §7, §8).
STATUS_OK = "OK"
STATUS_INSUFFICIENT_N = "INSUFFICIENT_N"
STATUS_CONSTANT_INPUT = "CONSTANT_INPUT"
STATUS_NON_FINITE_INPUT = "NON_FINITE_INPUT"
STATUS_UNDEFINED_BOUNDARY = "UNDEFINED_BOUNDARY"
STATUS_NO_VALID_TARGETS = "NO_VALID_TARGETS"
STATUS_UNITS_MISMATCH = "UNITS_MISMATCH"
STATUS_CI_UNRELIABLE = "CI_UNRELIABLE"
STATUS_CLUSTER_CI_UNAVAILABLE = "CLUSTER_CI_UNAVAILABLE"
STATUS_LABEL_CONFLICT = "LABEL_CONFLICT"
STATUS_NOT_COMPUTED = "NOT_COMPUTED"

# Warning codes (BOOK §5.4: n<10 strong warning, 10-29 caution;
# target-cluster bootstrap warns below 10 targets).
WARN_LOW_N_STRONG = "LOW_N_STRONG"
WARN_LOW_N_CAUTION = "LOW_N_CAUTION"
WARN_FEW_CLUSTERS = "FEW_CLUSTERS_WARN"
WARN_CONDITIONAL = "CONDITIONAL_ON_TARGETS"

UNKNOWN = "UNKNOWN"

_INFERENCE_METADATA_KEYS = (
    "model_name",
    "model_version",
    "code_commit",
    "checkpoint_sha256",
    "seed",
    "recycling_steps",
    "sampling_steps",
    "diffusion_samples",
    "sampling_steps_affinity",
    "diffusion_samples_affinity",
    "affinity_crop_tokens",
    "affinity_mw_correction",
    "msa_source",
    "prediction_field",
    "label_source_note",
)


def n_warnings(n: int) -> tuple[str, ...]:
    """Sample-size warnings for a target with ``n`` valid pairs (BOOK §5.4)."""
    if n < 10:
        return (WARN_LOW_N_STRONG,)
    if n < 30:
        return (WARN_LOW_N_CAUTION,)
    return ()


def default_inference_metadata() -> dict[str, str]:
    """Inference metadata defaults: everything UNKNOWN (BOOK §7.5).

    Missing fields are recorded as UNKNOWN and are never inferred from
    prediction values or file names.
    """
    return {key: UNKNOWN for key in _INFERENCE_METADATA_KEYS}


@dataclass(frozen=True)
class TransformSpec:
    """One explicit label/prediction transform (BOOK §7.4).

    ``params`` carries explicit user-supplied constants only (affine a/b).
    Coefficients are never fitted. ``output_unit`` declares the unit after
    the transform; UNKNOWN unless the user states it.
    """

    name: str = "identity"
    params: tuple[tuple[str, float], ...] = ()
    output_unit: str = UNKNOWN

    def __post_init__(self) -> None:
        if self.name not in TRANSFORM_NAMES:
            raise ValueError(f"unknown transform: {self.name!r}")
        for key, value in self.params:
            if not math.isfinite(float(value)):
                raise ValueError(f"transform param {key!r} must be finite, got {value!r}")
        keys = {k for k, _ in self.params}
        if self.name == "affine":
            if keys != {"a", "b"}:
                raise ValueError("affine transform requires explicit params a and b")
        elif keys:
            raise ValueError(f"transform {self.name!r} takes no params")

    def param(self, key: str, default: float | None = None) -> float | None:
        for k, v in self.params:
            if k == key:
                return float(v)
        return default

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": {k: float(v) for k, v in self.params},
            "output_unit": self.output_unit,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "TransformSpec":
        if not d:
            return cls()
        params = tuple(sorted((str(k), float(v)) for k, v in (d.get("params") or {}).items()))
        return cls(
            name=str(d.get("name", "identity")),
            params=params,
            output_unit=str(d.get("output_unit", UNKNOWN)),
        )


@dataclass(frozen=True)
class BootstrapConfig:
    """Bootstrap settings (BOOK §8). Resamples are bounded to 500-5000."""

    method: str = "target_stratified_pair"
    resamples: int = 2000
    seed: int = 20261129
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.method not in BOOTSTRAP_METHODS:
            raise ValueError(f"unknown bootstrap method: {self.method!r}")
        if not (500 <= int(self.resamples) <= 5000):
            raise ValueError("bootstrap resamples must be within 500..5000")
        if not (0.0 < float(self.alpha) < 1.0):
            raise ValueError("bootstrap alpha must be within (0, 1)")
        if int(self.seed) < 0:
            raise ValueError("bootstrap seed must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "resamples": int(self.resamples),
            "seed": int(self.seed),
            "alpha": float(self.alpha),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "BootstrapConfig":
        if not d:
            return cls()
        return cls(
            method=str(d.get("method", "target_stratified_pair")),
            resamples=int(d.get("resamples", 2000)),
            seed=int(d.get("seed", 20261129)),
            alpha=float(d.get("alpha", 0.05)),
        )


@dataclass(frozen=True)
class AnalysisConfig:
    """Full analysis protocol configuration (affinityrepro.config/v1)."""

    target_col: str = "target_id"
    pair_col: str = "pair_id"
    label_col: str = "label"
    prediction_col: str = "prediction"
    model_col: str | None = "model_id"
    run_col: str | None = "run_id"
    mw_col: str | None = "molecular_weight"
    label_transform: TransformSpec = TransformSpec()
    prediction_transform: TransformSpec = TransformSpec()
    label_unit: str = UNKNOWN
    prediction_unit: str = UNKNOWN
    missing_policy: str = "strict"
    aggregations: tuple[str, ...] = ("pooled", "per_target", "macro", "n_weighted", "fisher_z")
    bootstrap: BootstrapConfig = BootstrapConfig()
    inference_metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.missing_policy not in {"strict", "drop_invalid"}:
            raise ValueError(f"unknown missing_policy: {self.missing_policy!r}")
        bad = [a for a in self.aggregations if a not in AGGREGATION_NAMES]
        if bad:
            raise ValueError(f"unknown aggregations: {bad!r}")
        if self.label_transform.name == "boltz2_mw_v1":
            raise ValueError("boltz2_mw_v1 applies to predictions only, not labels")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_CONFIG,
            "target_col": self.target_col,
            "pair_col": self.pair_col,
            "label_col": self.label_col,
            "prediction_col": self.prediction_col,
            "model_col": self.model_col,
            "run_col": self.run_col,
            "mw_col": self.mw_col,
            "label_transform": self.label_transform.to_dict(),
            "prediction_transform": self.prediction_transform.to_dict(),
            "label_unit": self.label_unit,
            "prediction_unit": self.prediction_unit,
            "missing_policy": self.missing_policy,
            "aggregations": list(self.aggregations),
            "bootstrap": self.bootstrap.to_dict(),
            "inference_metadata": {k: v for k, v in self.inference_metadata},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "AnalysisConfig":
        if not d:
            return cls()
        meta = d.get("inference_metadata") or {}
        return cls(
            target_col=str(d.get("target_col", "target_id")),
            pair_col=str(d.get("pair_col", "pair_id")),
            label_col=str(d.get("label_col", "label")),
            prediction_col=str(d.get("prediction_col", "prediction")),
            model_col=d.get("model_col", "model_id"),
            run_col=d.get("run_col", "run_id"),
            mw_col=d.get("mw_col", "molecular_weight"),
            label_transform=TransformSpec.from_dict(d.get("label_transform")),
            prediction_transform=TransformSpec.from_dict(d.get("prediction_transform")),
            label_unit=str(d.get("label_unit", UNKNOWN)),
            prediction_unit=str(d.get("prediction_unit", UNKNOWN)),
            missing_policy=str(d.get("missing_policy", "strict")),
            aggregations=tuple(d.get("aggregations") or ("pooled", "per_target", "macro", "n_weighted", "fisher_z")),
            bootstrap=BootstrapConfig.from_dict(d.get("bootstrap")),
            inference_metadata=tuple(sorted((str(k), str(v)) for k, v in meta.items())),
        )


def merged_inference_metadata(config: AnalysisConfig) -> dict[str, str]:
    """Default UNKNOWN metadata overridden by user-supplied values."""
    merged = default_inference_metadata()
    for k, v in config.inference_metadata:
        merged[str(k)] = str(v)
    return merged


@dataclass
class MetricValue:
    """One metric with explicit status (never a fabricated number)."""

    value: float | None
    n: int
    status: str
    warning_codes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "n": int(self.n),
            "status": self.status,
            "warning_codes": list(self.warning_codes),
        }


@dataclass
class TargetMetric:
    """Per-target metric bundle (BOOK §7.2B, §7.3)."""

    target_id: str
    n: int
    pearson_r: MetricValue
    kendall_tau: MetricValue
    mae: MetricValue
    rmse: MetricValue

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "n": int(self.n),
            "pearson_r": self.pearson_r.to_dict(),
            "kendall_tau": self.kendall_tau.to_dict(),
            "mae": self.mae.to_dict(),
            "rmse": self.rmse.to_dict(),
        }


@dataclass
class ValidationIssue:
    """One validation error, warning, or recorded exclusion."""

    code: str
    message: str
    row: int | None = None
    target_id: str | None = None
    pair_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "row": self.row,
            "target_id": self.target_id,
            "pair_id": self.pair_id,
        }


@dataclass
class ValidationResult:
    """Outcome of validate_table (BOOK §6.2).

    ``clean_df`` holds normalized rows (canonical columns, sorted) when
    validation produced usable rows; it is excluded from ``to_dict``.
    """

    ok: bool
    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()
    excluded: tuple[ValidationIssue, ...] = ()
    rows_input: int = 0
    rows_used: int = 0
    target_count: int = 0
    model_runs: tuple[tuple[str, str], ...] = ()
    label_conflicts: tuple[tuple[str, str], ...] = ()
    paired_comparison_blocked: bool = False
    clean_df: pd.DataFrame | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "excluded": [e.to_dict() for e in self.excluded],
            "rows_input": int(self.rows_input),
            "rows_used": int(self.rows_used),
            "target_count": int(self.target_count),
            "model_runs": [[m, r] for m, r in self.model_runs],
            "label_conflicts": [[t, p] for t, p in self.label_conflicts],
            "paired_comparison_blocked": self.paired_comparison_blocked,
        }
