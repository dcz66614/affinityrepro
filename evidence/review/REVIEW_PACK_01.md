# REVIEW_PACK_01.md — P057 AffinityRepro source review pack

Byte-verbatim first-party source. Each file is wrapped in START/END markers with its SHA-256.

=== START FILE: pyproject.toml (sha256 8f3f8ade70b16adfd1d8f33659ee1b93f73caf5ff664a4551917035fbbafd324) ===
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "affinityrepro"
version = "1.0.0rc2"
description = "AffinityRepro: local affinity-evaluation protocol sensitivity lab"
requires-python = ">=3.11"
license = "MIT"
dependencies = [
    "numpy>=2.0",
    "pandas>=2.0",
    "scipy>=1.11",
    "streamlit>=1.30",
    "plotly>=5.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
=== END FILE: pyproject.toml ===

=== START FILE: src/affinityrepro/__init__.py (sha256 19e71fa00bde2be80611982a30aeea433e1c7df0521cd77bb32fe6928be30dff) ===
"""AffinityRepro: local affinity-evaluation protocol sensitivity lab.

Input already-produced predictions, experimental labels, target IDs and
pair IDs; compare pooled / per-target / target-average statistics and
show via bootstrap how aggregation choices change conclusions.
"""

from .schema import (
    AGGREGATION_NAMES,
    BOOTSTRAP_METHODS,
    MAX_MODEL_RUNS,
    MAX_ROWS,
    MAX_TARGETS,
    SCHEMA_CONFIG,
    SCHEMA_INPUT,
    SCHEMA_REPORT,
    STATUS_CI_UNRELIABLE,
    STATUS_CLUSTER_CI_UNAVAILABLE,
    STATUS_CONSTANT_INPUT,
    STATUS_INSUFFICIENT_N,
    STATUS_LABEL_CONFLICT,
    STATUS_NON_FINITE_INPUT,
    STATUS_NO_VALID_TARGETS,
    STATUS_NOT_COMPUTED,
    STATUS_OK,
    STATUS_UNDEFINED_BOUNDARY,
    STATUS_UNITS_MISMATCH,
    TRANSFORM_NAMES,
    WARN_CONDITIONAL,
    WARN_FEW_CLUSTERS,
    WARN_LOW_N_CAUTION,
    WARN_LOW_N_STRONG,
    AnalysisConfig,
    BootstrapConfig,
    MetricValue,
    TargetMetric,
    TransformSpec,
    ValidationIssue,
    ValidationResult,
    default_inference_metadata,
    merged_inference_metadata,
    n_warnings,
)

__version__ = "1.0.0rc2"

__all__ = [
    "__version__",
    "AGGREGATION_NAMES",
    "BOOTSTRAP_METHODS",
    "MAX_MODEL_RUNS",
    "MAX_ROWS",
    "MAX_TARGETS",
    "SCHEMA_CONFIG",
    "SCHEMA_INPUT",
    "SCHEMA_REPORT",
    "STATUS_CI_UNRELIABLE",
    "STATUS_CLUSTER_CI_UNAVAILABLE",
    "STATUS_CONSTANT_INPUT",
    "STATUS_INSUFFICIENT_N",
    "STATUS_LABEL_CONFLICT",
    "STATUS_NON_FINITE_INPUT",
    "STATUS_NO_VALID_TARGETS",
    "STATUS_NOT_COMPUTED",
    "STATUS_OK",
    "STATUS_UNDEFINED_BOUNDARY",
    "STATUS_UNITS_MISMATCH",
    "TRANSFORM_NAMES",
    "WARN_CONDITIONAL",
    "WARN_FEW_CLUSTERS",
    "WARN_LOW_N_CAUTION",
    "WARN_LOW_N_STRONG",
    "AnalysisConfig",
    "BootstrapConfig",
    "MetricValue",
    "TargetMetric",
    "TransformSpec",
    "ValidationIssue",
    "ValidationResult",
    "default_inference_metadata",
    "merged_inference_metadata",
    "n_warnings",
]
=== END FILE: src/affinityrepro/__init__.py ===

=== START FILE: src/affinityrepro/schema.py (sha256 11601eb1827c2d5ddeb9295d341c9cce693be03336178d6c64effa766dbafdd8) ===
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
=== END FILE: src/affinityrepro/schema.py ===

=== START FILE: src/affinityrepro/ingest.py (sha256 29687ef792ba15f29dc32ba76d50b21d72a8a2d722e329dcfc1e68e135775993) ===
"""CSV/TSV ingestion (BOOK §6, §10.2).

Reads raw bytes into a string-typed DataFrame so that validation sees
exactly what the file contains (no silent NaN coercion or dropping).
"""

from __future__ import annotations

import hashlib
import io

import pandas as pd


def input_sha256(file_bytes: bytes) -> str:
    """SHA-256 hex digest of the raw input bytes (manifest anchor)."""
    return hashlib.sha256(file_bytes).hexdigest()


def load_table(file_bytes: bytes, delimiter: str | None = None) -> pd.DataFrame:
    """Load CSV/TSV bytes as a string-typed DataFrame.

    The delimiter is sniffed from the header line when not given
    (tab if present, else comma). Column names are stripped of
    surrounding whitespace. Raises ValueError("EMPTY_INPUT") when the
    input has no header row.
    """
    if not file_bytes or not file_bytes.strip():
        raise ValueError("EMPTY_INPUT")
    text = file_bytes.decode("utf-8-sig")
    lines = text.splitlines()
    if not lines or not lines[0].strip():
        raise ValueError("EMPTY_INPUT")
    sep = delimiter if delimiter is not None else ("\t" if "\t" in lines[0] else ",")
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df
=== END FILE: src/affinityrepro/ingest.py ===

=== START FILE: src/affinityrepro/validate.py (sha256 22486bc02fdd26ebece65f97c4796d1feb13357365c2cd59ea621dc3e34b05ce) ===
"""Input validation and inclusion rules (BOOK §6.1, §6.2).

Fail-closed: in ``strict`` mode any row-level problem blocks analysis.
In ``drop_invalid`` mode offending rows are excluded and every exclusion
is recorded with its reason code. There is no silent dropna().
"""

from __future__ import annotations

import math

import pandas as pd

from .schema import (
    MAX_MODEL_RUNS,
    MAX_ROWS,
    MAX_TARGETS,
    AnalysisConfig,
    ValidationIssue,
    ValidationResult,
)

# Error codes emitted by this module (documented in docs/DATA_SCHEMA.md).
ERR_MISSING_COLUMN = "MISSING_COLUMN"
ERR_EMPTY_INPUT = "EMPTY_INPUT"
ERR_EMPTY_TARGET_ID = "EMPTY_TARGET_ID"
ERR_EMPTY_PAIR_ID = "EMPTY_PAIR_ID"
ERR_MISSING_VALUE = "MISSING_VALUE"
ERR_NON_NUMERIC = "NON_NUMERIC"
ERR_NON_FINITE = "NON_FINITE"
ERR_DUPLICATE_KEY = "DUPLICATE_KEY"
ERR_LABEL_CONFLICT = "LABEL_CONFLICT"
ERR_MISSING_MW = "MISSING_MW"
ERR_NON_POSITIVE_MW = "NON_POSITIVE_MW"
ERR_TOO_MANY_ROWS = "TOO_MANY_ROWS"
ERR_TOO_MANY_TARGETS = "TOO_MANY_TARGETS"
ERR_TOO_MANY_MODELS = "TOO_MANY_MODELS"
ERR_NO_VALID_ROWS = "NO_VALID_ROWS"


def _parse_float(raw: object) -> tuple[float | None, str | None]:
    """Parse one raw cell. Returns (value, error_code)."""
    if raw is None:
        return None, ERR_MISSING_VALUE
    s = str(raw).strip()
    if s == "":
        return None, ERR_MISSING_VALUE
    try:
        v = float(s)
    except ValueError:
        return None, ERR_NON_NUMERIC
    if not math.isfinite(v):
        return None, ERR_NON_FINITE
    return v, None


def validate_table(df: pd.DataFrame, config: AnalysisConfig) -> ValidationResult:
    """Validate a raw table against the frozen input contract.

    Returns a ValidationResult whose ``clean_df`` (when present) uses
    canonical columns target_id, pair_id, model_id, run_id, label,
    prediction, molecular_weight (only if the input provided it) and
    row_index, sorted by (model_id, run_id, target_id, pair_id).
    """
    strict = config.missing_policy == "strict"
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    excluded: list[ValidationIssue] = []

    rows_input = int(len(df))
    if rows_input == 0:
        errors.append(ValidationIssue(ERR_EMPTY_INPUT, "input contains no data rows"))
        return ValidationResult(ok=False, errors=tuple(errors), rows_input=0)

    if rows_input > MAX_ROWS:
        errors.append(ValidationIssue(
            ERR_TOO_MANY_ROWS,
            f"{rows_input} rows exceed the MVP limit of {MAX_ROWS}; split the input instead of truncating",
        ))
        return ValidationResult(ok=False, errors=tuple(errors), rows_input=rows_input)

    required = {
        "target_id": config.target_col,
        "pair_id": config.pair_col,
        "label": config.label_col,
        "prediction": config.prediction_col,
    }
    missing_cols = [src for src in required.values() if src not in df.columns]
    if missing_cols:
        for col in missing_cols:
            errors.append(ValidationIssue(ERR_MISSING_COLUMN, f"required column missing: {col}"))
        return ValidationResult(ok=False, errors=tuple(errors), rows_input=rows_input)

    has_model = config.model_col is not None and config.model_col in df.columns
    has_run = config.run_col is not None and config.run_col in df.columns
    has_mw = config.mw_col is not None and config.mw_col in df.columns
    mw_required = config.prediction_transform.name == "boltz2_mw_v1"
    if mw_required and not has_mw:
        errors.append(ValidationIssue(
            ERR_MISSING_MW,
            "boltz2_mw_v1 prediction transform requires a molecular_weight column",
        ))
        return ValidationResult(ok=False, errors=tuple(errors), rows_input=rows_input)

    def record(issue: ValidationIssue, *, row_level: bool = True) -> None:
        # In drop_invalid mode row-level problems become recorded
        # exclusions; structural problems stay errors in both modes.
        if row_level and not strict:
            excluded.append(issue)
        else:
            errors.append(issue)

    records: list[dict] = []
    seen_keys: dict[tuple[str, str, str, str], int] = {}
    for idx in range(rows_input):
        row = df.iloc[idx]
        target_id = str(row[config.target_col]).strip()
        pair_id = str(row[config.pair_col]).strip()
        model_id = str(row[config.model_col]).strip() if has_model else "model_1"
        run_id = str(row[config.run_col]).strip() if has_run else "run_1"
        if model_id == "":
            model_id = "model_1"
        if run_id == "":
            run_id = "run_1"

        row_bad = False
        if target_id == "":
            record(ValidationIssue(ERR_EMPTY_TARGET_ID, "target_id is empty", row=idx))
            row_bad = True
        if pair_id == "":
            record(ValidationIssue(ERR_EMPTY_PAIR_ID, "pair_id is empty", row=idx, target_id=target_id or None))
            row_bad = True

        label, lerr = _parse_float(row[config.label_col])
        if lerr:
            record(ValidationIssue(lerr, f"label: {lerr}", row=idx, target_id=target_id or None, pair_id=pair_id or None))
            row_bad = True
        prediction, perr = _parse_float(row[config.prediction_col])
        if perr:
            record(ValidationIssue(perr, f"prediction: {perr}", row=idx, target_id=target_id or None, pair_id=pair_id or None))
            row_bad = True

        mw: float | None = None
        if has_mw:
            mw, merr = _parse_float(row[config.mw_col])
            # MW cells are enforced only when the MW preset needs them;
            # with the preset off, blank/unparsable MW cells are carried
            # as NaN and never reject the row (R1 F7).
            if merr and mw_required:
                record(ValidationIssue(merr, f"molecular_weight: {merr}", row=idx, target_id=target_id or None, pair_id=pair_id or None))
                row_bad = True
            elif mw_required and mw is not None and mw <= 0:
                record(ValidationIssue(ERR_NON_POSITIVE_MW, "molecular_weight must be > 0 for boltz2_mw_v1", row=idx, target_id=target_id or None, pair_id=pair_id or None))
                row_bad = True

        if row_bad:
            if strict:
                # Keep scanning so the report lists every problem row.
                continue
            continue

        key = (model_id, run_id, target_id, pair_id)
        if key in seen_keys:
            record(ValidationIssue(
                ERR_DUPLICATE_KEY,
                f"duplicate unique key {key} (first seen at row {seen_keys[key]})",
                row=idx, target_id=target_id, pair_id=pair_id,
            ))
            continue
        seen_keys[key] = idx

        rec = {
            "target_id": target_id,
            "pair_id": pair_id,
            "model_id": model_id,
            "run_id": run_id,
            "label": float(label),
            "prediction": float(prediction),
            "row_index": idx,
        }
        if has_mw:
            rec["molecular_weight"] = float(mw) if mw is not None else float("nan")
        records.append(rec)

    if not records:
        errors.append(ValidationIssue(ERR_NO_VALID_ROWS, "no valid rows remain after validation"))
        return ValidationResult(
            ok=False,
            errors=tuple(errors),
            warnings=tuple(warnings),
            excluded=tuple(excluded),
            rows_input=rows_input,
            rows_used=0,
        )

    clean = pd.DataFrame.from_records(records)
    clean = clean.sort_values(["model_id", "run_id", "target_id", "pair_id"], kind="mergesort").reset_index(drop=True)

    target_count = int(clean["target_id"].nunique())
    if target_count > MAX_TARGETS:
        errors.append(ValidationIssue(
            ERR_TOO_MANY_TARGETS,
            f"{target_count} targets exceed the MVP limit of {MAX_TARGETS}",
        ))
    model_runs = tuple(sorted({(str(m), str(r)) for m, r in zip(clean["model_id"], clean["run_id"])}))
    if len(model_runs) > MAX_MODEL_RUNS:
        errors.append(ValidationIssue(
            ERR_TOO_MANY_MODELS,
            f"{len(model_runs)} model/run combinations exceed the MVP limit of {MAX_MODEL_RUNS}",
        ))

    # Label consistency: same (target_id, pair_id) must carry the same
    # experimental label across model/run rows (BOOK §6.1). A conflict
    # blocks paired comparison and is always reported.
    conflicts: list[tuple[str, str]] = []
    grouped = clean.groupby(["target_id", "pair_id"], sort=True)["label"].nunique()
    for (tid, pid), n_labels in grouped.items():
        if int(n_labels) > 1:
            conflicts.append((str(tid), str(pid)))
    for tid, pid in conflicts:
        errors.append(ValidationIssue(
            ERR_LABEL_CONFLICT,
            f"label conflict for ({tid}, {pid}) across model/run rows; paired comparison blocked",
            target_id=tid, pair_id=pid,
        ))

    structural_errors = [
        e for e in errors
        if e.code in {ERR_TOO_MANY_TARGETS, ERR_TOO_MANY_MODELS}
    ]
    if strict:
        ok = len(errors) == 0
    else:
        # drop_invalid: row problems were excluded. Per BOOK §6.1 a
        # label conflict blocks paired comparison (paired_comparison_
        # blocked) but not single-model analysis, so it does not by
        # itself make ok False; limit violations still block.
        ok = len(structural_errors) == 0

    return ValidationResult(
        ok=ok,
        errors=tuple(errors),
        warnings=tuple(warnings),
        excluded=tuple(excluded),
        rows_input=rows_input,
        rows_used=int(len(clean)),
        target_count=target_count,
        model_runs=model_runs,
        label_conflicts=tuple(conflicts),
        paired_comparison_blocked=len(conflicts) > 0,
        clean_df=clean,
    )
=== END FILE: src/affinityrepro/validate.py ===

=== START FILE: src/affinityrepro/transforms.py (sha256 46c89b3aa5960790a10893f69c989c2a846aa39ba4fb577ec1b5af6e235666b5) ===
"""Explicit label/prediction transforms (BOOK §7.4).

Every transform is user-selected, formula-visible and recorded in the
manifest. Coefficients are never fitted; the Boltz-2 MW preset is an
explicit opt-in post-processing step, off by default, and is not
claimed to be the Table 14 setting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .schema import UNKNOWN, AnalysisConfig, TransformSpec, ValidationIssue

# Boltz-2 MW correction preset constants (BOOK §7.4):
# corrected = 1.03525938*pred - 0.59992683*MW^0.3 + 2.83288489
MW_COEF_A = 1.03525938
MW_COEF_B = -0.59992683
MW_COEF_C = 2.83288489
MW_EXPONENT = 0.3

TRANSFORM_FORMULAS: dict[str, str] = {
    "identity": "x",
    "log10": "log10(x)",
    "negative_log10": "-log10(x)",
    "pIC50_from_M": "-log10(x[M])",
    "pIC50_from_uM": "6 - log10(x[uM])",
    "pIC50_from_nM": "9 - log10(x[nM])",
    "affine": "a*x + b",
    "boltz2_mw_v1": "1.03525938*pred - 0.59992683*MW^0.3 + 2.83288489",
}

_LOG_FAMILY = {"log10", "negative_log10", "pIC50_from_M", "pIC50_from_uM", "pIC50_from_nM"}

ERR_LOG_NON_POSITIVE = "LOG_NON_POSITIVE"
ERR_MISSING_MW = "MISSING_MW"
ERR_NON_POSITIVE_MW = "NON_POSITIVE_MW"
ERR_NO_VALID_ROWS = "NO_VALID_ROWS"
ERR_UNIT_CONTRADICTION = "UNIT_CONTRADICTION"

# Input unit each pIC50 formula assumes (BOOK §7.4). A declared input
# unit that contradicts the assumed unit blocks the transform (R1 F12);
# an UNKNOWN input unit only warns (units are user-declared, §7.3).
_PIC50_ASSUMED_UNIT = {
    "pIC50_from_M": "M",
    "pIC50_from_uM": "uM",
    "pIC50_from_nM": "nM",
}

WARN_LOG_UNKNOWN_UNIT = "LOG_TRANSFORM_UNKNOWN_UNIT"
WARN_PIC50_UNIT_UNDECLARED = "PIC50_UNIT_UNDECLARED"


def effective_output_unit(spec: TransformSpec, input_unit: str) -> str:
    """Declared unit after a transform.

    An explicit ``output_unit`` on the spec wins. Otherwise: pIC50
    transforms yield "pIC50"; identity preserves the input unit; affine
    preserves it only for the identity map (a=1, b=0) — a scaled/shifted
    quantity with no declared output unit is UNKNOWN, never silently
    the input unit (R1 F3); log10 yields "log10[<input unit>]" and
    negative_log10 yields "-log10[<input unit>]" (distinct scales); the
    MW preset yields "log10[uM]" (the affinity_pred_value scale).
    UNKNOWN input units stay UNKNOWN (never inferred).
    """
    if spec.output_unit != UNKNOWN:
        return spec.output_unit
    if spec.name.startswith("pIC50"):
        return "pIC50"
    if spec.name == "identity":
        return input_unit
    if spec.name == "affine":
        a = spec.param("a")
        b = spec.param("b")
        if a == 1.0 and b == 0.0:
            return input_unit
        return UNKNOWN
    if spec.name == "log10":
        return f"log10[{input_unit}]" if input_unit != UNKNOWN else UNKNOWN
    if spec.name == "negative_log10":
        return f"-log10[{input_unit}]" if input_unit != UNKNOWN else UNKNOWN
    if spec.name == "boltz2_mw_v1":
        return "log10[uM]"
    return UNKNOWN


def apply_transform(values: np.ndarray, spec: TransformSpec,
                    mw: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Apply one transform. Returns (out, bad_mask, error_code).

    ``bad_mask`` marks rows whose input violates the transform domain
    (non-positive input for log-family, missing/non-positive MW).
    Bad rows get NaN in ``out``; the caller decides strict vs drop.
    """
    x = np.asarray(values, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)
    bad = np.zeros(x.shape, dtype=bool)
    code: str | None = None

    if spec.name in _LOG_FAMILY:
        bad = ~(x > 0)
        if bad.any():
            code = ERR_LOG_NON_POSITIVE
        good = ~bad
        if spec.name == "log10":
            out[good] = np.log10(x[good])
        elif spec.name == "negative_log10":
            out[good] = -np.log10(x[good])
        elif spec.name == "pIC50_from_M":
            out[good] = -np.log10(x[good])
        elif spec.name == "pIC50_from_uM":
            out[good] = 6.0 - np.log10(x[good])
        elif spec.name == "pIC50_from_nM":
            out[good] = 9.0 - np.log10(x[good])
        return out, bad, code

    if spec.name == "identity":
        return x.copy(), bad, None

    if spec.name == "affine":
        a = spec.param("a")
        b = spec.param("b")
        assert a is not None and b is not None  # enforced by TransformSpec
        return a * x + b, bad, None

    if spec.name == "boltz2_mw_v1":
        if mw is None:
            return out, np.ones(x.shape, dtype=bool), ERR_MISSING_MW
        mw_arr = np.asarray(mw, dtype=float)
        bad = ~(mw_arr > 0)
        if bad.any():
            code = ERR_NON_POSITIVE_MW
        good = ~bad
        out[good] = MW_COEF_A * x[good] + MW_COEF_B * np.power(mw_arr[good], MW_EXPONENT) + MW_COEF_C
        return out, bad, code

    raise ValueError(f"unknown transform: {spec.name!r}")


@dataclass
class TransformedData:
    """Transformed analysis frame plus the auditable transform log."""

    df: pd.DataFrame
    ok: bool
    errors: tuple[ValidationIssue, ...] = ()
    excluded: tuple[ValidationIssue, ...] = ()
    warnings: tuple[str, ...] = ()
    log: tuple[dict[str, Any], ...] = ()
    label_output_unit: str = UNKNOWN
    prediction_output_unit: str = UNKNOWN
    units_consistent: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": [e.to_dict() for e in self.errors],
            "excluded": [e.to_dict() for e in self.excluded],
            "warnings": list(self.warnings),
            "log": list(self.log),
            "label_output_unit": self.label_output_unit,
            "prediction_output_unit": self.prediction_output_unit,
            "units_consistent": self.units_consistent,
            "rows": int(len(self.df)),
        }


def apply_transforms(clean_df: pd.DataFrame, config: AnalysisConfig) -> TransformedData:
    """Apply label and prediction transforms to validated data.

    Strict mode: any domain violation blocks (ok=False, errors listed,
    original frame returned without transformed columns usable).
    drop_invalid: violating rows are excluded with recorded reasons.
    """
    strict = config.missing_policy == "strict"
    df = clean_df.copy()
    errors: list[ValidationIssue] = []
    excluded: list[ValidationIssue] = []
    warnings: list[str] = []
    log: list[dict[str, Any]] = []

    label_unit = effective_output_unit(config.label_transform, config.label_unit)
    pred_unit = effective_output_unit(config.prediction_transform, config.prediction_unit)
    consistent = label_unit == pred_unit and label_unit != UNKNOWN

    # Unit-declaration discipline (R1 F12): a pIC50 formula applied to a
    # declared input unit that contradicts its assumed unit is a
    # protocol error and blocks; log-family transforms on UNKNOWN units
    # warn (the output unit stays UNKNOWN, so the units gate stays shut).
    for side, spec, in_unit in (
        ("label", config.label_transform, config.label_unit),
        ("prediction", config.prediction_transform, config.prediction_unit),
    ):
        assumed = _PIC50_ASSUMED_UNIT.get(spec.name)
        if assumed is not None:
            if in_unit == UNKNOWN:
                warnings.append(f"{WARN_PIC50_UNIT_UNDECLARED}:{side}")
            elif in_unit != assumed:
                errors.append(ValidationIssue(
                    ERR_UNIT_CONTRADICTION,
                    f"{side} transform {spec.name} assumes input unit {assumed} "
                    f"but declared input unit is {in_unit}",
                ))
        elif spec.name in _LOG_FAMILY and in_unit == UNKNOWN:
            warnings.append(f"{WARN_LOG_UNKNOWN_UNIT}:{side}")

    mw_values = df["molecular_weight"].to_numpy(dtype=float) if "molecular_weight" in df.columns else None

    keep_mask = np.ones(len(df), dtype=bool)
    for side, spec, col, in_unit, out_unit in (
        ("label", config.label_transform, "label", config.label_unit, label_unit),
        ("prediction", config.prediction_transform, "prediction", config.prediction_unit, pred_unit),
    ):
        values = df[col].to_numpy(dtype=float)
        transformed, bad, code = apply_transform(values, spec, mw=mw_values)
        df[f"{col}_t"] = transformed
        n_bad = int(bad.sum())
        log.append({
            "side": side,
            "transform": spec.to_dict(),
            "formula": TRANSFORM_FORMULAS[spec.name],
            "input_unit": in_unit,
            "output_unit": out_unit,
            "n_transformed": int(len(df) - n_bad),
            "n_domain_violations": n_bad,
        })
        if n_bad:
            bad_idx = np.where(bad)[0]
            for i in bad_idx:
                row = df.iloc[int(i)]
                issue = ValidationIssue(
                    code or "TRANSFORM_DOMAIN",
                    f"{side} transform {spec.name}: {code} at row_index {int(row['row_index'])}",
                    row=int(row["row_index"]),
                    target_id=str(row["target_id"]),
                    pair_id=str(row["pair_id"]),
                )
                if strict:
                    errors.append(issue)
                else:
                    excluded.append(issue)
            keep_mask &= ~bad

    if errors:
        return TransformedData(
            df=clean_df.copy(), ok=False, errors=tuple(errors), warnings=tuple(warnings), log=tuple(log),
            label_output_unit=label_unit, prediction_output_unit=pred_unit,
            units_consistent=consistent,
        )

    if not strict:
        df = df[keep_mask].reset_index(drop=True)
        if len(df) == 0:
            errors.append(ValidationIssue(ERR_NO_VALID_ROWS, "no rows remain after transform exclusions"))
            return TransformedData(
                df=df, ok=False, errors=tuple(errors), excluded=tuple(excluded), warnings=tuple(warnings), log=tuple(log),
                label_output_unit=label_unit, prediction_output_unit=pred_unit,
                units_consistent=consistent,
            )

    return TransformedData(
        df=df, ok=True, excluded=tuple(excluded), warnings=tuple(warnings), log=tuple(log),
        label_output_unit=label_unit, prediction_output_unit=pred_unit,
        units_consistent=consistent,
    )
=== END FILE: src/affinityrepro/transforms.py ===

=== START FILE: src/affinityrepro/metrics.py (sha256 b1930d10bb44b920c6a00619931cd662a40704b2163e4142a0ba072dea727677) ===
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
=== END FILE: src/affinityrepro/metrics.py ===

=== START FILE: src/affinityrepro/aggregation.py (sha256 b79ba355df9c6ada9dc31c4027415fec6695421d61fc737965fa83eeafcb12ef) ===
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
=== END FILE: src/affinityrepro/aggregation.py ===
