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
