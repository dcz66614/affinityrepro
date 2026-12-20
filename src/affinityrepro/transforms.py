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
