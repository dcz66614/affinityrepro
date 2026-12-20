"""Transform pipeline tests (T005, BOOK §7.4)."""

import math

import numpy as np
import pandas as pd
import pytest

from affinityrepro.schema import AnalysisConfig, TransformSpec
from affinityrepro.synthetic import make_balanced, make_label_transform, make_mw_correction
from affinityrepro.transforms import (
    MW_COEF_A,
    MW_COEF_B,
    MW_COEF_C,
    apply_transform,
    apply_transforms,
    effective_output_unit,
)
from affinityrepro.validate import validate_table


def clean(df):
    result = validate_table(df.astype(str), AnalysisConfig())
    assert result.ok
    return result.clean_df


def test_identity_and_log_family_values():
    x = np.array([1.0, 10.0, 100.0])
    out, bad, code = apply_transform(x, TransformSpec(name="log10"))
    assert list(out) == pytest.approx([0.0, 1.0, 2.0])
    assert not bad.any() and code is None
    out2, _, _ = apply_transform(x, TransformSpec(name="negative_log10"))
    assert list(out2) == pytest.approx([0.0, -1.0, -2.0])
    out3, _, _ = apply_transform(x, TransformSpec(name="identity"))
    assert list(out3) == [1.0, 10.0, 100.0]


def test_pic50_unit_conversions():
    # 1 uM -> pIC50 6; 10 uM -> 5; 1000 nM (=1 uM) -> 6; 1e-6 M -> 6
    assert apply_transform(np.array([1.0]), TransformSpec(name="pIC50_from_uM"))[0][0] == pytest.approx(6.0)
    assert apply_transform(np.array([10.0]), TransformSpec(name="pIC50_from_uM"))[0][0] == pytest.approx(5.0)
    assert apply_transform(np.array([1000.0]), TransformSpec(name="pIC50_from_nM"))[0][0] == pytest.approx(6.0)
    assert apply_transform(np.array([1e-6]), TransformSpec(name="pIC50_from_M"))[0][0] == pytest.approx(6.0)
    # Direction: pIC50_from_uM is the negation of log10(uM) plus 6 (BOOK §7.4).
    x = np.array([0.5, 2.0, 20.0])
    pic = apply_transform(x, TransformSpec(name="pIC50_from_uM"))[0]
    lg = apply_transform(x, TransformSpec(name="log10"))[0]
    assert list(pic) == pytest.approx(list(6.0 - lg))


def test_affine_explicit_params():
    spec = TransformSpec(name="affine", params=(("a", -1.0), ("b", 6.0)))
    out, bad, _ = apply_transform(np.array([0.0, 1.0, 2.0]), spec)
    assert list(out) == [6.0, 5.0, 4.0]
    assert not bad.any()


def test_log_non_positive_domain():
    out, bad, code = apply_transform(np.array([1.0, 0.0, -3.0]), TransformSpec(name="log10"))
    assert code == "LOG_NON_POSITIVE"
    assert list(bad) == [False, True, True]
    assert math.isnan(out[1])


def test_mw_preset_formula_exact():
    pred = np.array([1.0, -0.5])
    mw = np.array([400.0, 1000.0])
    out, bad, code = apply_transform(pred, TransformSpec(name="boltz2_mw_v1"), mw=mw)
    expected = MW_COEF_A * pred + MW_COEF_B * np.power(mw, 0.3) + MW_COEF_C
    assert list(out) == pytest.approx(list(expected), abs=1e-12)
    assert (MW_COEF_A, MW_COEF_B, MW_COEF_C) == (1.03525938, -0.59992683, 2.83288489)
    assert not bad.any() and code is None


def test_mw_preset_missing_or_bad_mw():
    out, bad, code = apply_transform(np.array([1.0]), TransformSpec(name="boltz2_mw_v1"), mw=None)
    assert code == "MISSING_MW" and bad.all()
    out2, bad2, code2 = apply_transform(np.array([1.0, 2.0]), TransformSpec(name="boltz2_mw_v1"), mw=np.array([400.0, 0.0]))
    assert code2 == "NON_POSITIVE_MW"
    assert list(bad2) == [False, True]


def test_effective_output_units():
    assert effective_output_unit(TransformSpec(name="pIC50_from_uM"), "uM") == "pIC50"
    assert effective_output_unit(TransformSpec(name="identity"), "uM") == "uM"
    assert effective_output_unit(TransformSpec(name="identity"), "UNKNOWN") == "UNKNOWN"
    assert effective_output_unit(TransformSpec(name="log10"), "uM") == "log10[uM]"
    assert effective_output_unit(TransformSpec(name="log10"), "UNKNOWN") == "UNKNOWN"
    assert effective_output_unit(TransformSpec(name="boltz2_mw_v1"), "UNKNOWN") == "log10[uM]"
    assert effective_output_unit(TransformSpec(name="affine", params=(("a", 1.0), ("b", 0.0)), output_unit="kcal/mol"), "uM") == "kcal/mol"


def test_apply_transforms_strict_blocks_log_violation():
    df, _ = make_label_transform()
    clean_df = clean(df)
    # Force a non-positive label through direct frame edit (validation
    # allows negative labels; the log transform must block).
    clean_df = clean_df.copy()
    clean_df.loc[clean_df.index[0], "label"] = -1.0
    cfg = AnalysisConfig(label_transform=TransformSpec(name="log10"))
    result = apply_transforms(clean_df, cfg)
    assert not result.ok
    assert [e.code for e in result.errors] == ["LOG_NON_POSITIVE"]


def test_apply_transforms_drop_invalid_excludes():
    df, _ = make_label_transform()
    clean_df = clean(df).copy()
    clean_df.loc[clean_df.index[0], "label"] = -1.0
    cfg = AnalysisConfig(label_transform=TransformSpec(name="log10"), missing_policy="drop_invalid")
    result = apply_transforms(clean_df, cfg)
    assert result.ok
    assert len(result.excluded) == 1
    assert len(result.df) == len(clean_df) - 1
    assert result.df["label_t"].notna().all()


def test_apply_transforms_units_consistency():
    df, _ = make_label_transform()
    clean_df = clean(df)
    # label uM -> pIC50; prediction log10[uM] flipped to pIC50 via affine.
    cfg = AnalysisConfig(
        label_transform=TransformSpec(name="pIC50_from_uM"),
        prediction_transform=TransformSpec(name="affine", params=(("a", -1.0), ("b", 6.0)), output_unit="pIC50"),
        label_unit="uM",
        prediction_unit="log10[uM]",
    )
    result = apply_transforms(clean_df, cfg)
    assert result.ok
    assert result.units_consistent
    assert result.label_output_unit == "pIC50"
    # Without the flip, units mismatch (pIC50 vs log10[uM]).
    cfg2 = AnalysisConfig(label_transform=TransformSpec(name="pIC50_from_uM"), label_unit="uM", prediction_unit="log10[uM]")
    result2 = apply_transforms(clean_df, cfg2)
    assert not result2.units_consistent


def test_apply_transforms_mw_preset_end_to_end():
    df, _ = make_mw_correction()
    clean_df = clean(df)
    cfg = AnalysisConfig(prediction_transform=TransformSpec(name="boltz2_mw_v1"))
    result = apply_transforms(clean_df, cfg)
    assert result.ok
    row = result.df.iloc[0]
    expected = MW_COEF_A * row["prediction"] + MW_COEF_B * float(row["molecular_weight"]) ** 0.3 + MW_COEF_C
    assert float(row["prediction_t"]) == pytest.approx(expected, abs=1e-12)
    assert result.log[1]["formula"].startswith("1.03525938*pred")


def test_transform_log_recorded():
    df, _ = make_balanced()
    result = apply_transforms(clean(df), AnalysisConfig())
    assert result.ok
    assert len(result.log) == 2
    assert result.log[0]["side"] == "label"
    assert result.log[0]["formula"] == "x"
    assert result.log[0]["n_domain_violations"] == 0


def test_double_log_guard_by_units():
    # A prediction already on log10[uM] scale transformed again with
    # log10 changes units to log10[log10[uM]] and will not match a pIC50
    # label: the unit system surfaces the double-log mistake (BOOK §2.3).
    unit = effective_output_unit(TransformSpec(name="log10"), "log10[uM]")
    assert unit == "log10[log10[uM]]"


# --- R1 F3 regression: units gate must not pass on mismatched scales ---

def test_negative_log10_output_unit_is_distinct():
    assert effective_output_unit(TransformSpec(name="negative_log10"), "uM") == "-log10[uM]"
    assert effective_output_unit(TransformSpec(name="negative_log10"), "UNKNOWN") == "UNKNOWN"


def test_affine_unknown_output_unit_not_preserved():
    scaled = TransformSpec(name="affine", params=(("a", 2.0), ("b", 0.0)))
    assert effective_output_unit(scaled, "uM") == "UNKNOWN"
    shifted = TransformSpec(name="affine", params=(("a", 1.0), ("b", 0.5)))
    assert effective_output_unit(shifted, "uM") == "UNKNOWN"
    identity_map = TransformSpec(name="affine", params=(("a", 1.0), ("b", 0.0)))
    assert effective_output_unit(identity_map, "uM") == "uM"
    declared = TransformSpec(name="affine", params=(("a", 2.0), ("b", 0.0)), output_unit="kcal/mol")
    assert effective_output_unit(declared, "uM") == "kcal/mol"


def test_units_gate_negative_log10_vs_log10_mismatch():
    df, _ = make_label_transform()
    clean_df = clean(df)
    cfg = AnalysisConfig(
        label_transform=TransformSpec(name="negative_log10"),
        prediction_transform=TransformSpec(name="log10"),
        label_unit="uM",
        prediction_unit="uM",
        missing_policy="drop_invalid",  # log-scale predictions include non-positive rows
    )
    result = apply_transforms(clean_df, cfg)
    assert result.ok
    assert result.label_output_unit == "-log10[uM]"
    assert result.prediction_output_unit == "log10[uM]"
    assert not result.units_consistent


def test_units_gate_affine_scaled_unknown_output_mismatch():
    df, _ = make_label_transform()
    clean_df = clean(df)
    cfg = AnalysisConfig(
        prediction_transform=TransformSpec(name="affine", params=(("a", 2.0), ("b", 0.0))),
        label_unit="uM",
        prediction_unit="uM",
    )
    result = apply_transforms(clean_df, cfg)
    assert result.ok
    assert result.prediction_output_unit == "UNKNOWN"
    assert not result.units_consistent


# --- R1 F12 regression: finite affine params, unit declarations ---

def test_affine_non_finite_params_rejected():
    with pytest.raises(ValueError):
        TransformSpec(name="affine", params=(("a", float("inf")), ("b", 0.0)))
    with pytest.raises(ValueError):
        TransformSpec(name="affine", params=(("a", 1.0), ("b", float("nan"))))


def test_pic50_unit_contradiction_blocks():
    df, _ = make_label_transform()
    clean_df = clean(df)
    cfg = AnalysisConfig(
        label_transform=TransformSpec(name="pIC50_from_uM"),
        label_unit="nM",  # formula assumes uM; declared nM contradicts it
    )
    result = apply_transforms(clean_df, cfg)
    assert not result.ok
    assert "UNIT_CONTRADICTION" in [e.code for e in result.errors]


def test_log_transform_unknown_unit_warns():
    df, _ = make_label_transform()
    clean_df = clean(df)
    cfg = AnalysisConfig(label_transform=TransformSpec(name="log10"))  # label_unit UNKNOWN
    result = apply_transforms(clean_df, cfg)
    assert result.ok
    assert "LOG_TRANSFORM_UNKNOWN_UNIT:label" in result.warnings
    assert result.label_output_unit == "UNKNOWN"
    assert not result.units_consistent


def test_pic50_undeclared_unit_warns_not_blocks():
    df, _ = make_label_transform()
    clean_df = clean(df)
    cfg = AnalysisConfig(label_transform=TransformSpec(name="pIC50_from_uM"))  # UNKNOWN
    result = apply_transforms(clean_df, cfg)
    assert result.ok
    assert "PIC50_UNIT_UNDECLARED:label" in result.warnings
