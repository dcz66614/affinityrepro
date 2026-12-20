"""Aggregation tests (T006, BOOK §7.2)."""

import math

import pandas as pd
import pytest

from affinityrepro.aggregation import aggregate_all, aggregate_targets, fisher_z_mean, macro_mean, n_weighted_mean
from affinityrepro.metrics import MetricResult, compute_metrics
from affinityrepro.schema import (
    STATUS_NO_VALID_TARGETS,
    STATUS_OK,
    STATUS_UNDEFINED_BOUNDARY,
    STATUS_UNITS_MISMATCH,
    AnalysisConfig,
    MetricValue,
    TargetMetric,
)
from affinityrepro.synthetic import make_between_target_shift, make_two_target_17_123
from affinityrepro.transforms import apply_transforms
from affinityrepro.validate import validate_table


def tm(target_id, n, r, status=STATUS_OK):
    mv = MetricValue(r, n, status)
    return TargetMetric(target_id, n, mv, mv, mv, mv)


def test_macro_and_n_weighted_hand_values():
    valid = [tm("A", 17, 0.44), tm("B", 123, 0.59)]
    assert macro_mean(valid).value == pytest.approx(0.515, abs=1e-12)
    # BOOK §2.1: (17*0.44 + 123*0.59)/140 = 0.571786
    assert n_weighted_mean(valid).value == pytest.approx(0.571786, abs=1e-6)
    w = dict(n_weighted_mean(valid).weights)
    assert w["A"] == pytest.approx(17 / 140)
    assert w["B"] == pytest.approx(123 / 140)


def test_macro_differs_from_n_weighted_unbalanced():
    valid = [tm("A", 10, 0.9), tm("B", 100, 0.1)]
    assert macro_mean(valid).value == pytest.approx(0.5)
    assert n_weighted_mean(valid).value == pytest.approx((10 * 0.9 + 100 * 0.1) / 110)
    assert macro_mean(valid).value != n_weighted_mean(valid).value


def test_fisher_z_hand_value():
    valid = [tm("A", 10, 0.5), tm("B", 10, -0.5)]
    assert fisher_z_mean(valid).value == pytest.approx(0.0, abs=1e-12)
    valid2 = [tm("A", 13, 0.5), tm("B", 23, 0.5)]
    assert fisher_z_mean(valid2).value == pytest.approx(0.5, abs=1e-12)
    # Independent recomputation:
    z = (7 * math.atanh(0.5) + 20 * math.atanh(-0.2)) / 27
    valid3 = [tm("A", 10, 0.5), tm("B", 23, -0.2)]
    assert fisher_z_mean(valid3).value == pytest.approx(math.tanh(z), abs=1e-12)


def test_fisher_boundary_not_clipped():
    valid = [tm("A", 10, 1.0), tm("B", 10, 0.5)]
    result = fisher_z_mean(valid)
    assert result.status == STATUS_UNDEFINED_BOUNDARY
    assert result.value is None


def test_fisher_excludes_small_n():
    valid = [tm("A", 3, 0.5), tm("B", 10, 0.5)]
    result = fisher_z_mean(valid)
    assert result.status == STATUS_OK
    assert result.n_targets_valid == 1
    assert result.value == pytest.approx(0.5, abs=1e-12)


def test_no_valid_targets():
    assert macro_mean([]).status == STATUS_NO_VALID_TARGETS
    assert n_weighted_mean([]).status == STATUS_NO_VALID_TARGETS
    assert fisher_z_mean([]).status == STATUS_NO_VALID_TARGETS


def _pipeline(df):
    cfg = AnalysisConfig(label_unit="pIC50", prediction_unit="pIC50")
    validated = validate_table(df.astype(str), cfg)
    assert validated.ok
    transformed = apply_transforms(validated.clean_df, cfg)
    assert transformed.ok
    return aggregate_all(transformed.df, cfg), cfg


def test_pooled_is_not_target_average_on_shift_fixture():
    df, _ = make_between_target_shift()
    results, _cfg = _pipeline(df)
    agg = results[("Model_A", "seed_1")]
    # Between-target shifts inflate pooled r far above per-target means.
    assert agg.pooled_pearson.value > agg.macro_r.value + 0.3
    assert agg.macro_r.value == pytest.approx(
        sum(t.pearson_r.value for t in agg.per_target) / len(agg.per_target), abs=1e-12)


def test_two_target_fixture_aggregation_consistency():
    df, _ = make_two_target_17_123()
    results, _cfg = _pipeline(df)
    agg = results[("Model_A", "seed_1")]
    rs = {t.target_id: t.pearson_r.value for t in agg.per_target}
    ns = {t.target_id: t.n for t in agg.per_target}
    assert ns == {"SYN_T17": 17, "SYN_T123": 123}
    expected_macro = (rs["SYN_T17"] + rs["SYN_T123"]) / 2
    expected_weighted = (17 * rs["SYN_T17"] + 123 * rs["SYN_T123"]) / 140
    assert agg.macro_r.value == pytest.approx(expected_macro, abs=1e-12)
    assert agg.n_weighted_r.value == pytest.approx(expected_weighted, abs=1e-12)
    assert agg.valid_target_count == 2
    assert agg.excluded_targets == ()


def test_excluded_targets_accounted():
    rows = []
    # Target OK1: valid; Target BAD: constant prediction.
    for i, (lab, pred) in enumerate([(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]):
        rows.append({"target_id": "OK1", "pair_id": f"OK1_P{i}", "model_id": "Model_A", "run_id": "seed_1",
                     "label": lab, "prediction": pred, "molecular_weight": 400.0})
    for i, lab in enumerate([1.0, 2.0, 3.0, 4.0]):
        rows.append({"target_id": "BAD", "pair_id": f"BAD_P{i}", "model_id": "Model_A", "run_id": "seed_1",
                     "label": lab, "prediction": 1.5, "molecular_weight": 400.0})
    df = pd.DataFrame(rows)
    results, _cfg = _pipeline(df)
    agg = results[("Model_A", "seed_1")]
    assert agg.target_count == 2
    assert agg.valid_target_count == 1
    assert agg.excluded_targets == (("BAD", "CONSTANT_INPUT"),)
    assert agg.macro_r.value == pytest.approx(1.0, abs=1e-12)
    assert agg.macro_r.n_targets_excluded == 1
    # OK1 has r=1.0 -> Fisher boundary.
    assert agg.fisher_z_r.status == STATUS_UNDEFINED_BOUNDARY


def test_units_gate_on_mae_rmse():
    df, _ = make_two_target_17_123()
    cfg = AnalysisConfig()  # units UNKNOWN -> MAE/RMSE gated
    validated = validate_table(df.astype(str), cfg)
    transformed = apply_transforms(validated.clean_df, cfg)
    metrics = compute_metrics(transformed.df, cfg)
    assert metrics.pooled_mae.status == STATUS_UNITS_MISMATCH
    assert metrics.pooled_mae.value is None
    assert metrics.pooled_pearson.status == STATUS_OK

    cfg2 = AnalysisConfig(label_unit="pIC50", prediction_unit="pIC50")
    metrics2 = compute_metrics(transformed.df, cfg2)
    assert metrics2.pooled_mae.status == STATUS_OK
    assert metrics2.pooled_mae.value is not None


def test_aggregate_targets_direct():
    metrics = MetricResult(
        model_id="M", run_id="R",
        per_target=(tm("A", 20, 0.6), tm("B", 30, 0.2)),
        pooled_pearson=MetricValue(0.4, 50, STATUS_OK),
        pooled_kendall=MetricValue(0.3, 50, STATUS_OK),
        pooled_mae=MetricValue(0.5, 50, STATUS_OK),
        pooled_rmse=MetricValue(0.7, 50, STATUS_OK),
        n_total=50, units_consistent=True,
        label_output_unit="pIC50", prediction_output_unit="pIC50",
    )
    agg = aggregate_targets(metrics, AnalysisConfig())
    assert agg.macro_r.value == pytest.approx(0.4, abs=1e-12)
    assert agg.n_weighted_r.value == pytest.approx((20 * 0.6 + 30 * 0.2) / 50, abs=1e-12)
    d = agg.to_dict()
    assert d["pooled_pearson"]["value"] == 0.4
    assert d["macro_r"]["n_targets_valid"] == 2


def test_fisher_n_pairs_counts_only_eligible():
    # R1 F11: n=3 target is ineligible (n_t > 3 required); n_pairs must
    # count only the participating target's pairs.
    valid = [tm("A", 3, 0.5), tm("B", 10, 0.5)]
    result = fisher_z_mean(valid)
    assert result.status == STATUS_OK
    assert result.n_pairs == 10
    # Boundary case: eligible excludes the boundary target too.
    valid2 = [tm("A", 10, 1.0), tm("B", 10, 0.5), tm("C", 3, 0.2)]
    result2 = fisher_z_mean(valid2)
    assert result2.status == STATUS_UNDEFINED_BOUNDARY
    assert result2.n_pairs == 10
