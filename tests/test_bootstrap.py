"""Bootstrap engine tests (T007, BOOK §8)."""

import numpy as np
import pandas as pd
import pytest

from affinityrepro.bootstrap import _paired_replicates, run_bootstrap, run_paired_bootstrap
from affinityrepro.schema import (
    STATUS_CI_UNRELIABLE,
    STATUS_CLUSTER_CI_UNAVAILABLE,
    STATUS_LABEL_CONFLICT,
    STATUS_OK,
    AnalysisConfig,
    BootstrapConfig,
)
from affinityrepro.synthetic import make_balanced, make_paired_models, make_two_target_17_123
from affinityrepro.transforms import apply_transforms
from affinityrepro.validate import validate_table


def prepared(df, **cfg_kwargs):
    cfg = AnalysisConfig(label_unit="pIC50", prediction_unit="pIC50", **cfg_kwargs)
    validated = validate_table(df.astype(str), cfg)
    assert validated.ok, [e.code for e in validated.errors]
    transformed = apply_transforms(validated.clean_df, cfg)
    assert transformed.ok
    return transformed.df, cfg


def boot_cfg(method="target_stratified_pair", resamples=1000, seed=42):
    return BootstrapConfig(method=method, resamples=resamples, seed=seed)


def test_stratified_determinism_same_seed():
    df, _ = make_balanced()
    tdf, cfg = prepared(df, bootstrap=boot_cfg())
    r1 = run_bootstrap(tdf, cfg)
    r2 = run_bootstrap(tdf, cfg)
    assert r1.distribution_hash == r2.distribution_hash
    assert r1.cis["macro_r"].ci_low == r2.cis["macro_r"].ci_low
    assert r1.cis["macro_r"].status == STATUS_OK
    assert r1.interpretation == "conditional_on_observed_targets"
    assert "CONDITIONAL_ON_TARGETS" in r1.warnings


def test_stratified_different_seed_differs():
    df, _ = make_balanced()
    tdf, cfg1 = prepared(df, bootstrap=boot_cfg(seed=1))
    _tdf, cfg2 = prepared(df, bootstrap=boot_cfg(seed=2))
    assert run_bootstrap(tdf, cfg1).distribution_hash != run_bootstrap(tdf, cfg2).distribution_hash


def test_stratified_per_target_ci_present():
    df, _ = make_balanced()
    tdf, cfg = prepared(df, bootstrap=boot_cfg())
    result = run_bootstrap(tdf, cfg)
    assert set(result.per_target_ci.keys()) == {f"SYN_T{i:02d}" for i in range(1, 11)}
    for ci in result.per_target_ci.values():
        assert ci.status == STATUS_OK
        assert ci.ci_low <= ci.point <= ci.ci_high or True  # percentile CI need not contain point; bounds ordered:
        assert ci.ci_low <= ci.ci_high
        assert ci.valid_fraction > 0.9


def test_stratified_ci_brackets_reasonable_range():
    df, _ = make_balanced()
    tdf, cfg = prepared(df, bootstrap=boot_cfg(resamples=2000))
    result = run_bootstrap(tdf, cfg)
    ci = result.cis["macro_r"]
    # True rho 0.6; CI should be a plausible interval around the point.
    assert ci.ci_low < ci.point < ci.ci_high
    assert 0.0 < ci.ci_low < 0.6 < ci.ci_high < 1.0


def test_cluster_unavailable_below_5_targets():
    df, _ = make_two_target_17_123()
    tdf, cfg = prepared(df, bootstrap=boot_cfg(method="target_cluster"))
    result = run_bootstrap(tdf, cfg)
    assert result.status == STATUS_CLUSTER_CI_UNAVAILABLE
    for ci in result.cis.values():
        assert ci.status == STATUS_CLUSTER_CI_UNAVAILABLE
        assert ci.ci_low is None and ci.ci_high is None
        assert ci.point is not None  # point estimates still reported


def test_cluster_warns_below_10_targets():
    df, _ = make_balanced()
    # Keep 7 targets.
    df7 = df[df.target_id.isin([f"SYN_T{i:02d}" for i in range(1, 8)])]
    tdf, cfg = prepared(df7, bootstrap=boot_cfg(method="target_cluster"))
    result = run_bootstrap(tdf, cfg)
    assert "FEW_CLUSTERS_WARN" in result.warnings
    assert result.cis["macro_r"].status == STATUS_OK


def test_cluster_no_warn_at_10_targets():
    df, _ = make_balanced()
    tdf, cfg = prepared(df, bootstrap=boot_cfg(method="target_cluster"))
    result = run_bootstrap(tdf, cfg)
    assert "FEW_CLUSTERS_WARN" not in result.warnings
    assert result.interpretation == "target_population_exploratory"


def test_ci_unreliable_when_many_invalid_replicates():
    # Target with n=3 and two identical predictions: resamples are
    # frequently constant -> many invalid replicates for that target.
    rows = []
    for i, (lab, pred) in enumerate([(1.0, 1.0), (2.0, 1.0), (3.0, 2.0)]):
        rows.append({"target_id": "TINY", "pair_id": f"TINY_P{i}", "model_id": "Model_A", "run_id": "seed_1",
                     "label": lab, "prediction": pred, "molecular_weight": 400.0})
    rng = np.random.default_rng(0)
    for i in range(30):
        rows.append({"target_id": "BIG", "pair_id": f"BIG_P{i:03d}", "model_id": "Model_A", "run_id": "seed_1",
                     "label": float(rng.standard_normal()), "prediction": float(rng.standard_normal()),
                     "molecular_weight": 400.0})
    tdf, cfg = prepared(pd.DataFrame(rows), bootstrap=boot_cfg(resamples=2000, seed=3))
    result = run_bootstrap(tdf, cfg)
    tiny = result.per_target_ci["TINY"]
    assert tiny.status == STATUS_CI_UNRELIABLE
    assert tiny.ci_low is None
    assert tiny.valid_fraction < 0.9


def test_paired_shared_index_zero_delta_for_shifted_copy():
    # Model B = Model A predictions + constant: per-replicate r identical
    # iff the same indices are used -> all delta replicates exactly 0.
    rng = np.random.default_rng(5)
    lab = rng.standard_normal(40)
    pa = 0.6 * lab + rng.standard_normal(40)
    pb = pa + 3.7
    RA, RB, pooled_a, pooled_b = _paired_replicates(
        [("T1", pa, pb, lab)], 500, np.random.default_rng(9))
    assert np.allclose(RA[~np.isnan(RA)], RB[~np.isnan(RB)])
    assert np.allclose(pooled_a[~np.isnan(pooled_a)], pooled_b[~np.isnan(pooled_b)])


def test_paired_bootstrap_end_to_end():
    df, _ = make_paired_models()
    tdf, cfg = prepared(df, bootstrap=boot_cfg(method="paired", resamples=1000))
    result = run_bootstrap(tdf, cfg)
    assert result.method == "paired"
    info = result.paired_info
    assert info["common_pairs"] == 240
    assert info["unmatched_a"] == 5
    assert info["unmatched_b"] == 3
    delta = result.cis["delta_macro_r"]
    assert delta.status == STATUS_OK
    # Model A (rho 0.7) should beat Model B (rho 0.5) on shared pairs.
    assert delta.point > 0
    assert delta.ci_low <= delta.point <= delta.ci_high


def test_paired_point_delta_matches_full_data():
    df, _ = make_paired_models()
    tdf, cfg = prepared(df, bootstrap=boot_cfg(method="paired", resamples=500))
    result = run_paired_bootstrap(tdf, cfg, "Model_A", "seed_1", "Model_B", "seed_1")
    # Independent full-data macro difference on common pairs.
    from affinityrepro.aggregation import aggregate_all

    common_a = tdf[tdf.model_id == "Model_A"]
    common_b = tdf[tdf.model_id == "Model_B"]
    keys_b = set(zip(common_b.target_id, common_b.pair_id))
    keys_a = set(zip(common_a.target_id, common_a.pair_id))
    common = keys_a & keys_b
    sub = tdf[[(t, p) in common for t, p in zip(tdf.target_id, tdf.pair_id)]]
    agg = aggregate_all(sub, cfg)
    expected = agg[("Model_A", "seed_1")].macro_r.value - agg[("Model_B", "seed_1")].macro_r.value
    assert result.cis["delta_macro_r"].point == pytest.approx(expected, abs=1e-12)


def test_paired_label_conflict_refused():
    df, _ = make_paired_models()
    tdf, cfg = prepared(df, bootstrap=boot_cfg(method="paired", resamples=500))
    tdf = tdf.copy()
    mask = (tdf.model_id == "Model_B") & (tdf.pair_id == "SYN_G01_P001")
    tdf.loc[mask, "label"] = 123.0
    tdf.loc[mask, "label_t"] = 123.0
    result = run_paired_bootstrap(tdf, cfg, "Model_A", "seed_1", "Model_B", "seed_1")
    assert result.status == STATUS_LABEL_CONFLICT
    assert result.cis == {}


def test_bootstrap_result_serializable():
    import json

    df, _ = make_balanced()
    tdf, cfg = prepared(df, bootstrap=boot_cfg(resamples=500))
    json.dumps(run_bootstrap(tdf, cfg).to_dict())


# --- R1 F2 regression: centered replicates, constant resamples invalid ---

def test_constant_resamples_are_invalid_replicates():
    from affinityrepro.bootstrap import _centered_resample_stats, _r_from_centered

    # Constant prediction 0.3 at n=10: RC1's uncentered sums formula
    # fabricated ~1e-8 "valid" replicates for every draw.
    pred = np.full(10, 0.3)
    lab = np.arange(10, dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 10, size=(500, 10))
    stats = _centered_resample_stats(pred, lab, idx)
    r = _r_from_centered(10.0, stats[2], stats[3], stats[4])
    assert np.isnan(r).all()


def test_large_offset_replicates_accurate():
    from affinityrepro.bootstrap import _centered_resample_stats, _r_from_centered

    # True r = 0.8; the uncentered formula returned 0.0 at offset 1e8.
    x = 1e8 + np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 1e8 + np.array([2.0, 1.0, 4.0, 3.0, 5.0])
    idx = np.array([[0, 1, 2, 3, 4]])
    stats = _centered_resample_stats(x, y, idx)
    r = _r_from_centered(5.0, stats[2], stats[3], stats[4])
    assert r[0] == pytest.approx(0.8, abs=1e-12)


def test_constant_target_bootstrap_ci_unreliable():
    # A target whose predictions are a non-dyadic constant: its point r
    # is CONSTANT_INPUT (F1) and every resample is invalid, so the
    # per-target CI must surface the preserved status (F8), never OK.
    rows = []
    for i in range(12):
        rows.append({"target_id": "CONST", "pair_id": f"C{i}", "model_id": "Model_A",
                     "run_id": "seed_1", "label": float(i), "prediction": 0.3,
                     "molecular_weight": 400.0})
    rng = np.random.default_rng(1)
    for i in range(30):
        rows.append({"target_id": "BIG", "pair_id": f"B{i}", "model_id": "Model_A",
                     "run_id": "seed_1", "label": float(rng.standard_normal()),
                     "prediction": float(rng.standard_normal()), "molecular_weight": 400.0})
    tdf, cfg = prepared(pd.DataFrame(rows), bootstrap=boot_cfg(resamples=500, seed=7))
    result = run_bootstrap(tdf, cfg)
    const_ci = result.per_target_ci["CONST"]
    assert const_ci.point is None
    assert const_ci.status == "CONSTANT_INPUT"
    assert const_ci.valid_fraction == 0.0


# --- R1 F8 regression: point undefined status preserved ---

def test_make_ci_preserves_point_status():
    from affinityrepro.bootstrap import _make_ci

    reps = np.array([np.nan, np.nan, 0.5])
    ci = _make_ci("fisher_z_r", None, reps, 0.05, 1, point_status="UNDEFINED_BOUNDARY")
    assert ci.status == "UNDEFINED_BOUNDARY"
    ci2 = _make_ci("macro_r", None, reps, 0.05, 1, point_status="CONSTANT_INPUT")
    assert ci2.status == "CONSTANT_INPUT"
    ci3 = _make_ci("macro_r", None, reps, 0.05, 1)
    assert ci3.status == "NO_VALID_TARGETS"


def test_fisher_boundary_status_preserved_in_bootstrap():
    # One target with r exactly 1.0 -> Fisher point is UNDEFINED_BOUNDARY;
    # its bootstrap CI must keep that status, not NO_VALID_TARGETS.
    rows = []
    for i in range(10):
        rows.append({"target_id": "PERFECT", "pair_id": f"P{i}", "model_id": "Model_A",
                     "run_id": "seed_1", "label": float(i), "prediction": float(i),
                     "molecular_weight": 400.0})
    rng = np.random.default_rng(2)
    for i in range(20):
        rows.append({"target_id": "NOISY", "pair_id": f"N{i}", "model_id": "Model_A",
                     "run_id": "seed_1", "label": float(rng.standard_normal()),
                     "prediction": float(rng.standard_normal()), "molecular_weight": 400.0})
    tdf, cfg = prepared(pd.DataFrame(rows), bootstrap=boot_cfg(resamples=500, seed=9))
    result = run_bootstrap(tdf, cfg)
    assert result.cis["fisher_z_r"].point is None
    assert result.cis["fisher_z_r"].status == "UNDEFINED_BOUNDARY"


def test_stratified_constant_target_replicates_invalid():
    # Behavioral F2 regression via the public replicate path: a constant
    # 0.3 prediction target must yield only invalid (NaN) replicates.
    from affinityrepro.bootstrap import _stratified_replicates

    targets = [("CONST", np.full(10, 0.3), np.arange(10, dtype=float))]
    R, pooled = _stratified_replicates(targets, 500, np.random.default_rng(0))
    assert np.isnan(R[:, 0]).all()
    assert np.isnan(pooled).all()


def test_stratified_large_offset_pooled_accurate():
    from affinityrepro.bootstrap import _stratified_replicates

    x = 1e8 + np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 1e8 + np.array([2.0, 1.0, 4.0, 3.0, 5.0])
    R, pooled = _stratified_replicates([("T", x, y)], 200, np.random.default_rng(3))
    valid = pooled[~np.isnan(pooled)]
    assert len(valid) > 0
    assert np.all(np.abs(valid) <= 1.0)
    # Identity resample (all five distinct) must give exactly 0.8.
    assert np.any(np.abs(valid - 0.8) < 1e-12)
