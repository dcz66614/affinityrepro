"""100-case oracle comparison (T008, BOOK §13.1).

Product metrics/aggregation/transforms are compared against the
independent pure-Python oracle in tests/oracle.py. Tolerance: absolute
error <= 1e-10 for values; statuses must match exactly.
"""

import numpy as np
import pandas as pd
import pytest

from affinityrepro.aggregation import aggregate_all
from affinityrepro.metrics import kendall_tau_b, mae, pearson_r, rmse
from affinityrepro.schema import AnalysisConfig, TransformSpec
from affinityrepro.transforms import apply_transform, apply_transforms
from affinityrepro.validate import validate_table
from oracle import (
    oracle_fisher_z,
    oracle_kendall_tau_b,
    oracle_macro,
    oracle_mae,
    oracle_n_weighted,
    oracle_pearson,
    oracle_rmse,
    oracle_transform,
)

TOL = 1e-10


def assert_close(product_value, oracle_value):
    if oracle_value is None:
        assert product_value is None
    else:
        assert product_value is not None
        assert abs(product_value - oracle_value) <= TOL


def make_case(case_index: int):
    """Deterministic case generator: varied T, n, rho, shifts, edges."""
    rng = np.random.default_rng(9000 + case_index)
    n_targets = int(rng.integers(2, 13))
    rows = []
    for t in range(n_targets):
        tid = f"C{case_index:03d}_T{t:02d}"
        n = int(rng.integers(3, 61))
        rho = float(rng.uniform(-0.9, 0.95))
        shift = float(rng.uniform(-2.0, 2.0)) if case_index % 3 == 0 else 0.0
        label = rng.standard_normal(n) + shift
        pred = rho * (label - shift) + np.sqrt(max(0.0, 1 - rho * rho)) * rng.standard_normal(n) + shift
        if case_index % 17 == 0 and t == 0:
            pred = np.full(n, 1.25)  # constant-prediction target
        if case_index % 23 == 0 and t == 0:
            pred = 2.0 * label + 1.0  # perfect-correlation target (Fisher boundary)
        if case_index % 29 == 0 and t == 0:
            n = 3  # minimal-n target
            label = label[:3]
            pred = pred[:3]
        mw = rng.uniform(200.0, 800.0, len(label))
        for i in range(len(label)):
            rows.append({
                "target_id": tid, "pair_id": f"{tid}_P{i:03d}", "model_id": "Model_A",
                "run_id": "seed_1", "label": float(label[i]), "prediction": float(pred[i]),
                "molecular_weight": float(mw[i]),
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("case_index", range(100))
def test_oracle_case(case_index):
    df = make_case(case_index)
    cfg = AnalysisConfig(label_unit="pIC50", prediction_unit="pIC50")
    validated = validate_table(df.astype(str), cfg)
    assert validated.ok, [e.code for e in validated.errors]
    transformed = apply_transforms(validated.clean_df, cfg)
    assert transformed.ok
    agg = aggregate_all(transformed.df, cfg)[("Model_A", "seed_1")]

    # Per-target comparisons.
    oracle_pairs = []
    for tm in agg.per_target:
        group = transformed.df[transformed.df.target_id == tm.target_id]
        pred = group["prediction_t"].tolist()
        lab = group["label_t"].tolist()
        o_r, o_rs = oracle_pearson(pred, lab)
        assert tm.pearson_r.status == o_rs, (case_index, tm.target_id)
        assert_close(tm.pearson_r.value, o_r)
        o_t, o_ts = oracle_kendall_tau_b(pred, lab)
        assert tm.kendall_tau.status == o_ts
        assert_close(tm.kendall_tau.value, o_t)
        o_m, _ = oracle_mae(pred, lab)
        assert_close(tm.mae.value, o_m)
        o_rm, _ = oracle_rmse(pred, lab)
        assert_close(tm.rmse.value, o_rm)
        if o_rs == "OK":
            oracle_pairs.append((o_r, len(pred)))

    # Pooled comparisons.
    pred_all = transformed.df["prediction_t"].tolist()
    lab_all = transformed.df["label_t"].tolist()
    o_pr, o_prs = oracle_pearson(pred_all, lab_all)
    assert agg.pooled_pearson.status == o_prs
    assert_close(agg.pooled_pearson.value, o_pr)
    o_pt, _ = oracle_kendall_tau_b(pred_all, lab_all)
    assert_close(agg.pooled_kendall.value, o_pt)

    # Aggregation comparisons.
    o_macro, o_ms = oracle_macro(oracle_pairs)
    assert agg.macro_r.status == o_ms
    assert_close(agg.macro_r.value, o_macro)
    o_nw, o_ns = oracle_n_weighted(oracle_pairs)
    assert agg.n_weighted_r.status == o_ns
    assert_close(agg.n_weighted_r.value, o_nw)
    o_fz, o_fs = oracle_fisher_z(oracle_pairs)
    assert agg.fisher_z_r.status == o_fs
    assert_close(agg.fisher_z_r.value, o_fz)


def test_oracle_transforms_match_product():
    rng = np.random.default_rng(77)
    xs = np.exp(rng.normal(0.0, 1.0, 200))  # positive values
    mws = rng.uniform(200.0, 800.0, 200)
    specs = [
        ("identity", TransformSpec(name="identity"), {}),
        ("log10", TransformSpec(name="log10"), {}),
        ("negative_log10", TransformSpec(name="negative_log10"), {}),
        ("pIC50_from_M", TransformSpec(name="pIC50_from_M"), {}),
        ("pIC50_from_uM", TransformSpec(name="pIC50_from_uM"), {}),
        ("pIC50_from_nM", TransformSpec(name="pIC50_from_nM"), {}),
        ("affine", TransformSpec(name="affine", params=(("a", 1.7), ("b", -0.4))), {"a": 1.7, "b": -0.4}),
    ]
    for name, spec, kw in specs:
        out, bad, _ = apply_transform(xs, spec)
        assert not bad.any()
        for i in range(0, 200, 17):
            assert abs(out[i] - oracle_transform(name, xs[i], **kw)) <= TOL
    out, bad, _ = apply_transform(xs, TransformSpec(name="boltz2_mw_v1"), mw=mws)
    for i in range(0, 200, 17):
        assert abs(out[i] - oracle_transform("boltz2_mw_v1", xs[i], mw=mws[i])) <= TOL


def test_oracle_module_does_not_import_product():
    import pathlib

    text = pathlib.Path(__file__).with_name("oracle.py").read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        assert not stripped.startswith(("import affinityrepro", "from affinityrepro")), line
    assert "import math" in text  # sanity: file read correctly
