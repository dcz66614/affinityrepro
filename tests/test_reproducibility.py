"""Fixture reproducibility tests (T003). Later tasks extend this file."""

import hashlib

from affinityrepro.schema import AnalysisConfig
from affinityrepro.synthetic import (
    fixture_csv_bytes,
    fixture_manifest,
    generate_all_sample_data,
    make_balanced,
    make_between_target_shift,
    make_coverage_dataset,
    make_invalid,
    make_paired_models,
    make_two_target_17_123,
    make_unbalanced,
)
from affinityrepro.validate import validate_table

GENERATORS = [make_balanced, make_unbalanced, make_two_target_17_123,
              make_between_target_shift, make_paired_models, make_invalid]


def test_fixture_byte_reproducible():
    for gen in GENERATORS:
        df1, _ = gen()
        df2, _ = gen()
        assert fixture_csv_bytes(df1) == fixture_csv_bytes(df2), gen.__name__


def test_fixture_manifest_hashes_match():
    manifest = fixture_manifest()
    assert manifest["synthetic"] is True
    df, _ = make_balanced()
    expected = hashlib.sha256(fixture_csv_bytes(df)).hexdigest()
    assert manifest["fixtures"]["SYN-A-balanced"]["sha256"] == expected
    assert manifest["fixtures"]["SYN-A-balanced"]["rows"] == 300


def test_fixture_shapes():
    df, _ = make_balanced()
    assert len(df) == 300
    assert df.target_id.nunique() == 10

    df2, _ = make_two_target_17_123()
    counts = df2.groupby("target_id").size().to_dict()
    assert counts == {"SYN_T17": 17, "SYN_T123": 123}

    df3, _ = make_paired_models()
    a = set(zip(df3[df3.model_id == "Model_A"].target_id, df3[df3.model_id == "Model_A"].pair_id))
    b = set(zip(df3[df3.model_id == "Model_B"].target_id, df3[df3.model_id == "Model_B"].pair_id))
    assert len(a & b) == 240
    assert len(a - b) == 5
    assert len(b - a) == 3


def test_fixture_validates_clean():
    for gen in (make_balanced, make_unbalanced, make_between_target_shift, make_paired_models):
        df, _ = gen()
        result = validate_table(df.astype(str), AnalysisConfig())
        assert result.ok, (gen.__name__, [e.code for e in result.errors])


def test_fixture_invalid_defects_detected():
    df, spec = make_invalid()
    result = validate_table(df, AnalysisConfig())
    assert not result.ok
    codes = [e.code for e in result.errors]
    assert "DUPLICATE_KEY" in codes
    assert "MISSING_VALUE" in codes
    assert "NON_FINITE" in codes
    assert "LABEL_CONFLICT" in codes
    assert result.paired_comparison_blocked
    assert spec.to_dict()["synthetic"] is True


def test_fixture_invalid_drop_invalid_records_exclusions():
    df, _ = make_invalid()
    result = validate_table(df, AnalysisConfig(missing_policy="drop_invalid"))
    excluded_codes = [e.code for e in result.excluded]
    assert "DUPLICATE_KEY" in excluded_codes
    assert "MISSING_VALUE" in excluded_codes
    assert "NON_FINITE" in excluded_codes
    # Label conflict blocks paired use only under drop_invalid (T013 F1).
    assert result.ok
    assert result.paired_comparison_blocked


def test_coverage_dataset_seed_scheme():
    d0a = make_coverage_dataset(0)
    d0b = make_coverage_dataset(0)
    d1 = make_coverage_dataset(1)
    assert fixture_csv_bytes(d0a) == fixture_csv_bytes(d0b)
    assert fixture_csv_bytes(d0a) != fixture_csv_bytes(d1)
    assert d0a.target_id.nunique() == 10
    ns = sorted(d0a.groupby("target_id").size().tolist())
    assert ns == sorted([30, 45, 60, 75, 90, 105, 120, 50, 80, 100])


def test_generate_all_sample_data(tmp_path):
    manifest = generate_all_sample_data(tmp_path)
    for name in ("synthetic_balanced.csv", "synthetic_unbalanced.csv",
                 "synthetic_between_target_shift.csv", "synthetic_paired_models.csv",
                 "fixture_manifest.json"):
        assert (tmp_path / name).exists()
    assert manifest["fixtures"]["SYN-G-paired-model"]["rows"] == 488
