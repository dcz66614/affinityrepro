"""Contract tests for ingest + validate (T002, BOOK §6/§10)."""

import hashlib

import pandas as pd
import pytest

from affinityrepro.ingest import input_sha256, load_table
from affinityrepro.schema import (
    SCHEMA_CONFIG,
    AnalysisConfig,
    BootstrapConfig,
    TransformSpec,
)
from affinityrepro.validate import validate_table

HEADER = "target_id,pair_id,model_id,run_id,label,prediction,molecular_weight\n"


def make_csv(rows: str, header: str = HEADER) -> bytes:
    return (header + rows).encode()


VALID_ROWS = (
    "SYN_T01,SYN_P001,Model_A,seed_1,1.0,1.0,400.0\n"
    "SYN_T01,SYN_P002,Model_A,seed_1,2.0,2.0,420.0\n"
    "SYN_T01,SYN_P003,Model_A,seed_1,3.0,3.0,380.0\n"
    "SYN_T02,SYN_P001,Model_A,seed_1,1.0,1.0,410.0\n"
    "SYN_T02,SYN_P002,Model_A,seed_1,2.0,3.0,430.0\n"
    "SYN_T02,SYN_P003,Model_A,seed_1,3.0,2.0,390.0\n"
)


def codes(result, attr="errors"):
    return [e.code for e in getattr(result, attr)]


def test_valid_minimal_csv_passes_strict():
    df = load_table(make_csv(VALID_ROWS))
    result = validate_table(df, AnalysisConfig())
    assert result.ok
    assert result.rows_input == 6
    assert result.rows_used == 6
    assert result.target_count == 2
    assert result.model_runs == (("Model_A", "seed_1"),)
    assert not result.paired_comparison_blocked


def test_tsv_sniffing():
    raw = VALID_ROWS.replace(",", "\t").encode()
    header = HEADER.replace(",", "\t").encode()
    df = load_table(header + raw)
    result = validate_table(df, AnalysisConfig())
    assert result.ok
    assert result.rows_used == 6


def test_explicit_delimiter():
    raw = ("target_id;pair_id;label;prediction\nT1;P1;1.0;1.0\nT1;P2;2.0;2.0\nT1;P3;3.0;3.0\n").encode()
    df = load_table(raw, delimiter=";")
    result = validate_table(df, AnalysisConfig())
    assert result.ok


def test_custom_column_mapping():
    raw = b"prot,compound,exp,pred\nT1,P1,1.0,1.0\nT1,P2,2.0,2.0\nT1,P3,3.0,3.0\n"
    cfg = AnalysisConfig(target_col="prot", pair_col="compound", label_col="exp", prediction_col="pred", model_col=None, run_col=None, mw_col=None)
    result = validate_table(load_table(raw), cfg)
    assert result.ok
    assert list(result.clean_df.columns)[:4] == ["target_id", "pair_id", "model_id", "run_id"]


def test_missing_column_blocks_both_modes():
    raw = b"target_id,pair_id,label\nT1,P1,1.0\n"
    for policy in ("strict", "drop_invalid"):
        result = validate_table(load_table(raw), AnalysisConfig(missing_policy=policy))
        assert not result.ok
        assert "MISSING_COLUMN" in codes(result)


def test_empty_input_raises():
    with pytest.raises(ValueError, match="EMPTY_INPUT"):
        load_table(b"")
    with pytest.raises(ValueError, match="EMPTY_INPUT"):
        load_table(b"   \n")


def test_header_only_no_rows():
    df = load_table(make_csv(""))
    result = validate_table(df, AnalysisConfig())
    assert not result.ok
    assert "EMPTY_INPUT" in codes(result)


def test_empty_target_id_strict():
    rows = ",SYN_P001,Model_A,seed_1,1.0,1.0,400.0\n" + VALID_ROWS
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert "EMPTY_TARGET_ID" in codes(result)


def test_empty_pair_id_strict():
    rows = "SYN_T01,,Model_A,seed_1,1.0,1.0,400.0\n" + VALID_ROWS
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert "EMPTY_PAIR_ID" in codes(result)


def test_missing_label_value_strict():
    rows = "SYN_T01,SYN_P001,Model_A,seed_1,,1.0,400.0\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert "MISSING_VALUE" in codes(result)


def test_non_numeric_prediction_strict():
    rows = "SYN_T01,SYN_P001,Model_A,seed_1,1.0,abc,400.0\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert "NON_NUMERIC" in codes(result)


@pytest.mark.parametrize("bad", ["inf", "-inf", "nan", "NaN"])
def test_non_finite_values_strict(bad):
    rows = f"SYN_T01,SYN_P001,Model_A,seed_1,1.0,{bad},400.0\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert "NON_FINITE" in codes(result)


def test_duplicate_key_strict_blocks():
    rows = VALID_ROWS + "SYN_T01,SYN_P001,Model_A,seed_1,1.0,1.0,400.0\n"
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert "DUPLICATE_KEY" in codes(result)


def test_duplicate_key_drop_invalid_keeps_first():
    rows = VALID_ROWS + "SYN_T01,SYN_P001,Model_A,seed_1,9.0,9.0,400.0\n"
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig(missing_policy="drop_invalid"))
    assert result.ok
    assert result.rows_used == 6
    assert "DUPLICATE_KEY" in codes(result, "excluded")
    kept = result.clean_df[(result.clean_df.target_id == "SYN_T01") & (result.clean_df.pair_id == "SYN_P001")]
    assert float(kept.label.iloc[0]) == 1.0


def test_same_pair_different_model_allowed():
    rows = VALID_ROWS + "SYN_T01,SYN_P001,Model_B,seed_1,1.0,1.2,400.0\n"
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert result.ok
    assert len(result.model_runs) == 2


def test_label_conflict_blocks_paired():
    rows = VALID_ROWS + "SYN_T01,SYN_P001,Model_B,seed_1,2.0,1.2,400.0\n"
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert "LABEL_CONFLICT" in codes(result)
    assert result.paired_comparison_blocked
    assert result.label_conflicts == (("SYN_T01", "SYN_P001"),)


def test_label_conflict_drop_invalid_blocks_paired_only():
    # BOOK §6.1: a label conflict blocks paired comparison; under
    # drop_invalid single-model analysis may proceed (T013 F1).
    rows = VALID_ROWS + "SYN_T01,SYN_P001,Model_B,seed_1,2.0,1.2,400.0\n"
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig(missing_policy="drop_invalid"))
    assert result.ok
    assert result.paired_comparison_blocked
    assert "LABEL_CONFLICT" in codes(result)


def test_default_model_run_fill():
    raw = b"target_id,pair_id,label,prediction\nT1,P1,1.0,1.0\nT1,P2,2.0,2.0\nT1,P3,3.0,3.0\n"
    result = validate_table(load_table(raw), AnalysisConfig())
    assert result.ok
    assert result.model_runs == (("model_1", "run_1"),)


def test_empty_model_cell_defaults():
    rows = "SYN_T01,SYN_P001,,seed_1,1.0,1.0,400.0\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert result.ok
    assert ("model_1", "seed_1") in result.model_runs


def test_mw_transform_without_mw_column():
    raw = b"target_id,pair_id,label,prediction\nT1,P1,1.0,1.0\nT1,P2,2.0,2.0\nT1,P3,3.0,3.0\n"
    cfg = AnalysisConfig(prediction_transform=TransformSpec(name="boltz2_mw_v1"))
    result = validate_table(load_table(raw), cfg)
    assert not result.ok
    assert "MISSING_MW" in codes(result)


def test_mw_non_positive_under_mw_transform():
    rows = "SYN_T01,SYN_P001,Model_A,seed_1,1.0,1.0,0.0\n" + VALID_ROWS.split("\n", 1)[1]
    cfg = AnalysisConfig(prediction_transform=TransformSpec(name="boltz2_mw_v1"))
    result = validate_table(load_table(make_csv(rows)), cfg)
    assert not result.ok
    assert "NON_POSITIVE_MW" in codes(result)


def test_mw_non_positive_ignored_without_mw_transform():
    rows = "SYN_T01,SYN_P001,Model_A,seed_1,1.0,1.0,0.0\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert result.ok


def test_mw_non_numeric_ignored_without_mw_transform():
    # R1 F7: MW cells are enforced only when the MW preset needs them
    # (BOOK: molecular_weight is required > 0 only for MW correction).
    rows = "SYN_T01,SYN_P001,Model_A,seed_1,1.0,1.0,heavy\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert result.ok
    cfg = AnalysisConfig(prediction_transform=TransformSpec(name="boltz2_mw_v1"))
    result2 = validate_table(load_table(make_csv(rows)), cfg)
    assert not result2.ok
    assert "NON_NUMERIC" in codes(result2)


def test_mw_blank_cells_ignored_without_mw_transform():
    # R1 F7: blank molecular_weight cells must not reject rows when
    # boltz2_mw_v1 is disabled; under the preset they still block.
    rows = "SYN_T01,SYN_P001,Model_A,seed_1,1.0,1.0,\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert result.ok
    assert result.rows_used == 6
    cfg = AnalysisConfig(prediction_transform=TransformSpec(name="boltz2_mw_v1"))
    result2 = validate_table(load_table(make_csv(rows)), cfg)
    assert not result2.ok
    assert "MISSING_VALUE" in codes(result2)


def test_too_many_targets():
    lines = [f"T{i:03d},P1,Model_A,seed_1,1.0,1.0,400.0" for i in range(201)]
    result = validate_table(load_table(make_csv("\n".join(lines) + "\n")), AnalysisConfig())
    assert not result.ok
    assert "TOO_MANY_TARGETS" in codes(result)


def test_too_many_model_runs():
    lines = []
    for m in range(6):
        for p in range(3):
            lines.append(f"T1,P{p},Model_{m},seed_1,{p}.0,{p}.0,400.0")
    result = validate_table(load_table(make_csv("\n".join(lines) + "\n")), AnalysisConfig())
    assert not result.ok
    assert "TOO_MANY_MODELS" in codes(result)


def test_too_many_rows(monkeypatch):
    import affinityrepro.validate as v

    monkeypatch.setattr(v, "MAX_ROWS", 5)
    result = validate_table(load_table(make_csv(VALID_ROWS)), AnalysisConfig())
    assert not result.ok
    assert "TOO_MANY_ROWS" in codes(result)


def test_drop_invalid_excludes_bad_rows_with_reasons():
    rows = (
        "SYN_T01,SYN_P001,Model_A,seed_1,,1.0,400.0\n"
        "SYN_T01,SYN_P002,Model_A,seed_1,2.0,xyz,400.0\n"
        + "\n".join(VALID_ROWS.split("\n")[2:])
    )
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig(missing_policy="drop_invalid"))
    assert result.ok
    assert result.rows_input == 6
    assert result.rows_used == 4
    assert codes(result, "excluded") == ["MISSING_VALUE", "NON_NUMERIC"]


def test_drop_invalid_all_bad_no_valid_rows():
    rows = "SYN_T01,SYN_P001,Model_A,seed_1,,1.0,400.0\n"
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig(missing_policy="drop_invalid"))
    assert not result.ok
    assert "NO_VALID_ROWS" in codes(result)


def test_clean_df_sorted_and_typed():
    shuffled = "\n".join(reversed(VALID_ROWS.strip().split("\n"))) + "\n"
    result = validate_table(load_table(make_csv(shuffled)), AnalysisConfig())
    assert result.ok
    keys = list(zip(result.clean_df.model_id, result.clean_df.run_id, result.clean_df.target_id, result.clean_df.pair_id))
    assert keys == sorted(keys)
    assert str(result.clean_df.label.dtype) == "float64"


def test_whitespace_ids_stripped():
    rows = " SYN_T01 , SYN_P001 ,Model_A,seed_1,1.0,1.0,400.0\n" + VALID_ROWS.split("\n", 1)[1]
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert result.ok
    assert "SYN_T01" in set(result.clean_df.target_id)


def test_config_round_trip():
    cfg = AnalysisConfig(
        missing_policy="drop_invalid",
        label_transform=TransformSpec(name="pIC50_from_uM", output_unit="pIC50"),
        prediction_transform=TransformSpec(name="affine", params=(("a", 2.0), ("b", -1.0)), output_unit="pIC50"),
        bootstrap=BootstrapConfig(method="target_cluster", resamples=1000, seed=7, alpha=0.1),
        inference_metadata=(("model_name", "synthetic"),),
    )
    d = cfg.to_dict()
    assert d["schema"] == SCHEMA_CONFIG
    assert AnalysisConfig.from_dict(d) == cfg


def test_bootstrap_resamples_bounds():
    with pytest.raises(ValueError):
        BootstrapConfig(resamples=499)
    with pytest.raises(ValueError):
        BootstrapConfig(resamples=5001)
    BootstrapConfig(resamples=500)
    BootstrapConfig(resamples=5000)


def test_transform_validation():
    with pytest.raises(ValueError):
        TransformSpec(name="sqrt")
    with pytest.raises(ValueError):
        TransformSpec(name="affine", params=(("a", 1.0),))
    with pytest.raises(ValueError):
        TransformSpec(name="log10", params=(("a", 1.0),))
    with pytest.raises(ValueError):
        AnalysisConfig(label_transform=TransformSpec(name="boltz2_mw_v1"))


def test_config_validation():
    with pytest.raises(ValueError):
        AnalysisConfig(missing_policy="ignore")
    with pytest.raises(ValueError):
        AnalysisConfig(aggregations=("median",))
    with pytest.raises(ValueError):
        BootstrapConfig(method="row")


def test_input_sha256_known_value():
    data = b"affinityrepro"
    assert input_sha256(data) == hashlib.sha256(data).hexdigest()


def test_validation_result_to_dict_jsonable():
    import json

    result = validate_table(load_table(make_csv(VALID_ROWS)), AnalysisConfig())
    json.dumps(result.to_dict())
    assert result.to_dict()["rows_used"] == 6


def test_strict_reports_all_bad_rows():
    rows = (
        ",SYN_P001,Model_A,seed_1,1.0,1.0,400.0\n"
        "SYN_T01,,Model_A,seed_1,1.0,1.0,400.0\n"
        + VALID_ROWS
    )
    result = validate_table(load_table(make_csv(rows)), AnalysisConfig())
    assert not result.ok
    assert codes(result).count("EMPTY_TARGET_ID") == 1
    assert codes(result).count("EMPTY_PAIR_ID") == 1


def test_dataframe_input_without_load_table():
    df = pd.DataFrame({
        "target_id": ["T1", "T1", "T1"],
        "pair_id": ["P1", "P2", "P3"],
        "label": ["1.0", "2.0", "3.0"],
        "prediction": ["1.0", "2.0", "3.0"],
    })
    result = validate_table(df, AnalysisConfig())
    assert result.ok
    assert result.rows_used == 3
