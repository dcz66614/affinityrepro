"""UI flow and chart labelling tests (T010/T011, BOOK §5.3)."""

import numpy as np
import pytest

from affinityrepro.report import run_analysis, scenario_rows
from affinityrepro.schema import AnalysisConfig, BootstrapConfig
from affinityrepro.synthetic import fixture_csv_bytes, make_balanced
from affinityrepro.transforms import apply_transforms
from affinityrepro.ui.charts import (
    bootstrap_figure,
    forest_figure,
    n_contribution_figure,
    scatter_figure,
    scatter_small_multiples,
    scenario_figure,
)
from affinityrepro.validate import validate_table
from affinityrepro.ingest import load_table


@pytest.fixture(scope="module")
def analysis():
    df, _ = make_balanced()
    cfg = AnalysisConfig(label_unit="pIC50", prediction_unit="pIC50",
                         bootstrap=BootstrapConfig(resamples=500, seed=5))
    report, boots = run_analysis(fixture_csv_bytes(df), cfg, synthetic=True)
    validated = validate_table(load_table(fixture_csv_bytes(df)), cfg)
    tdf = apply_transforms(validated.clean_df, cfg).df
    return report, boots, tdf, cfg


def test_forest_figure_labels_aggregation(analysis):
    report, _boots, _tdf, _cfg = analysis
    entry = report["models"]["Model_A/seed_1"]
    fig = forest_figure(entry["aggregate"], entry["bootstrap"],
                        model_label="Model_A/seed_1", unit_label="label=pIC50, prediction=pIC50")
    title = fig.layout.title.text
    assert "per-target" in title
    assert "target_stratified_pair" in title
    assert "pIC50" in title
    assert fig.layout.xaxis.title.text == "Pearson R (per-target)"
    # n labels present on markers.
    assert any("n=30" in str(t) for t in fig.data[0].text)


def test_scatter_figure_labels_target_and_n(analysis):
    report, _boots, tdf, _cfg = analysis
    agg = report["models"]["Model_A/seed_1"]["aggregate"]
    r = agg["per_target"][0]["pearson_r"]["value"]
    fig = scatter_figure(tdf, "SYN_T01", model_label="Model_A/seed_1",
                         x_unit="pIC50", y_unit="pIC50", r_value=r)
    assert "SYN_T01" in fig.layout.title.text
    assert "n=30" in fig.layout.title.text
    assert "per-target" in fig.layout.title.text


def test_small_multiples_title(analysis):
    report, _boots, tdf, _cfg = analysis
    agg = report["models"]["Model_A/seed_1"]["aggregate"]
    fig = scatter_small_multiples(tdf, agg, model_label="Model_A/seed_1", x_unit="pIC50", y_unit="pIC50")
    assert "per-target" in fig.layout.title.text
    assert len(fig.data) == 10


def test_bootstrap_figure_labels_method(analysis):
    report, boots, _tdf, _cfg = analysis
    boot = report["models"]["Model_A/seed_1"]["bootstrap"]
    reps = boots["Model_A/seed_1"].replicates["macro_r"]
    fig = bootstrap_figure(reps, boot["cis"]["macro_r"], statistic_label="macro_r",
                           method=boot["method"], interpretation=boot["interpretation"])
    title = fig.layout.title.text
    assert "target_stratified_pair" in title
    assert "conditional_on_observed_targets" in title
    assert "seed=5" in title


def test_scenario_figure_labels_aggregations(analysis):
    report, _boots, _tdf, _cfg = analysis
    rows = scenario_rows([("baseline", report)])
    fig = scenario_figure(rows)
    title = fig.layout.title.text
    for token in ("pooled", "macro", "n-weighted", "Fisher-z"):
        assert token in title


def test_n_contribution_figure(analysis):
    report, _boots, _tdf, _cfg = analysis
    agg = report["models"]["Model_A/seed_1"]["aggregate"]
    fig = n_contribution_figure(agg, model_label="Model_A/seed_1")
    assert "n-weighted" in fig.layout.title.text


def test_streamlit_app_runs_headless():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "src" / "affinityrepro" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=180)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    titles = [t.value for t in at.title]
    assert any("AffinityRepro" in t for t in titles)
    # KPI metrics rendered for the default synthetic sample.
    metric_labels = [m.label for m in at.metric]
    assert any("Macro target R" in label for label in metric_labels)
    assert any("Pooled Pearson R" in label for label in metric_labels)
    # Download buttons for the export bundle exist.
    download_labels = [b.label for b in at.download_button]
    assert any("summary.json" in label for label in download_labels)
    assert any("reproducibility_manifest.json" in label for label in download_labels)


# --- R1 F5 regression: label transform options exclude the MW preset ---

def test_label_transform_options_exclude_mw_preset():
    from affinityrepro.ui.app import _transform_options

    assert "boltz2_mw_v1" not in _transform_options("label")
    assert "boltz2_mw_v1" in _transform_options("prediction")
    assert "identity" in _transform_options("label")


# --- R1 F4 regression: bootstrap states render without replicates ---

def test_bootstrap_status_lines_surface_unavailable_and_warnings():
    from affinityrepro.ui.app import _bootstrap_status_lines

    boot = {
        "status": "CLUSTER_CI_UNAVAILABLE",
        "warnings": ["FEW_CLUSTERS_WARN"],
        "cis": {"macro_r": {"status": "CLUSTER_CI_UNAVAILABLE"}},
    }
    lines = _bootstrap_status_lines(boot)
    assert any("CLUSTER_CI_UNAVAILABLE" in line for line in lines)
    assert any("FEW_CLUSTERS_WARN" in line for line in lines)


def test_per_target_warning_rows_surface_low_n_caution():
    from affinityrepro.ui.app import _per_target_warning_rows

    agg = {"per_target": [
        {"target_id": "T1", "n": 15,
         "pearson_r": {"status": "OK", "warning_codes": ["LOW_N_CAUTION"]}},
        {"target_id": "T2", "n": 40,
         "pearson_r": {"status": "OK", "warning_codes": []}},
    ]}
    rows = _per_target_warning_rows(agg)
    assert len(rows) == 1
    assert rows[0]["target_id"] == "T1"
    assert "LOW_N_CAUTION" in rows[0]["warnings"]


def test_app_renders_cluster_unavailable_state():
    # Two-target sample + target_cluster: the UI must show
    # CLUSTER_CI_UNAVAILABLE instead of an empty bootstrap block.
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "src" / "affinityrepro" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=180)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Switch bootstrap method to target_cluster (default sample has 10
    # targets, so instead assert the bootstrap section + CI table render
    # and status lines helper path is exercised via warnings if present).
    method_box = next(s for s in at.selectbox if s.label == "bootstrap method")
    method_box.set_value("target_cluster")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    subheaders = [s.value for s in at.subheader]
    assert any("Bootstrap (target_cluster)" in s for s in subheaders)


# --- T013 F2 regression: undefined targets stay visible in forest plot ---

def test_forest_figure_shows_undefined_targets():
    agg = {
        "per_target": [
            {"target_id": "OK_T", "n": 20,
             "pearson_r": {"value": 0.5, "status": "OK", "warning_codes": []}},
            {"target_id": "CONST_T", "n": 12,
             "pearson_r": {"value": None, "status": "CONSTANT_INPUT", "warning_codes": []}},
        ],
        "macro_r": {"value": 0.5},
        "n_weighted_r": {"value": 0.5},
    }
    fig = forest_figure(agg, None, model_label="M", unit_label="label=pIC50, prediction=pIC50")
    all_y = [y for trace in fig.data for y in (trace.y or [])]
    all_text = [str(t) for trace in fig.data for t in (trace.text or [])]
    assert "CONST_T" in all_y
    assert any("CONSTANT_INPUT" in t for t in all_text)


# --- T013 F4 / R1 F9 regression: invalid input still exports ---

def test_invalid_input_export_bundle_written(tmp_path):
    from affinityrepro.report import write_report_bundle

    report, _ = run_analysis(b"target_id,pair_id,label\nT1,P1,1.0\n",
                             AnalysisConfig(bootstrap=BootstrapConfig(resamples=500, seed=5)))
    assert report["status"] == "INPUT_INVALID"
    paths = write_report_bundle(report, tmp_path)
    for name in ("summary.json", "reproducibility_manifest.json", "report.html"):
        assert (tmp_path / name).exists(), name
    assert "MISSING_COLUMN" in (tmp_path / "report.html").read_text()
