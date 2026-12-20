"""End-to-end integration tests (T012).

Full flow on synthetic data only: bytes in -> validation -> transforms
-> aggregation -> bootstrap -> export bundle -> re-read artifacts.
Offline by construction: no network calls anywhere in the pipeline.
"""

import json

import pytest

from affinityrepro.report import run_analysis, run_scenarios, write_report_bundle
from affinityrepro.schema import AnalysisConfig, BootstrapConfig, TransformSpec
from affinityrepro.synthetic import fixture_csv_bytes, make_label_transform, make_paired_models


def test_e2e_label_transform_scenario_flow(tmp_path):
    df, _ = make_label_transform()
    data = fixture_csv_bytes(df)
    cfg = AnalysisConfig(
        label_transform=TransformSpec(name="pIC50_from_uM"),
        prediction_transform=TransformSpec(name="affine", params=(("a", -1.0), ("b", 6.0)), output_unit="pIC50"),
        label_unit="uM", prediction_unit="log10[uM]",
        bootstrap=BootstrapConfig(resamples=1000, seed=99),
    )
    report, boots = run_analysis(data, cfg, synthetic=True)
    assert report["status"] == "OK"
    agg = report["models"]["Model_A/seed_1"]["aggregate"]
    # pIC50-scale correlation should be strongly positive (noise sd 0.15).
    assert agg["macro_r"]["value"] > 0.8
    assert agg["pooled_mae"]["status"] == "OK"  # units consistent on pIC50 scale

    mw_cfg = AnalysisConfig(
        label_transform=TransformSpec(name="pIC50_from_uM"),
        prediction_transform=TransformSpec(name="boltz2_mw_v1"),
        label_unit="uM", prediction_unit="log10[uM]",
        bootstrap=BootstrapConfig(resamples=500, seed=99),
    )
    _reports, rows = run_scenarios(data, [("pic50", cfg), ("mw_preset", mw_cfg)], synthetic=True)
    assert {r["scenario"] for r in rows} == {"pic50", "mw_preset"}

    paths = write_report_bundle(report, tmp_path, scenarios=rows, bootstraps=boots)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["manifest"]["config"]["label_transform"]["name"] == "pIC50_from_uM"
    assert summary["manifest"]["transform_log"][0]["formula"] == "6 - log10(x[uM])"
    scenario_csv = (tmp_path / "scenario_comparison.csv").read_text()
    assert "mw_preset" in scenario_csv
    assert paths["report.html"]


def test_e2e_paired_flow_and_export(tmp_path):
    df, _ = make_paired_models()
    cfg = AnalysisConfig(label_unit="pIC50", prediction_unit="pIC50",
                         bootstrap=BootstrapConfig(method="paired", resamples=1000, seed=7))
    report, boots = run_analysis(fixture_csv_bytes(df), cfg, synthetic=True)
    assert report["status"] == "OK"
    delta = report["paired_bootstrap"]["cis"]["delta_macro_r"]
    assert delta["point"] > 0
    assert delta["ci_low"] is not None
    write_report_bundle(report, tmp_path, bootstraps=boots)
    per_target = (tmp_path / "per_target_metrics.csv").read_text()
    assert "Model_A" in per_target and "Model_B" in per_target


def test_e2e_cluster_bootstrap_small_target_count():
    df, _ = make_label_transform()  # 4 targets -> cluster CI unavailable
    cfg = AnalysisConfig(label_unit="uM", prediction_unit="log10[uM]",
                         bootstrap=BootstrapConfig(method="target_cluster", resamples=500, seed=1))
    report, _ = run_analysis(fixture_csv_bytes(df), cfg, synthetic=True)
    boot = report["models"]["Model_A/seed_1"]["bootstrap"]
    assert boot["status"] == "CLUSTER_CI_UNAVAILABLE"
    assert boot["cis"]["macro_r"]["ci_low"] is None
    assert boot["cis"]["macro_r"]["point"] is not None


def test_e2e_drop_invalid_flow_records_exclusions():
    from affinityrepro.synthetic import make_invalid

    df, _ = make_invalid()
    cfg = AnalysisConfig(missing_policy="drop_invalid", label_unit="pIC50", prediction_unit="pIC50",
                         bootstrap=BootstrapConfig(resamples=500, seed=2))
    report, _ = run_analysis(fixture_csv_bytes(df), cfg, synthetic=True)
    # T013 F1: under drop_invalid the label conflict blocks paired
    # comparison only; single-model analysis proceeds with exclusions
    # recorded. The constant-prediction target stays visible with its
    # CONSTANT_INPUT status.
    assert report["status"] == "OK"
    assert report["validation"]["paired_comparison_blocked"] is True
    excluded_codes = [e["code"] for e in report["validation"]["excluded"]]
    assert "DUPLICATE_KEY" in excluded_codes
    assert "MISSING_VALUE" in excluded_codes
    agg = report["models"]["Model_A/seed_1"]["aggregate"]
    assert ("SYN_F03", "CONSTANT_INPUT") in [tuple(x) for x in agg["excluded_targets"]]

    # Paired method on the same data must refuse with LABEL_CONFLICT.
    paired_cfg = AnalysisConfig(missing_policy="drop_invalid", label_unit="pIC50", prediction_unit="pIC50",
                                bootstrap=BootstrapConfig(method="paired", resamples=500, seed=2))
    paired_report, _ = run_analysis(fixture_csv_bytes(df), paired_cfg, synthetic=True)
    assert paired_report["paired_bootstrap"]["status"] == "LABEL_CONFLICT"


def test_no_network_calls_in_source():
    """Privacy gate: product source must not reference network APIs."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parent.parent / "src" / "affinityrepro"
    banned = ("urllib", "requests.", "http.client", "socket.", "httpx", "aiohttp")
    offenders = []
    for path in src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            if token in text:
                offenders.append((str(path), token))
    assert offenders == []
