"""Report/manifest tests (T009, BOOK §11)."""

import json

import pytest

from affinityrepro.manifest import result_fingerprint
from affinityrepro.report import run_analysis, run_scenarios, write_report_bundle
from affinityrepro.schema import AnalysisConfig, BootstrapConfig, TransformSpec
from affinityrepro.synthetic import fixture_csv_bytes, make_balanced, make_label_transform


def cfg(**kw):
    base = dict(label_unit="pIC50", prediction_unit="pIC50",
                bootstrap=BootstrapConfig(resamples=500, seed=11))
    base.update(kw)
    return AnalysisConfig(**base)


def test_run_analysis_ok_report_shape():
    df, _ = make_balanced()
    report, boots = run_analysis(fixture_csv_bytes(df), cfg(), synthetic=True)
    assert report["schema"] == "affinityrepro.report/v1"
    assert report["status"] == "OK"
    assert report["dataset"]["rows_used"] == 300
    assert report["dataset"]["target_count"] == 10
    entry = report["models"]["Model_A/seed_1"]
    assert entry["aggregate"]["macro_r"]["status"] == "OK"
    assert entry["bootstrap"]["method"] == "target_stratified_pair"
    assert entry["bootstrap"]["interpretation"] == "conditional_on_observed_targets"
    assert report["manifest"]["input_sha256"] == report["dataset"]["sha256"]
    assert report["manifest"]["bootstrap_seed"] == 11
    assert report["manifest"]["inference_metadata"]["model_name"] == "UNKNOWN"
    assert "Model_A/seed_1" in boots
    json.dumps(report)


def test_run_analysis_invalid_input_fail_closed():
    report, boots = run_analysis(b"target_id,pair_id,label\nT1,P1,1.0\n", cfg())
    assert report["status"] == "INPUT_INVALID"
    assert report["models"] == {}
    assert boots == {}
    assert report["validation"]["errors"][0]["code"] == "MISSING_COLUMN"


def test_run_analysis_empty_input():
    report, _ = run_analysis(b"", cfg())
    assert report["status"] == "INPUT_INVALID"


def test_run_analysis_transform_invalid():
    df, _ = make_label_transform()
    bad = df.copy()
    bad.loc[bad.index[0], "label"] = -5.0
    report, _ = run_analysis(fixture_csv_bytes(bad),
                             cfg(label_transform=TransformSpec(name="log10"), label_unit="uM"),
                             synthetic=True)
    assert report["status"] == "TRANSFORM_INVALID"
    assert report["transform_errors"][0]["code"] == "LOG_NON_POSITIVE"


def test_rerun_byte_identical_fingerprint():
    df, _ = make_balanced()
    data = fixture_csv_bytes(df)
    r1, _ = run_analysis(data, cfg(), synthetic=True)
    r2, _ = run_analysis(data, cfg(), synthetic=True)
    assert r1["result_fingerprint"] == r2["result_fingerprint"]
    assert result_fingerprint(r1) == r1["result_fingerprint"]
    # Excluding generated_at, canonical summaries are identical.
    m1 = dict(r1["manifest"]); m2 = dict(r2["manifest"])
    m1.pop("generated_at"); m2.pop("generated_at")
    assert m1 == m2


def test_scenario_comparison_deltas():
    df, _ = make_label_transform()
    data = fixture_csv_bytes(df)
    # SYN-D: label = IC50 (uM), prediction = log10(IC50 uM) + noise.
    # loglog: corr(log10(IC50), log10(IC50)+eps).
    loglog = cfg(label_transform=TransformSpec(name="log10"), label_unit="uM", prediction_unit="log10[uM]")
    # Both sides to pIC50 (negate + shift both): correlation unchanged.
    both_pic50 = cfg(
        label_transform=TransformSpec(name="pIC50_from_uM"),
        prediction_transform=TransformSpec(name="affine", params=(("a", -1.0), ("b", 6.0)), output_unit="pIC50"),
        label_unit="uM", prediction_unit="log10[uM]",
    )
    # One-sided flip (label only): correlation sign reverses.
    one_sided = cfg(label_transform=TransformSpec(name="pIC50_from_uM"),
                    label_unit="uM", prediction_unit="log10[uM]")
    _reports, rows = run_scenarios(
        data, [("loglog", loglog), ("both_pic50", both_pic50), ("one_sided", one_sided)], synthetic=True)
    macro_rows = [r for r in rows if r["aggregation"] == "macro_r"]
    assert macro_rows[0]["delta_vs_baseline"] == pytest.approx(0.0)
    assert macro_rows[1]["value"] == pytest.approx(macro_rows[0]["value"], abs=1e-9)
    assert macro_rows[1]["delta_vs_baseline"] == pytest.approx(0.0, abs=1e-9)
    assert macro_rows[2]["value"] == pytest.approx(-macro_rows[0]["value"], abs=1e-9)
    assert macro_rows[2]["delta_vs_baseline"] == pytest.approx(-2 * macro_rows[0]["value"], abs=1e-9)


def test_write_report_bundle(tmp_path):
    df, _ = make_balanced()
    report, boots = run_analysis(fixture_csv_bytes(df), cfg(), synthetic=True)
    paths = write_report_bundle(report, tmp_path, bootstraps=boots)
    for name in ("summary.json", "per_target_metrics.csv", "scenario_comparison.csv",
                 "reproducibility_manifest.json", "report.html"):
        assert (tmp_path / name).exists(), name
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["result_fingerprint"] == report["result_fingerprint"]
    html = (tmp_path / "report.html").read_text()
    assert "Macro target mean" in html
    assert "per-target" in html
    # Offline: no external resource loads. Inline Plotly JS may contain
    # URL strings inside <script> code, but nothing is fetched; check
    # the markup outside script blocks.
    import re

    markup = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    assert 'src="http' not in markup and "src='http" not in markup
    assert 'href="http' not in markup and "href='http" not in markup
    assert "<script" in html  # plotly inlined, not CDN-linked
    csv_text = (tmp_path / "per_target_metrics.csv").read_text()
    assert "SYN_T01" in csv_text
    manifest = json.loads((tmp_path / "reproducibility_manifest.json").read_text())
    assert manifest["software_versions"]["python"]
    assert manifest["target_n"]["SYN_T01"] == 30


def test_paired_report():
    from affinityrepro.synthetic import make_paired_models

    df, _ = make_paired_models()
    report, boots = run_analysis(
        fixture_csv_bytes(df),
        cfg(bootstrap=BootstrapConfig(method="paired", resamples=500, seed=3)),
        synthetic=True,
    )
    assert report["status"] == "OK"
    assert report["paired_bootstrap"]["paired_info"]["common_pairs"] == 240
    assert "paired" in boots


# --- R1 F6 regression: post-transform counts under drop_invalid ---

def test_drop_invalid_counts_reflect_transform_exclusions():
    df, _ = make_label_transform()
    bad = df.copy()
    bad.loc[bad.index[0], "label"] = -5.0  # log-domain violation
    report, _ = run_analysis(
        fixture_csv_bytes(bad),
        cfg(label_transform=TransformSpec(name="log10"), label_unit="uM",
            missing_policy="drop_invalid"),
        synthetic=True,
    )
    assert report["status"] == "OK"
    n_input = report["dataset"]["rows_input"]
    assert report["dataset"]["rows_used"] == n_input - 1
    assert report["dataset"]["rows_excluded"] >= 1
    assert len(report["transform_excluded"]) == 1
    manifest = report["manifest"]
    assert manifest["rows_used"] == n_input - 1
    assert manifest["rows_excluded"] == report["dataset"]["rows_excluded"]
    assert sum(manifest["target_n"].values()) == n_input - 1


# --- R1 F9 regression: HTML report carries error detail ---

def test_html_report_renders_validation_errors():
    from affinityrepro.report import build_html_report

    report, _ = run_analysis(b"target_id,pair_id,label\nT1,P1,1.0\n", cfg())
    assert report["status"] == "INPUT_INVALID"
    html = build_html_report(report)
    assert "Validation errors" in html
    assert "MISSING_COLUMN" in html


def test_html_report_renders_transform_errors():
    from affinityrepro.report import build_html_report

    df, _ = make_label_transform()
    bad = df.copy()
    bad.loc[bad.index[0], "label"] = -5.0
    report, _ = run_analysis(
        fixture_csv_bytes(bad),
        cfg(label_transform=TransformSpec(name="log10"), label_unit="uM"),
        synthetic=True,
    )
    assert report["status"] == "TRANSFORM_INVALID"
    html = build_html_report(report)
    assert "Transform errors" in html
    assert "LOG_NON_POSITIVE" in html


# --- T013 F3 regression: HTML forest unit label uses output units ---

def test_html_forest_unit_label_uses_output_units():
    from affinityrepro.report import build_html_report

    df, _ = make_label_transform()
    report, boots = run_analysis(
        fixture_csv_bytes(df),
        cfg(label_transform=TransformSpec(name="pIC50_from_uM"),
            prediction_transform=TransformSpec(name="affine", params=(("a", -1.0), ("b", 6.0)),
                                               output_unit="pIC50"),
            label_unit="uM", prediction_unit="log10[uM]"),
        synthetic=True,
    )
    assert report["status"] == "OK"
    html = build_html_report(report, bootstraps=boots)
    assert "label=pIC50" in html
    assert "prediction=pIC50" in html
