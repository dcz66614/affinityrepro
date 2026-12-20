"""AffinityRepro Streamlit UI (BOOK §5, §9.3).

Local single-user app: binds 127.0.0.1, usage stats off, no external
requests, imported data stays in process memory. Run with:

    python -m streamlit run src/affinityrepro/ui/app.py \
        --server.address 127.0.0.1 --browser.gatherUsageStats false
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from affinityrepro.report import run_analysis, run_scenarios, scenario_rows, write_report_bundle
from affinityrepro.schema import (
    BOOTSTRAP_METHODS,
    TRANSFORM_NAMES,
    AnalysisConfig,
    BootstrapConfig,
    TransformSpec,
)
from affinityrepro.synthetic import fixture_csv_bytes, make_balanced, make_paired_models, make_unbalanced
from affinityrepro.transforms import TRANSFORM_FORMULAS
from affinityrepro.ui.charts import (
    bootstrap_figure,
    forest_figure,
    n_contribution_figure,
    scatter_figure,
    scatter_small_multiples,
    scenario_figure,
)

_SAMPLES = {
    "Synthetic balanced (SYN-A)": make_balanced,
    "Synthetic unbalanced (SYN-B)": make_unbalanced,
    "Synthetic paired models (SYN-G)": make_paired_models,
}


def _transform_options(side: str) -> list[str]:
    """Transform names offered per side; the MW preset is prediction-only.

    Offering ``boltz2_mw_v1`` for labels crashed config construction with
    an unhandled ValueError (R1 F5), so label options exclude it.
    """
    names = sorted(TRANSFORM_NAMES)
    if side == "label":
        names = [n for n in names if n != "boltz2_mw_v1"]
    return names


def _bootstrap_status_lines(boot: dict) -> list[str]:
    """Human-readable bootstrap state lines, incl. unavailable/warned CIs.

    CLUSTER_CI_UNAVAILABLE, FEW_CLUSTERS_WARN and per-statistic CI
    statuses must render even when no replicate chart exists (R1 F4).
    """
    lines: list[str] = []
    status = boot.get("status")
    if status and status != "OK":
        lines.append(f"Bootstrap status: {status}")
    for warning in boot.get("warnings") or []:
        lines.append(f"Bootstrap warning: {warning}")
    for name, ci in (boot.get("cis") or {}).items():
        if ci.get("status") not in (None, "OK"):
            lines.append(f"{name}: {ci['status']}")
    return lines


def _per_target_warning_rows(agg: dict) -> list[dict]:
    """Per-target sample-size warning rows (LOW_N_STRONG/LOW_N_CAUTION)."""
    rows = []
    for t in agg.get("per_target") or []:
        codes = t["pearson_r"].get("warning_codes") or []
        if codes:
            rows.append({
                "target_id": t["target_id"],
                "n": t["n"],
                "pearson_status": t["pearson_r"]["status"],
                "warnings": ";".join(codes),
            })
    return rows


def _transform_controls(side: str) -> TransformSpec:
    options = _transform_options(side)
    name = st.sidebar.selectbox(
        f"{side} transform", options, index=options.index("identity"),
        key=f"{side}_transform_name",
    )
    st.sidebar.caption(f"Formula: {TRANSFORM_FORMULAS[name]}")
    params: tuple[tuple[str, float], ...] = ()
    if name == "affine":
        a = st.sidebar.number_input(f"{side} affine a", value=1.0, key=f"{side}_affine_a")
        b = st.sidebar.number_input(f"{side} affine b", value=0.0, key=f"{side}_affine_b")
        params = (("a", float(a)), ("b", float(b)))
    output_unit = st.sidebar.text_input(f"{side} output unit", value="UNKNOWN", key=f"{side}_output_unit")
    return TransformSpec(name=name, params=params, output_unit=output_unit or "UNKNOWN")


def _build_config() -> AnalysisConfig:
    st.sidebar.header("Protocol")
    target_col = st.sidebar.text_input("target column", value="target_id")
    pair_col = st.sidebar.text_input("pair column", value="pair_id")
    label_col = st.sidebar.text_input("label column", value="label")
    prediction_col = st.sidebar.text_input("prediction column", value="prediction")
    missing_policy = st.sidebar.selectbox("missing policy", ["strict", "drop_invalid"])
    label_transform = _transform_controls("label")
    mw_preset = st.sidebar.checkbox("Boltz-2 MW correction preset (prediction, default off)", value=False)
    if mw_preset:
        prediction_transform = TransformSpec(name="boltz2_mw_v1")
        st.sidebar.caption(f"Formula: {TRANSFORM_FORMULAS['boltz2_mw_v1']}")
    else:
        prediction_transform = _transform_controls("prediction")
    label_unit = st.sidebar.text_input("label input unit", value="UNKNOWN")
    prediction_unit = st.sidebar.text_input("prediction input unit", value="UNKNOWN")
    st.sidebar.header("Bootstrap")
    method = st.sidebar.selectbox("bootstrap method", sorted(BOOTSTRAP_METHODS),
                                  index=sorted(BOOTSTRAP_METHODS).index("target_stratified_pair"))
    resamples = st.sidebar.slider("resamples", min_value=500, max_value=5000, value=2000, step=100)
    seed = st.sidebar.number_input("seed", value=20261129, step=1)
    return AnalysisConfig(
        target_col=target_col, pair_col=pair_col, label_col=label_col,
        prediction_col=prediction_col,
        label_transform=label_transform, prediction_transform=prediction_transform,
        label_unit=label_unit or "UNKNOWN", prediction_unit=prediction_unit or "UNKNOWN",
        missing_policy=missing_policy,
        bootstrap=BootstrapConfig(method=method, resamples=int(resamples), seed=int(seed)),
    )


def main() -> None:
    st.set_page_config(page_title="AffinityRepro", layout="wide")
    st.title("AffinityRepro — affinity evaluation protocol sensitivity lab")
    st.caption(
        "Pooled, per-target, macro, n-weighted and Fisher-z statistics are distinct "
        "and labelled distinctly. Bootstrap intervals are conditional on the observed "
        "predictions and the stated resampling unit — not model re-inference repeats."
    )

    st.sidebar.header("Data")
    source = st.sidebar.radio("data source", ["Synthetic sample", "Upload CSV/TSV"])
    file_bytes: bytes | None = None
    synthetic = False
    if source == "Synthetic sample":
        sample_name = st.sidebar.selectbox("synthetic sample", list(_SAMPLES.keys()))
        df_sample, _spec = _SAMPLES[sample_name]()
        file_bytes = fixture_csv_bytes(df_sample)
        synthetic = True
    else:
        uploaded = st.sidebar.file_uploader("CSV/TSV with target_id, pair_id, label, prediction", type=["csv", "tsv", "txt"])
        if uploaded is not None:
            file_bytes = uploaded.getvalue()

    config = _build_config()

    if file_bytes is None:
        st.info("Upload a CSV/TSV file or pick a synthetic sample to begin.")
        return

    report, bootstraps = run_analysis(file_bytes, config, synthetic=synthetic)
    dataset = report["dataset"]
    st.markdown(
        f"**Status:** {report['status']} · **Input SHA-256:** `{dataset.get('sha256', '')[:16]}…` · "
        f"**Rows:** {dataset.get('rows_used', '')}/{dataset.get('rows_input', '')} used · "
        f"**Targets:** {dataset.get('target_count', '')} · **Config:** affinityrepro.config/v1"
    )

    validation = report["validation"]
    with st.expander("Validation and exclusions", expanded=report["status"] != "OK"):
        if validation.get("errors"):
            st.error(f"{len(validation['errors'])} validation error(s)")
            st.dataframe(validation["errors"])
        if validation.get("excluded"):
            st.warning(f"{len(validation['excluded'])} excluded row(s) under drop_invalid")
            st.dataframe(validation["excluded"])
        if report.get("transform_errors"):
            st.error("Transform domain violations")
            st.dataframe(report["transform_errors"])
        if report["status"] == "OK":
            st.success("Validation passed; no silent row dropping was performed.")
        st.json({"transform_log": report.get("transform_log", [])})

    for warning in report.get("warnings") or []:
        st.warning(f"Warning: {warning}")

    if report["status"] != "OK":
        # Fail-closed, but the validation report itself stays exportable,
        # including the HTML report with full error detail (R1 F9).
        st.header("Export")
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_report_bundle(report, tmp)
            for filename in ("summary.json", "reproducibility_manifest.json", "report.html"):
                data = Path(paths[filename]).read_bytes()
                st.download_button(f"Download {filename}", data=data, file_name=filename)
        st.stop()

    # Rebuild the transformed frame for scatter charts.
    from affinityrepro.ingest import load_table
    from affinityrepro.transforms import apply_transforms
    from affinityrepro.validate import validate_table

    validated = validate_table(load_table(file_bytes), config)
    transformed = apply_transforms(validated.clean_df, config)
    tdf = transformed.df

    for model_key, entry in report["models"].items():
        agg = entry["aggregate"]
        st.header(model_key)
        cols = st.columns(4)
        for col, name, label in (
            (cols[0], "pooled_pearson", "Pooled Pearson R (all pairs)"),
            (cols[1], "macro_r", "Macro target R (equal weight)"),
            (cols[2], "n_weighted_r", "N-weighted target R"),
            (cols[3], "fisher_z_r", "Fisher-z target R"),
        ):
            item = agg[name]
            value = item["value"]
            col.metric(label, "undefined" if value is None else f"{value:.4f}", help=f"status: {item['status']}")
        boot = entry.get("bootstrap")
        unit_label = f"label={transformed.label_output_unit}, prediction={transformed.prediction_output_unit}"
        st.plotly_chart(forest_figure(agg, boot, model_label=model_key, unit_label=unit_label), width="stretch")
        st.plotly_chart(n_contribution_figure(agg, model_label=model_key), width="stretch")

        model_id, _, run_id = model_key.partition("/")
        group = tdf[(tdf["model_id"] == model_id) & (tdf["run_id"] == run_id)]
        target_ids = [t["target_id"] for t in agg["per_target"]]
        chosen = st.selectbox(f"scatter target ({model_key})", target_ids, key=f"scatter_{model_key}")
        r_value = next((t["pearson_r"]["value"] for t in agg["per_target"] if t["target_id"] == chosen), None)
        st.plotly_chart(
            scatter_figure(group, chosen, model_label=model_key,
                           x_unit=transformed.prediction_output_unit,
                           y_unit=transformed.label_output_unit, r_value=r_value),
            width="stretch",
        )
        st.plotly_chart(
            scatter_small_multiples(group, agg, model_label=model_key,
                                    x_unit=transformed.prediction_output_unit,
                                    y_unit=transformed.label_output_unit),
            width="stretch",
        )

        warn_rows = _per_target_warning_rows(agg)
        if warn_rows:
            st.warning("Per-target sample-size warnings (LOW_N_STRONG / LOW_N_CAUTION):")
            st.dataframe(warn_rows)

        boot_result = bootstraps.get(model_key)
        if boot:
            # Render bootstrap state even when no replicates exist
            # (CLUSTER_CI_UNAVAILABLE): status, warnings and the CI table
            # are always shown; only the chart needs replicates (R1 F4).
            st.subheader(f"Bootstrap ({boot['method']})")
            for line in _bootstrap_status_lines(boot):
                st.warning(line)
            st.dataframe([
                {"statistic": k, "point": v["point"], "ci_low": v["ci_low"], "ci_high": v["ci_high"],
                 "status": v["status"], "valid_fraction": v["valid_fraction"]}
                for k, v in boot["cis"].items()
            ])
            if boot_result is not None and boot_result.replicates:
                stat = st.selectbox(f"bootstrap statistic ({model_key})",
                                    ["macro_r", "n_weighted_r", "pooled_pearson", "fisher_z_r"],
                                    key=f"bootstat_{model_key}")
                st.plotly_chart(
                    bootstrap_figure(boot_result.replicates[stat], boot["cis"][stat],
                                     statistic_label=stat, method=boot["method"],
                                     interpretation=boot["interpretation"]),
                    width="stretch",
                )

    if report.get("paired_bootstrap"):
        st.header("Paired model comparison (Delta R)")
        st.json(report["paired_bootstrap"]["paired_info"])
        st.dataframe([
            {"statistic": k, "delta": v["point"], "ci_low": v["ci_low"], "ci_high": v["ci_high"], "status": v["status"]}
            for k, v in report["paired_bootstrap"]["cis"].items()
        ])

    st.header("Scenario comparison")
    if "scenarios" not in st.session_state:
        st.session_state["scenarios"] = []
    scenario_name = st.text_input("scenario name", value=f"scenario_{len(st.session_state['scenarios']) + 1}")
    if st.button("Add current protocol as scenario"):
        st.session_state["scenarios"].append((scenario_name, config))
    scenario_rows_data = None
    if st.session_state["scenarios"]:
        _reports, scenario_rows_data = run_scenarios(file_bytes, st.session_state["scenarios"], synthetic=synthetic)
        st.dataframe(scenario_rows_data)
        st.plotly_chart(scenario_figure(scenario_rows_data), width="stretch")

    st.header("Export")
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_report_bundle(report, tmp, scenarios=scenario_rows_data, bootstraps=bootstraps)
        for filename in ("summary.json", "per_target_metrics.csv", "scenario_comparison.csv",
                         "reproducibility_manifest.json", "report.html"):
            data = Path(paths[filename]).read_bytes()
            st.download_button(f"Download {filename}", data=data, file_name=filename)

    with st.expander("Reproducibility manifest"):
        st.json(report["manifest"])


if __name__ == "__main__":
    main()
