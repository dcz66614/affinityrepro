# REVIEW_PACK_03.md — P057 AffinityRepro source review pack

Byte-verbatim first-party source. Each file is wrapped in START/END markers with its SHA-256.

=== START FILE: src/affinityrepro/ui/__init__.py (sha256 47aff8008cee6c5eec48d05a31d4e01d8a00755d235fd165383ef05f0b766d3f) ===
"""Streamlit UI package (local-only, no telemetry)."""
=== END FILE: src/affinityrepro/ui/__init__.py ===

=== START FILE: src/affinityrepro/ui/app.py (sha256 7db4581647eaed6d01c3d0ee79d5878eb363dacac0bbef22ce7a2a3157788124) ===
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
=== END FILE: src/affinityrepro/ui/app.py ===

=== START FILE: src/affinityrepro/ui/charts.py (sha256 71819be1cc6b5956bcda62286975981818606d07c73f84398276873bc5b9af4a) ===
"""Plotly charts (BOOK §5.3, PLAN T011).

Every chart title names the aggregation method, model, units and —
where relevant — the bootstrap resampling unit. No chart uses a bare
"Pearson R" title. Charts consume report dicts; they never recompute
statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def forest_figure(aggregate: dict, bootstrap: dict | None, *, model_label: str, unit_label: str) -> go.Figure:
    """Per-target forest plot: r, n, bootstrap CI, macro/n-weighted lines."""
    per_target = sorted(aggregate["per_target"], key=lambda t: t["n"], reverse=True)
    per_ci = (bootstrap or {}).get("per_target_ci") or {}
    method = (bootstrap or {}).get("method", "no bootstrap")
    targets, rs, err_lo, err_hi, colors, labels = [], [], [], [], [], []
    undefined_targets, undefined_labels = [], []
    for t in per_target:
        r = t["pearson_r"]["value"]
        if r is None:
            # Undefined targets stay visible with their status (BOOK §5.3).
            undefined_targets.append(t["target_id"])
            undefined_labels.append(f"n={t['n']}, {t['pearson_r']['status']}")
            continue
        ci = per_ci.get(t["target_id"]) or {}
        targets.append(t["target_id"])
        rs.append(r)
        if ci.get("ci_low") is not None and ci.get("ci_high") is not None:
            err_lo.append(r - ci["ci_low"])
            err_hi.append(ci["ci_high"] - r)
        else:
            err_lo.append(0.0)
            err_hi.append(0.0)
        colors.append("#c0392b" if "LOW_N_STRONG" in t["pearson_r"]["warning_codes"] else "#2471a3")
        labels.append(f"n={t['n']}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rs, y=targets, mode="markers+text", text=labels, textposition="middle right",
        marker={"color": colors, "size": 9},
        error_x={"type": "data", "symmetric": False, "array": err_hi, "arrayminus": err_lo},
        name="per-target Pearson R",
    ))
    if undefined_targets:
        fig.add_trace(go.Scatter(
            x=[0.0] * len(undefined_targets), y=undefined_targets, mode="markers+text",
            text=undefined_labels, textposition="middle right",
            marker={"color": "#7f8c8d", "size": 9, "symbol": "x"},
            name="undefined (status shown)",
        ))
    macro = aggregate["macro_r"]["value"]
    n_weighted = aggregate["n_weighted_r"]["value"]
    if macro is not None:
        fig.add_vline(x=macro, line_dash="dash", annotation_text=f"macro mean {macro:.3f}")
    if n_weighted is not None:
        fig.add_vline(x=n_weighted, line_dash="dot", annotation_text=f"n-weighted mean {n_weighted:.3f}")
    fig.update_layout(
        title=(f"Per-target Pearson R forest plot — {model_label} "
               f"(aggregation: per-target; CI: {method}; units: {unit_label})"),
        xaxis_title="Pearson R (per-target)",
        yaxis_title="target_id",
        xaxis={"range": [-1.05, 1.05]},
    )
    return fig


def scatter_figure(df_group: pd.DataFrame, target_id: str, *, model_label: str,
                   x_unit: str, y_unit: str, r_value: float | None) -> go.Figure:
    """Single-target scatter (never pooled across targets)."""
    group = df_group[df_group["target_id"] == target_id]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=group["prediction_t"], y=group["label_t"], mode="markers",
        marker={"size": 7}, name=f"{target_id} pairs",
        text=group["pair_id"],
    ))
    if len(group) >= 2:
        x = group["prediction_t"].to_numpy(dtype=float)
        y = group["label_t"].to_numpy(dtype=float)
        if np.std(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            xs = np.array([x.min(), x.max()])
            fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines",
                                     name="per-target OLS fit"))
    r_text = f"{r_value:.3f}" if r_value is not None else "undefined"
    fig.update_layout(
        title=(f"Target scatter — {model_label}, target {target_id}, n={len(group)}, "
               f"per-target Pearson R={r_text} (aggregation: per-target)"),
        xaxis_title=f"prediction ({x_unit})",
        yaxis_title=f"label ({y_unit})",
    )
    return fig


def scatter_small_multiples(df_group: pd.DataFrame, aggregate: dict, *, model_label: str,
                            x_unit: str, y_unit: str, max_targets: int = 12) -> go.Figure:
    """Small-multiple scatters for up to ``max_targets`` largest targets."""
    per_target = sorted(aggregate["per_target"], key=lambda t: t["n"], reverse=True)[:max_targets]
    cols = 3
    rows = int(np.ceil(len(per_target) / cols)) or 1
    titles = [f"{t['target_id']} (n={t['n']})" for t in per_target]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles)
    for i, t in enumerate(per_target):
        group = df_group[df_group["target_id"] == t["target_id"]]
        fig.add_trace(
            go.Scatter(x=group["prediction_t"], y=group["label_t"], mode="markers",
                       marker={"size": 5}, showlegend=False),
            row=i // cols + 1, col=i % cols + 1,
        )
    fig.update_layout(
        title=(f"Per-target scatter small multiples — {model_label} "
               f"(aggregation: per-target; x: prediction {x_unit}, y: label {y_unit})"),
        height=320 * rows,
    )
    return fig


def bootstrap_figure(replicates: np.ndarray, ci: dict, *, statistic_label: str,
                     method: str, interpretation: str) -> go.Figure:
    """Bootstrap distribution with CI and point estimate."""
    valid = replicates[~np.isnan(replicates)]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=valid, nbinsx=40, name="bootstrap replicates"))
    if ci.get("ci_low") is not None:
        fig.add_vline(x=ci["ci_low"], line_dash="dash", annotation_text=f"CI low {ci['ci_low']:.3f}")
        fig.add_vline(x=ci["ci_high"], line_dash="dash", annotation_text=f"CI high {ci['ci_high']:.3f}")
    if ci.get("point") is not None:
        fig.add_vline(x=ci["point"], annotation_text=f"point {ci['point']:.3f}")
    fig.update_layout(
        title=(f"Bootstrap distribution — {statistic_label} "
               f"(method: {method}; resamples={ci.get('resamples')}, seed={ci.get('seed')}; "
               f"interpretation: {interpretation}; valid fraction={ci.get('valid_fraction', 0):.3f})"),
        xaxis_title=statistic_label,
        yaxis_title="replicates",
    )
    return fig


def scenario_figure(rows: list[dict]) -> go.Figure:
    """Scenario x aggregation heatmap of delta vs baseline."""
    scenarios = []
    for row in rows:
        if row["scenario"] not in scenarios:
            scenarios.append(row["scenario"])
    aggregations = ["pooled_pearson", "macro_r", "n_weighted_r", "fisher_z_r"]
    labels = {"pooled_pearson": "pooled", "macro_r": "macro", "n_weighted_r": "n-weighted", "fisher_z_r": "Fisher-z"}
    models = sorted({row["model"] for row in rows})
    z, text = [], []
    y_labels = []
    for model in models:
        for agg in aggregations:
            y_labels.append(f"{model} · {labels[agg]}")
            z_row, t_row = [], []
            for scenario in scenarios:
                match = [r for r in rows if r["scenario"] == scenario and r["model"] == model and r["aggregation"] == agg]
                row = match[0] if match else {"value": None, "delta_vs_baseline": None}
                delta = row["delta_vs_baseline"]
                z_row.append(delta if delta is not None else np.nan)
                value = row["value"]
                t_row.append("" if value is None else f"{value:.3f} ({delta:+.3f})" if delta is not None else f"{value:.3f}")
            z.append(z_row)
            text.append(t_row)
    fig = go.Figure(data=go.Heatmap(
        z=z, x=scenarios, y=y_labels, text=text, texttemplate="%{text}",
        colorscale="RdBu", zmid=0,
    ))
    fig.update_layout(
        title="Scenario sensitivity matrix — value (delta vs baseline) by aggregation "
              "(pooled / macro / n-weighted / Fisher-z)",
        xaxis_title="scenario (transform protocol)",
        yaxis_title="model · aggregation",
    )
    return fig


def n_contribution_figure(aggregate: dict, *, model_label: str) -> go.Figure:
    """Target sample-size share and n-weighted weights."""
    per_target = sorted(aggregate["per_target"], key=lambda t: t["n"], reverse=True)
    total = sum(t["n"] for t in per_target) or 1
    weights = dict(aggregate["n_weighted_r"].get("weights") or [])
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[t["target_id"] for t in per_target],
        y=[t["n"] / total for t in per_target],
        text=[f"n={t['n']}, w={weights.get(t['target_id'], 0):.3f}" for t in per_target],
        textposition="outside",
        name="n share",
    ))
    fig.update_layout(
        title=f"Target sample-size contribution — {model_label} (weights: n-weighted aggregation)",
        xaxis_title="target_id",
        yaxis_title="share of pairs (n-weighted weight)",
    )
    return fig
=== END FILE: src/affinityrepro/ui/charts.py ===

=== START FILE: scripts/verify_release.py (sha256 9bcde9fa314c9d447a5e0bf91fbf04724e81c0e4c9e3b3d6feccbe4a6e221ca5) ===
"""Release verification gate for P057 AffinityRepro.

Checks (fail-closed; any failure exits non-zero):
1. SOURCE_MANIFEST.csv rows match disk files (path, bytes, SHA-256).
2. The release ZIP contains exactly the manifest files, byte-identical.
3. Deterministic rebuild: rebuilding the ZIP from disk reproduces the
   release ZIP bytes exactly.
4. Tamper control: a one-byte change in a scratch copy is detected.
5. Spec-literal assertions: frozen BOOK literals (schema IDs, MW
   constants, status codes, limits, bootstrap bounds, thresholds,
   interpretation strings) must be present in the sources.
6. No network APIs in product source; sample_data is synthetic-only.

Usage: python scripts/verify_release.py [--root DIR] [--zip PATH]
Defaults: root = repo root, zip = release/P057-affinityrepro-1.0.0-rc2.zip
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ZIP_DATE = (1980, 1, 1, 0, 0, 0)

SPEC_LITERALS = {
    "src/affinityrepro/schema.py": [
        "affinityrepro.input/v1", "affinityrepro.config/v1", "affinityrepro.report/v1",
        "MAX_ROWS = 50000", "MAX_TARGETS = 200", "MAX_MODEL_RUNS = 5",
        "UNDEFINED_BOUNDARY", "CI_UNRELIABLE", "CLUSTER_CI_UNAVAILABLE",
        "LOW_N_STRONG", "LOW_N_CAUTION", "FEW_CLUSTERS_WARN", "CONDITIONAL_ON_TARGETS",
        "500 <= int(self.resamples) <= 5000",
    ],
    "src/affinityrepro/transforms.py": [
        "1.03525938", "-0.59992683", "2.83288489", "LOG_NON_POSITIVE",
        "6.0 - np.log10", "9.0 - np.log10",
    ],
    "src/affinityrepro/bootstrap.py": [
        "conditional_on_observed_targets", "target_population_exploratory",
        "paired_conditional_on_observed_targets", "_MAX_INVALID_FRACTION = 0.10",
        "T < 5", "T < 10",
    ],
    "src/affinityrepro/synthetic.py": [
        "BASE_SEED = 20261129", "COVERAGE_RHO = 0.55",
    ],
    "src/affinityrepro/validate.py": [
        "DUPLICATE_KEY", "LABEL_CONFLICT", "TOO_MANY_ROWS",
    ],
}

BANNED_NETWORK_TOKENS = ("urllib", "requests.", "http.client", "socket.", "httpx", "aiohttp")

# Import roots that must never appear in product source, in either
# ``import x`` or ``from x import ...`` form (the token scan alone
# missed from-imports such as ``from requests import get``; R1 F10).
BANNED_IMPORT_ROOTS = {
    "aiohttp", "ftplib", "http", "httpx", "requests", "smtplib",
    "socket", "telnetlib", "urllib",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_zip_bytes(root: Path, rel_paths: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in sorted(rel_paths):
            info = zipfile.ZipInfo(rel, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, (root / rel).read_bytes())
    return buf.getvalue()


def load_manifest(root: Path) -> list[dict]:
    manifest = root / "SOURCE_MANIFEST.csv"
    with manifest.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_manifest_vs_disk(root: Path, rows: list[dict]) -> list[str]:
    errors = []
    for row in rows:
        path = root / row["path"]
        if not path.exists():
            errors.append(f"manifest file missing on disk: {row['path']}")
            continue
        data = path.read_bytes()
        if len(data) != int(row["bytes"]):
            errors.append(f"size mismatch: {row['path']}")
        if sha256_bytes(data) != row["sha256"]:
            errors.append(f"sha256 mismatch: {row['path']}")
    return errors


def check_zip(root: Path, zip_path: Path, rows: list[dict]) -> list[str]:
    errors = []
    if not zip_path.exists():
        return [f"release zip missing: {zip_path}"]
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
        expected = sorted(row["path"] for row in rows)
        if names != expected:
            errors.append("zip entry list != manifest paths")
        by_path = {row["path"]: row for row in rows}
        for name in names:
            data = zf.read(name)
            if name in by_path and sha256_bytes(data) != by_path[name]["sha256"]:
                errors.append(f"zip content sha256 mismatch: {name}")
    rebuilt = build_zip_bytes(root, [row["path"] for row in rows])
    if rebuilt != zip_path.read_bytes():
        errors.append("deterministic rebuild != release zip bytes")
    return errors


def check_tamper_control(root: Path, rows: list[dict]) -> list[str]:
    """Flip one byte in a scratch copy; the manifest check must fail."""
    if not rows:
        return ["tamper control: empty manifest"]
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for row in rows:
            dest = scratch / row["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / row["path"], dest)
        victim = scratch / rows[0]["path"]
        data = bytearray(victim.read_bytes())
        data[0] ^= 0xFF
        victim.write_bytes(bytes(data))
        errors = check_manifest_vs_disk(scratch, rows)
        if not errors:
            return ["tamper control FAILED: one-byte change was not detected"]
    return []


def check_spec_literals(root: Path) -> list[str]:
    errors = []
    for rel, literals in SPEC_LITERALS.items():
        path = root / rel
        if not path.exists():
            errors.append(f"spec-literal file missing: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        for literal in literals:
            if literal not in text:
                errors.append(f"spec literal missing in {rel}: {literal!r}")
    return errors


def check_no_network(root: Path) -> list[str]:
    errors = []
    for path in sorted((root / "src" / "affinityrepro").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in BANNED_NETWORK_TOKENS:
            if token in text:
                errors.append(f"network token {token!r} in {path.relative_to(root)}")
        # AST import scan: catches ``from requests import get`` and
        # ``import urllib.request`` alike, which substring tokens miss.
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            errors.append(f"unparsable source {path.relative_to(root)}: {exc}")
            continue
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    modules = [node.module]
            for module in modules:
                root_name = module.split(".")[0]
                if root_name in BANNED_IMPORT_ROOTS:
                    errors.append(
                        f"network import {module!r} in {path.relative_to(root)}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--zip", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    zip_path = Path(args.zip) if args.zip else root / "release" / "P057-affinityrepro-1.0.0-rc2.zip"

    rows = load_manifest(root)
    checks = [
        ("manifest_vs_disk", check_manifest_vs_disk(root, rows)),
        ("zip_contents_and_rebuild", check_zip(root, zip_path, rows)),
        ("tamper_control", check_tamper_control(root, rows)),
        ("spec_literals", check_spec_literals(root)),
        ("no_network", check_no_network(root)),
    ]
    failed = False
    for name, errors in checks:
        if errors:
            failed = True
            print(f"FAIL {name}")
            for e in errors:
                print(f"  - {e}")
        else:
            print(f"PASS {name}")
    print("VERIFY_RELEASE: FAIL" if failed else "VERIFY_RELEASE: PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
=== END FILE: scripts/verify_release.py ===

=== START FILE: scripts/build_release.py (sha256 a1ec2d6e22c379c0378f0ca277735f13d55c3f5c83b39cfd2fdd2b7aa8356aab) ===
"""Build P057 AffinityRepro RC2 release artifacts deterministically.

Outputs:
- THIRD_PARTY_NOTICES.md (dependency license audit from requirements.lock)
- release/SBOM.cdx.json (CycloneDX-style component inventory)
- evidence/review/REVIEW_INDEX.md + REVIEW_PACK_*.md (byte-verbatim source)
- SOURCE_MANIFEST.csv (path, bytes, sha256 for every ZIP entry)
- release/P057-affinityrepro-1.0.0-rc2.zip (deterministic ZIP)
- SHA256SUMS.txt (ZIP, manifest, SBOM)

The ZIP scope is the source release: product source, tests, scripts, docs,
sample data, and compact evidence (handoffs, logs, review packs). Generated
HTML screenshot snapshots stay in evidence/screenshots/ and the Drive
evidence archive; they are not duplicated into the source ZIP.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = ROOT / "release"
ZIP_NAME = "P057-affinityrepro-1.0.0-rc2.zip"
ZIP_PATH = RELEASE_DIR / ZIP_NAME
MANIFEST_PATH = ROOT / "SOURCE_MANIFEST.csv"
SUMS_PATH = ROOT / "SHA256SUMS.txt"
SBOM_PATH = RELEASE_DIR / "SBOM.cdx.json"
NOTICES_PATH = ROOT / "THIRD_PARTY_NOTICES.md"
ZIP_DATE = (1980, 1, 1, 0, 0, 0)

DIRECT_RUNTIME = {"numpy", "pandas", "scipy", "streamlit", "plotly"}
TEST_ONLY = {"pytest"}

LICENSE_OVERRIDES = {
    # SciPy's distribution metadata carries the full BSD text plus bundled
    # component notices; the SciPy project license is BSD-3-Clause.
    "scipy": "BSD-3-Clause",
}

# SPDX identifiers accepted as SBOM license "id" values; anything else is
# emitted as a license "name" (CycloneDX allows both, but "id" must be a
# valid SPDX identifier).
SPDX_IDS = {
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0",
    "MIT", "MIT-CMU", "MPL-2.0", "PSF-2.0", "Zlib",
}

# Trove "License :: ..." classifiers mapped to SPDX identifiers. The
# locked set's BSD-classifier packages (itsdangerous, Jinja2 — Pallets
# projects) ship BSD-3-Clause LICENSE files.
CLASSIFIER_LICENSES = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
}

# Free-text License field values normalized to SPDX identifiers.
LICENSE_TEXT_NORMALIZED = {
    "Apache License 2.0": "Apache-2.0",
    "Apache Software License": "Apache-2.0",
    "MIT License": "MIT",
    "BSD License": "BSD-3-Clause",
}

REVIEW_REQUIREMENTS = {
    "pyproject.toml": "BOOK §9.2 packaging",
    "src/affinityrepro/__init__.py": "BOOK §10 package API",
    "src/affinityrepro/schema.py": "BOOK §6/§10 contracts",
    "src/affinityrepro/ingest.py": "BOOK §6/§10.2 load_table",
    "src/affinityrepro/validate.py": "BOOK §6.1/§6.2 validation",
    "src/affinityrepro/transforms.py": "BOOK §7.4 transforms",
    "src/affinityrepro/metrics.py": "BOOK §7.1/§7.3 metrics",
    "src/affinityrepro/aggregation.py": "BOOK §7.2 aggregation",
    "src/affinityrepro/bootstrap.py": "BOOK §8 bootstrap",
    "src/affinityrepro/synthetic.py": "BOOK §11.1 synthetic fixtures",
    "src/affinityrepro/manifest.py": "BOOK §7.5/§11.3 manifest",
    "src/affinityrepro/report.py": "BOOK §11 report/export",
    "src/affinityrepro/ui/__init__.py": "BOOK §5 UI",
    "src/affinityrepro/ui/app.py": "BOOK §5/§9.3 Streamlit UI",
    "src/affinityrepro/ui/charts.py": "BOOK §5.3 charts",
    "scripts/verify_release.py": "PLAN §12 release gate",
    "scripts/build_release.py": "PLAN T014 release packaging",
}

REVIEW_PACKS = {
    "REVIEW_PACK_01.md": [
        "pyproject.toml",
        "src/affinityrepro/__init__.py",
        "src/affinityrepro/schema.py",
        "src/affinityrepro/ingest.py",
        "src/affinityrepro/validate.py",
        "src/affinityrepro/transforms.py",
        "src/affinityrepro/metrics.py",
        "src/affinityrepro/aggregation.py",
    ],
    "REVIEW_PACK_02.md": [
        "src/affinityrepro/bootstrap.py",
        "src/affinityrepro/synthetic.py",
        "src/affinityrepro/manifest.py",
        "src/affinityrepro/report.py",
    ],
    "REVIEW_PACK_03.md": [
        "src/affinityrepro/ui/__init__.py",
        "src/affinityrepro/ui/app.py",
        "src/affinityrepro/ui/charts.py",
        "scripts/verify_release.py",
        "scripts/build_release.py",
    ],
    "REVIEW_PACK_04.md": sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("*.py")
    ),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def parse_lock() -> list[tuple[str, str]]:
    packages: list[tuple[str, str]] = []
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==", 1)
        packages.append((name, version))
    return packages


def license_for_package(name: str) -> str:
    key = name.lower()
    if key in LICENSE_OVERRIDES:
        return LICENSE_OVERRIDES[key]
    try:
        metadata = importlib.metadata.metadata(name)
    except importlib.metadata.PackageNotFoundError:
        return "UNKNOWN"
    expression = metadata.get("License-Expression")
    if expression:
        return " ".join(expression.split())
    # Classifier metadata carries the license for packages whose License
    # field is empty (itsdangerous, Jinja2) — read it before giving up.
    for classifier in metadata.get_all("Classifier") or []:
        if classifier in CLASSIFIER_LICENSES:
            return CLASSIFIER_LICENSES[classifier]
    license_text = metadata.get("License") or ""
    compact = " ".join(license_text.split())
    if not compact:
        return "UNKNOWN"
    if compact in LICENSE_TEXT_NORMALIZED:
        return LICENSE_TEXT_NORMALIZED[compact]
    if len(compact) <= 120:
        return compact
    if "Apache License" in compact:
        return "Apache-2.0"
    if "MIT License" in compact:
        return "MIT"
    if "BSD" in compact:
        return "BSD-3-Clause"
    return "UNKNOWN"


def package_role(name: str) -> str:
    key = name.lower()
    if key in DIRECT_RUNTIME:
        return "direct runtime"
    if key in TEST_ONLY:
        return "test"
    return "transitive (via requirements.lock)"


def write_notices(packages: list[tuple[str, str]]) -> None:
    lines = [
        "# Third-party notices",
        "",
        "AffinityRepro itself is MIT-licensed (see `LICENSE`). The source",
        "release does not vendor third-party code. Runtime and test",
        "dependencies are installed from `requirements.lock`; their licenses",
        "remain with their respective projects. Generated HTML reports inline",
        "Plotly JavaScript from the installed `plotly` package at report",
        "generation time (Plotly is MIT-licensed). Streamlit static assets are",
        "served from the installed `streamlit` package and are not copied into",
        "the source ZIP.",
        "",
        "License values below were audited from installed distribution metadata",
        "for the exact versions pinned in `requirements.lock`. SciPy is listed",
        "as BSD-3-Clause; its binary distribution also carries bundled-component",
        "notices (for example OpenBLAS/LAPACK) in the installed SciPy package.",
        "",
        "| Package | Version | License | Role |",
        "|---|---:|---|---|",
    ]
    for name, version in packages:
        lines.append(f"| {name} | {version} | {license_for_package(name)} | {package_role(name)} |")
    lines.append("")
    NOTICES_PATH.write_text("\n".join(lines), encoding="utf-8")


def license_entry(license_value: str) -> dict[str, object] | None:
    """CycloneDX license entry with a valid SPDX id, or None if UNKNOWN.

    Expressions are kept only when every token is a known SPDX id;
    single values that are not SPDX ids are emitted as license names
    rather than invalid ids.
    """
    if license_value == "UNKNOWN":
        return None
    if " AND " in license_value or " OR " in license_value:
        tokens = [t.strip("()") for t in license_value.replace("(", " ").replace(")", " ").split()
                  if t not in {"AND", "OR", "WITH"}]
        if tokens and all(t in SPDX_IDS for t in tokens):
            return {"expression": license_value}
        return {"license": {"name": license_value}}
    if license_value in SPDX_IDS:
        return {"license": {"id": license_value}}
    return {"license": {"name": license_value}}


def write_sbom(packages: list[tuple[str, str]]) -> None:
    components = []
    for name, version in packages:
        license_value = license_for_package(name)
        component: dict[str, object] = {
            "type": "library",
            "name": name,
            "version": version,
            "purl": f"pkg:pypi/{name.lower()}@{version}",
            "properties": [{"name": "affinityrepro:role", "value": package_role(name)}],
        }
        entry = license_entry(license_value)
        if entry is not None:
            component["licenses"] = [entry]
        components.append(component)
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "affinityrepro",
                "version": "1.0.0rc2",
                "licenses": [{"license": {"id": "MIT"}}],
            },
            "tools": [{"vendor": "P057", "name": "build_release.py", "version": "1.0.0"}],
        },
        "components": components,
    }
    SBOM_PATH.parent.mkdir(parents=True, exist_ok=True)
    SBOM_PATH.write_text(json.dumps(sbom, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_review_packs() -> list[tuple[str, int, str, str, str]]:
    out_dir = ROOT / "evidence" / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, int, str, str, str]] = []
    for pack, files in REVIEW_PACKS.items():
        chunks = [
            f"# {pack} — P057 AffinityRepro source review pack\n\n"
            "Byte-verbatim first-party source. Each file is wrapped in "
            "START/END markers with its SHA-256.\n"
        ]
        for rel in files:
            data = (ROOT / rel).read_bytes()
            digest = sha256_bytes(data)
            text = data.decode("utf-8")
            line_count = text.count("\n") + (0 if text.endswith("\n") else 1)
            requirement = REVIEW_REQUIREMENTS.get(rel, "tests (PLAN §7)")
            rows.append((rel, line_count, digest, requirement, pack))
            chunks.append(f"\n=== START FILE: {rel} (sha256 {digest}) ===\n")
            chunks.append(text if text.endswith("\n") else text + "\n")
            chunks.append(f"=== END FILE: {rel} ===\n")
        (out_dir / pack).write_text("".join(chunks), encoding="utf-8")

    index = [
        "# P057 AffinityRepro — REVIEW_INDEX",
        "",
        f"Coverage: {len(rows)} first-party files in {len(REVIEW_PACKS)} packs. "
        "Reviewer: read every file; check formulas against PROJECT_BOOK §7/§8, "
        "fail-closed states, privacy (no network/telemetry), UI labelling, and "
        "packaging. Report findings as P0/P1/P2/P3 with file:line evidence. "
        "P0/P1 must be zero to pass final review.",
        "",
        "| File | Lines | SHA-256 | Requirement | Pack | Included |",
        "|---|---:|---|---|---|---|",
    ]
    for rel, line_count, digest, requirement, pack in rows:
        index.append(f"| {rel} | {line_count} | {digest} | {requirement} | {pack} | included |")
    index.append(
        "\nTest evidence: evidence/test_logs/coverage_summary.json, "
        "evidence/test_logs/performance.json, evidence/test_logs/offline_check.txt, "
        "evidence/test_logs/full_suite_builder.log, "
        "evidence/test_logs/clean_env_full_suite.log, and "
        "evidence/review/T013_FINDINGS.md.\n"
    )
    (out_dir / "REVIEW_INDEX.md").write_text("\n".join(index), encoding="utf-8")
    return rows


def release_files() -> list[str]:
    files: set[str] = set()

    def add(rel: str) -> None:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"release file missing: {rel}")
        files.add(rel)

    def add_glob(pattern: str) -> None:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                files.add(str(path.relative_to(ROOT)))

    for rel in (
        ".gitignore",
        ".streamlit/config.toml",
        "pyproject.toml",
        "requirements.lock",
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "RELEASE_NOTES.md",
    ):
        add(rel)
    add_glob("docs/*.md")
    add_glob("src/affinityrepro/**/*.py")
    add_glob("tests/*.py")
    add_glob("scripts/*.py")
    add_glob("sample_data/*")
    add_glob("evidence/*.md")
    add_glob("evidence/handoffs/*.md")
    add_glob("evidence/test_logs/*")
    add_glob("evidence/review/*.md")

    excluded_parts = {"__pycache__", ".pytest_cache"}
    cleaned = []
    for rel in sorted(files):
        parts = Path(rel).parts
        if excluded_parts.intersection(parts):
            continue
        if any(part.endswith(".egg-info") for part in parts):
            continue
        if rel in {"SOURCE_MANIFEST.csv", "SHA256SUMS.txt"}:
            continue
        cleaned.append(rel)
    return cleaned


def build_zip_bytes(rel_paths: list[str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in sorted(rel_paths):
            info = zipfile.ZipInfo(rel, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, (ROOT / rel).read_bytes())
    return buffer.getvalue()


def write_manifest(rel_paths: list[str]) -> None:
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["path", "bytes", "sha256"])
        for rel in sorted(rel_paths):
            data = (ROOT / rel).read_bytes()
            writer.writerow([rel, len(data), sha256_bytes(data)])


def write_sums() -> None:
    entries = [
        (ZIP_PATH, f"release/{ZIP_NAME}"),
        (MANIFEST_PATH, "SOURCE_MANIFEST.csv"),
        (SBOM_PATH, "release/SBOM.cdx.json"),
    ]
    lines = [f"{sha256_file(path)}  {rel}" for path, rel in entries]
    SUMS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    packages = parse_lock()
    write_notices(packages)
    write_sbom(packages)
    review_rows = write_review_packs()
    files = release_files()
    write_manifest(files)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    zip_bytes = build_zip_bytes(files)
    ZIP_PATH.write_bytes(zip_bytes)
    write_sums()
    summary = {
        "zip": f"release/{ZIP_NAME}",
        "zip_sha256": sha256_bytes(zip_bytes),
        "zip_bytes": len(zip_bytes),
        "zip_files": len(files),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "sbom_sha256": sha256_file(SBOM_PATH),
        "review_files": len(review_rows),
        "packages": len(packages),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
=== END FILE: scripts/build_release.py ===
