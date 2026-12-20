"""Report assembly and export (BOOK §10.2, §11.2, §11.3).

``run_analysis`` is the single pipeline entry point used by the UI and
by tests: ingest -> validate -> transform -> aggregate -> bootstrap ->
manifest -> report dict (affinityrepro.report/v1). Invalid input
produces an explicit INPUT_INVALID / TRANSFORM_INVALID report, never
a silent partial result. Export bundles never include the raw user
CSV by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .aggregation import aggregate_all
from .bootstrap import BootstrapResult, run_bootstrap
from .ingest import input_sha256, load_table
from .manifest import build_manifest, result_fingerprint
from .schema import SCHEMA_REPORT, AnalysisConfig, ValidationIssue
from .transforms import apply_transforms
from .validate import validate_table

STATUS_OK = "OK"
STATUS_INPUT_INVALID = "INPUT_INVALID"
STATUS_TRANSFORM_INVALID = "TRANSFORM_INVALID"

_AGGREGATIONS = ("pooled_pearson", "macro_r", "n_weighted_r", "fisher_z_r")


def _model_key(model_id: str, run_id: str) -> str:
    return f"{model_id}/{run_id}"


def run_analysis(file_bytes: bytes, config: AnalysisConfig, *, synthetic: bool = False,
                 run_bootstrap_flag: bool = True) -> tuple[dict[str, Any], dict[str, BootstrapResult]]:
    """Run the full pipeline. Returns (report_dict, bootstrap_results)."""
    sha = input_sha256(file_bytes)
    try:
        raw = load_table(file_bytes)
    except ValueError:
        validation_dict = {
            "ok": False,
            "errors": [ValidationIssue("EMPTY_INPUT", "input is empty or has no header").to_dict()],
            "warnings": [], "excluded": [], "rows_input": 0, "rows_used": 0,
            "target_count": 0, "model_runs": [], "label_conflicts": [],
            "paired_comparison_blocked": False,
        }
        report = _base_report(STATUS_INPUT_INVALID, sha, synthetic, config)
        report["validation"] = validation_dict
        report["manifest"] = {
            "input_sha256": sha, "synthetic": synthetic, "config": config.to_dict(),
        }
        report["result_fingerprint"] = result_fingerprint(report)
        return report, {}

    validation = validate_table(raw, config)
    report = _base_report(STATUS_OK, sha, synthetic, config)
    report["validation"] = validation.to_dict()
    report["dataset"] = {
        "synthetic": bool(synthetic),
        "sha256": sha,
        "rows_input": int(validation.rows_input),
        "rows_used": int(validation.rows_used),
        "rows_excluded": int(len(validation.excluded)),
        "target_count": int(validation.target_count),
    }
    if not validation.ok or validation.clean_df is None:
        report["status"] = STATUS_INPUT_INVALID
        report["manifest"] = build_manifest(file_bytes, validation, None, config, synthetic=synthetic)
        report["result_fingerprint"] = result_fingerprint(report)
        return report, {}

    transformed = apply_transforms(validation.clean_df, config)
    report["transform_log"] = list(transformed.log)
    report["transform_excluded"] = [e.to_dict() for e in transformed.excluded]
    if not transformed.ok:
        report["status"] = STATUS_TRANSFORM_INVALID
        report["transform_errors"] = [e.to_dict() for e in transformed.errors]
        report["manifest"] = build_manifest(file_bytes, validation, transformed, config, synthetic=synthetic)
        report["result_fingerprint"] = result_fingerprint(report)
        return report, {}

    # Headline dataset counts reflect post-transform exclusions under
    # drop_invalid (R1 F6); the validation block keeps stage counts.
    report["dataset"]["rows_used"] = int(len(transformed.df))
    report["dataset"]["rows_excluded"] = int(len(validation.excluded) + len(transformed.excluded))
    report["dataset"]["target_count"] = int(transformed.df["target_id"].nunique()) if len(transformed.df) else 0

    aggregates = aggregate_all(transformed.df, config)
    bootstraps: dict[str, BootstrapResult] = {}
    models: dict[str, Any] = {}
    warnings: set[str] = set(transformed.warnings)
    for (model_id, run_id), agg in aggregates.items():
        key = _model_key(model_id, run_id)
        entry: dict[str, Any] = {"aggregate": agg.to_dict()}
        for t in agg.per_target:
            warnings.update(t.pearson_r.warning_codes)
        if run_bootstrap_flag and config.bootstrap.method != "paired":
            boot = run_bootstrap(transformed.df, config, model_id=model_id, run_id=run_id)
            bootstraps[key] = boot
            entry["bootstrap"] = boot.to_dict()
            warnings.update(boot.warnings)
        models[key] = entry
    if run_bootstrap_flag and config.bootstrap.method == "paired":
        boot = run_bootstrap(transformed.df, config)
        bootstraps["paired"] = boot
        report["paired_bootstrap"] = boot.to_dict()
        warnings.update(boot.warnings)

    report["models"] = models
    report["warnings"] = sorted(warnings)
    report["manifest"] = build_manifest(file_bytes, validation, transformed, config, synthetic=synthetic)
    report["result_fingerprint"] = result_fingerprint(report)
    return report, bootstraps


def _base_report(status: str, sha: str, synthetic: bool, config: AnalysisConfig) -> dict[str, Any]:
    return {
        "schema": SCHEMA_REPORT,
        "status": status,
        "dataset": {"synthetic": bool(synthetic), "sha256": sha},
        "config": config.to_dict(),
        "validation": {},
        "transform_log": [],
        "models": {},
        "warnings": [],
        "manifest": {},
    }


def scenario_rows(reports: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Flatten scenario reports into comparison rows with deltas.

    The first scenario is the baseline; deltas are value minus the
    baseline value for the same model and aggregation (None when
    either side has no value).
    """
    rows: list[dict[str, Any]] = []
    baseline: dict[tuple[str, str], float | None] = {}
    for idx, (name, report) in enumerate(reports):
        for model_key, entry in (report.get("models") or {}).items():
            agg = entry["aggregate"]
            values = {
                "pooled_pearson": agg["pooled_pearson"]["value"],
                "macro_r": agg["macro_r"]["value"],
                "n_weighted_r": agg["n_weighted_r"]["value"],
                "fisher_z_r": agg["fisher_z_r"]["value"],
            }
            statuses = {
                "pooled_pearson": agg["pooled_pearson"]["status"],
                "macro_r": agg["macro_r"]["status"],
                "n_weighted_r": agg["n_weighted_r"]["status"],
                "fisher_z_r": agg["fisher_z_r"]["status"],
            }
            for agg_name in _AGGREGATIONS:
                value = values[agg_name]
                if idx == 0:
                    baseline[(model_key, agg_name)] = value
                base = baseline.get((model_key, agg_name))
                delta = (value - base) if (value is not None and base is not None) else None
                rows.append({
                    "scenario": name,
                    "model": model_key,
                    "aggregation": agg_name,
                    "value": value,
                    "status": statuses[agg_name],
                    "delta_vs_baseline": delta,
                })
    return rows


def run_scenarios(file_bytes: bytes, scenarios: list[tuple[str, AnalysisConfig]],
                  *, synthetic: bool = False) -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Run named scenarios (aggregates only) and build comparison rows."""
    reports = []
    for name, cfg in scenarios:
        report, _ = run_analysis(file_bytes, cfg, synthetic=synthetic, run_bootstrap_flag=False)
        reports.append((name, report))
    return reports, scenario_rows(reports)


def per_target_frame(report: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for model_key, entry in (report.get("models") or {}).items():
        model_id, _, run_id = model_key.partition("/")
        boot = entry.get("bootstrap") or {}
        per_ci = boot.get("per_target_ci") or {}
        for t in entry["aggregate"]["per_target"]:
            ci = per_ci.get(t["target_id"]) or {}
            rows.append({
                "model_id": model_id,
                "run_id": run_id,
                "target_id": t["target_id"],
                "n": t["n"],
                "pearson_r": t["pearson_r"]["value"],
                "pearson_status": t["pearson_r"]["status"],
                "kendall_tau": t["kendall_tau"]["value"],
                "mae": t["mae"]["value"],
                "rmse": t["rmse"]["value"],
                "ci_low": ci.get("ci_low"),
                "ci_high": ci.get("ci_high"),
                "ci_status": ci.get("status"),
                "warnings": ";".join(t["pearson_r"]["warning_codes"]),
            })
    return pd.DataFrame(rows, columns=[
        "model_id", "run_id", "target_id", "n", "pearson_r", "pearson_status",
        "kendall_tau", "mae", "rmse", "ci_low", "ci_high", "ci_status", "warnings",
    ])


def write_report_bundle(report: dict[str, Any], out_dir: str | Path,
                        scenarios: list[dict[str, Any]] | None = None,
                        bootstraps: dict[str, BootstrapResult] | None = None) -> dict[str, str]:
    """Write summary.json, CSVs, manifest and standalone HTML report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    paths["summary.json"] = str(summary_path)

    manifest_path = out / "reproducibility_manifest.json"
    manifest_path.write_text(
        json.dumps(report.get("manifest") or {}, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    paths["reproducibility_manifest.json"] = str(manifest_path)

    pt_path = out / "per_target_metrics.csv"
    per_target_frame(report).to_csv(pt_path, index=False, float_format="%.10f", lineterminator="\n")
    paths["per_target_metrics.csv"] = str(pt_path)

    rows = scenarios if scenarios is not None else scenario_rows([("baseline", report)])
    sc_path = out / "scenario_comparison.csv"
    pd.DataFrame(rows, columns=["scenario", "model", "aggregation", "value", "status", "delta_vs_baseline"]).to_csv(
        sc_path, index=False, float_format="%.10f", lineterminator="\n")
    paths["scenario_comparison.csv"] = str(sc_path)

    html_path = out / "report.html"
    html_path.write_text(build_html_report(report, scenarios=rows, bootstraps=bootstraps), encoding="utf-8")
    paths["report.html"] = str(html_path)
    return paths


def _issue_table(title: str, issues: list[dict[str, Any]]) -> str:
    """Render validation/transform issues as an escaped HTML table (R1 F9)."""
    from html import escape

    if not issues:
        return ""
    rows = "".join(
        "<tr>"
        f"<td>{escape(str(i.get('code', '')))}</td>"
        f"<td>{escape(str(i.get('message', '')))}</td>"
        f"<td>{'' if i.get('row') is None else escape(str(i['row']))}</td>"
        f"<td>{escape(str(i.get('target_id') or ''))}</td>"
        f"<td>{escape(str(i.get('pair_id') or ''))}</td>"
        "</tr>"
        for i in issues
    )
    return (
        f"<h2>{escape(title)}</h2><table>"
        "<tr><th>Code</th><th>Message</th><th>Row</th><th>Target</th><th>Pair</th></tr>"
        f"{rows}</table>"
    )


def build_html_report(report: dict[str, Any], scenarios: list[dict[str, Any]] | None = None,
                      bootstraps: dict[str, BootstrapResult] | None = None) -> str:
    """Standalone HTML: summary tables + inline Plotly figures (offline)."""
    from .ui.charts import forest_figure, scenario_figure  # lazy: avoids import cycle at module load

    dataset = report.get("dataset") or {}
    parts = [
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">",
        "<title>AffinityRepro report</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:1100px}"
        "table{border-collapse:collapse;margin:1rem 0}td,th{border:1px solid #999;padding:4px 8px}"
        ".warn{color:#b00}</style></head><body>",
        "<h1>AffinityRepro report</h1>",
        f"<p>Status: <strong>{report.get('status')}</strong> · "
        f"Input SHA-256: <code>{dataset.get('sha256', '')}</code> · "
        f"Rows used: {dataset.get('rows_used', '')} · Targets: {dataset.get('target_count', '')} · "
        f"Synthetic data: {dataset.get('synthetic', '')}</p>",
        "<p>Pooled Pearson, per-target Pearson, macro (equal-weight) mean, "
        "n-weighted mean and Fisher-z mean are distinct statistics and are "
        "labelled distinctly throughout. Bootstrap intervals are conditional "
        "on the observed predictions and the stated resampling unit; they are "
        "not model re-inference repeats.</p>",
    ]
    # Invalid-input reports must still carry the full error detail (R1 F9).
    validation = report.get("validation") or {}
    parts.append(_issue_table("Validation errors", validation.get("errors") or []))
    parts.append(_issue_table("Excluded rows (validation)", validation.get("excluded") or []))
    parts.append(_issue_table("Transform errors", report.get("transform_errors") or []))
    parts.append(_issue_table("Excluded rows (transform)", report.get("transform_excluded") or []))
    if report.get("warnings"):
        from html import escape

        parts.append(
            "<h2>Warnings</h2><ul>"
            + "".join(f"<li class=\"warn\">{escape(str(w))}</li>" for w in report["warnings"])
            + "</ul>"
        )
    for model_key, entry in (report.get("models") or {}).items():
        agg = entry["aggregate"]
        parts.append(f"<h2>{model_key}</h2><table><tr><th>Aggregation</th><th>Value</th><th>Status</th></tr>")
        for name, label in (("pooled_pearson", "Pooled Pearson (all pairs)"),
                            ("macro_r", "Macro target mean (equal weight)"),
                            ("n_weighted_r", "N-weighted target mean"),
                            ("fisher_z_r", "Fisher-z weighted mean")):
            item = agg[name]
            value = item["value"]
            parts.append(f"<tr><td>{label}</td><td>{'' if value is None else f'{value:.6f}'}</td><td>{item['status']}</td></tr>")
        parts.append("</table>")
        boot = entry.get("bootstrap")
        out_units = {item["side"]: item["output_unit"] for item in report.get("transform_log") or []}
        fig = forest_figure(agg, boot, model_label=model_key,
                            unit_label=(f"label={out_units.get('label', report['config']['label_unit'])}, "
                                        f"prediction={out_units.get('prediction', report['config']['prediction_unit'])}"))
        parts.append(fig.to_html(full_html=False, include_plotlyjs="inline"))
        if boot:
            parts.append(
                f"<p>Bootstrap: {boot['method']} · interpretation: {boot['interpretation']} · "
                f"warnings: {', '.join(boot.get('warnings') or []) or 'none'}</p>")
    if scenarios:
        parts.append("<h2>Scenario comparison (delta vs baseline)</h2>")
        parts.append(scenario_figure(scenarios).to_html(full_html=False, include_plotlyjs="inline"))
    parts.append(
        "<h2>Reproducibility</h2><p>See reproducibility_manifest.json for the input hash, "
        "full config snapshot, transform log, seed and software versions. "
        f"Result fingerprint: <code>{report.get('result_fingerprint', '')}</code></p>")
    parts.append("</body></html>")
    return "\n".join(parts)
