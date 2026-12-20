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
