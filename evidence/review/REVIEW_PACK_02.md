# REVIEW_PACK_02.md — P057 AffinityRepro source review pack

Byte-verbatim first-party source. Each file is wrapped in START/END markers with its SHA-256.

=== START FILE: src/affinityrepro/bootstrap.py (sha256 2e141fcc7e46951f35326d86d2a0d4551304e81c8a7d79f3547bc9398f4818e4) ===
"""Bootstrap engine (BOOK §8).

Three resampling units, always labelled by what question they answer:
- target_stratified_pair: resample pairs within each target, keeping
  the observed target set and per-target n fixed. Conditional on the
  observed targets; not a target-population interval.
- target_cluster: resample targets with replacement (each drawn
  instance is its own cluster). Exploratory cross-target inference;
  unavailable below 5 targets, warned below 10.
- paired: one shared pair-index draw per target applied to both
  models; reports Delta R intervals on the common pairs.

Intervals are percentile intervals from a fixed-seed
``numpy.random.Generator``. If more than 10% of replicates are invalid
for a statistic, its interval is CI_UNRELIABLE and no interval is
reported (BOOK §8.1). Bootstrap resampling of existing predictions is
not a model re-inference repeat.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .aggregation import aggregate_targets
from .metrics import compute_metrics
from .schema import (
    STATUS_CI_UNRELIABLE,
    STATUS_CLUSTER_CI_UNAVAILABLE,
    STATUS_LABEL_CONFLICT,
    STATUS_NO_VALID_TARGETS,
    STATUS_OK,
    WARN_CONDITIONAL,
    WARN_FEW_CLUSTERS,
    AnalysisConfig,
)

INTERPRETATION_STRATIFIED = "conditional_on_observed_targets"
INTERPRETATION_CLUSTER = "target_population_exploratory"
INTERPRETATION_PAIRED = "paired_conditional_on_observed_targets"

_MAX_INVALID_FRACTION = 0.10


@dataclass
class BootstrapCI:
    statistic: str
    point: float | None
    ci_low: float | None
    ci_high: float | None
    status: str
    valid_fraction: float
    resamples: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "point": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "status": self.status,
            "valid_fraction": float(self.valid_fraction),
            "resamples": int(self.resamples),
            "seed": int(self.seed),
        }


@dataclass
class BootstrapResult:
    method: str
    interpretation: str
    cis: dict[str, BootstrapCI]
    per_target_ci: dict[str, BootstrapCI]
    warnings: tuple[str, ...] = ()
    distribution_hash: str = ""
    paired_info: dict[str, Any] | None = None
    status: str = STATUS_OK
    # Raw replicate arrays for charting; excluded from serialization.
    replicates: dict[str, np.ndarray] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "interpretation": self.interpretation,
            "status": self.status,
            "cis": {k: v.to_dict() for k, v in self.cis.items()},
            "per_target_ci": {k: v.to_dict() for k, v in self.per_target_ci.items()},
            "warnings": list(self.warnings),
            "distribution_hash": self.distribution_hash,
            "paired_info": self.paired_info,
        }


def _r_from_centered(n, sxx, syy, sxy):
    """Pearson r from centered sums; NaN where undefined (n<3 or constant)."""
    n = np.asarray(n, dtype=float)
    valid = (n >= 3) & (sxx > 0) & (syy > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sxy / np.sqrt(np.where(valid, sxx * syy, np.nan))
    return np.where(valid, np.clip(r, -1.0, 1.0), np.nan)


def _resample_constancy(values: np.ndarray, counts: np.ndarray,
                         idx: np.ndarray) -> np.ndarray:
    """Exact per-resample constancy: True where every drawn value is equal.

    With all-distinct source values a resample is constant iff one index
    was drawn n times; otherwise fall back to a value comparison on the
    gathered resamples. Either way the check is exact (no variance
    threshold), so non-dyadic constants are caught (R1 F1/F2).
    """
    n = idx.shape[1]
    if np.unique(values).size == values.size:
        return counts.max(axis=1) == n
    gathered = values[idx]
    return np.all(gathered == gathered[:, :1], axis=1)


def _centered_resample_stats(pred: np.ndarray, lab: np.ndarray, idx: np.ndarray):
    """Centered statistics for resampled rows idx of shape (B, n).

    Returns (mx, my, sxx, syy, sxy, const_p, val_p, const_l, val_l), each
    of shape (B,). Sums are taken about the full-sample means via
    resample counts (shifted two-pass), so large offsets do not suffer
    the catastrophic cancellation of the uncentered one-pass formula
    (R1 F2). Constancy is detected exactly (all resampled values equal)
    and forced to sxx/syy = 0, so constant resamples are invalid
    replicates, never valid r values fabricated by rounding.
    """
    B, n = idx.shape
    rows = np.repeat(np.arange(B), n)
    counts = np.bincount(rows * n + idx.ravel(), minlength=B * n).reshape(B, n).astype(float)
    mean_p0 = float(pred.mean())
    mean_l0 = float(lab.mean())
    cp = pred - mean_p0
    cl = lab - mean_l0
    s1p = counts @ cp
    s1l = counts @ cl
    const_p = _resample_constancy(pred, counts, idx)
    const_l = _resample_constancy(lab, counts, idx)
    sxx = np.where(const_p, 0.0, counts @ (cp * cp) - s1p * s1p / n)
    syy = np.where(const_l, 0.0, counts @ (cl * cl) - s1l * s1l / n)
    sxy = np.where(const_p | const_l, 0.0, counts @ (cp * cl) - s1p * s1l / n)
    return mean_p0 + s1p / n, mean_l0 + s1l / n, sxx, syy, sxy, \
        const_p, pred[idx[:, 0]], const_l, lab[idx[:, 0]]


def _full_centered_stats(pred: np.ndarray, lab: np.ndarray):
    """Centered statistics of one target's full data (scalars)."""
    const_p = bool(np.all(pred == pred[0])) if len(pred) else True
    const_l = bool(np.all(lab == lab[0])) if len(lab) else True
    mx = float(pred.mean()) if len(pred) else 0.0
    my = float(lab.mean()) if len(lab) else 0.0
    pc = pred - mx
    lc = lab - my
    sxx = 0.0 if const_p else float((pc * pc).sum())
    syy = 0.0 if const_l else float((lc * lc).sum())
    sxy = 0.0 if (const_p or const_l) else float((pc * lc).sum())
    return mx, my, sxx, syy, sxy, const_p, float(pred[0]) if len(pred) else 0.0, \
        const_l, float(lab[0]) if len(lab) else 0.0


def _combine_centered(ns, mx, my, sxx, syy, sxy, const_p, val_p, const_l, val_l):
    """Pooled r from per-group centered statistics (Chan parallel combine).

    All inputs are (B, T) arrays (ns may broadcast). The pooled resample
    is constant only when every group is constant with the same value;
    that case is forced invalid exactly.
    """
    ns = np.asarray(ns, dtype=float)
    total_n = ns.sum(axis=1)
    mx_tot = (ns * mx).sum(axis=1) / total_n
    my_tot = (ns * my).sum(axis=1) / total_n
    dx = mx - mx_tot[:, None]
    dy = my - my_tot[:, None]
    sxx_tot = (sxx + ns * dx * dx).sum(axis=1)
    syy_tot = (syy + ns * dy * dy).sum(axis=1)
    sxy_tot = (sxy + ns * dx * dy).sum(axis=1)
    pooled_const_p = const_p.all(axis=1) & np.all(val_p == val_p[:, :1], axis=1)
    pooled_const_l = const_l.all(axis=1) & np.all(val_l == val_l[:, :1], axis=1)
    sxx_tot = np.where(pooled_const_p, 0.0, sxx_tot)
    syy_tot = np.where(pooled_const_l, 0.0, syy_tot)
    sxy_tot = np.where(pooled_const_p | pooled_const_l, 0.0, sxy_tot)
    return _r_from_centered(total_n, sxx_tot, syy_tot, sxy_tot)


def _target_arrays(df: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    out = []
    for target_id, group in df.groupby("target_id", sort=True):
        out.append((
            str(target_id),
            group["prediction_t"].to_numpy(dtype=float),
            group["label_t"].to_numpy(dtype=float),
        ))
    return out


def _stack_stats(stats_list):
    """Stack per-target (B,) stat tuples into (B, T) arrays."""
    return tuple(np.column_stack([s[k] for s in stats_list]) for k in range(9))


def _aggregates_from_R(R: np.ndarray, ns: np.ndarray):
    """Macro / n-weighted / Fisher-z replicate arrays from R (B x T)."""
    valid = ~np.isnan(R)
    counts = valid.sum(axis=1)
    macro = np.where(counts > 0, np.nansum(np.where(valid, R, 0.0), axis=1) / np.maximum(counts, 1), np.nan)

    w = np.where(valid, ns[None, :], 0.0)
    wsum = w.sum(axis=1)
    n_weighted = np.where(wsum > 0, np.nansum(np.where(valid, R * ns[None, :], 0.0), axis=1) / np.maximum(wsum, 1e-300), np.nan)

    boundary = valid & (np.abs(R) >= 1.0)
    eligible = valid & (ns[None, :] > 3) & (np.abs(R) < 1.0)
    fw = np.where(eligible, (ns - 3)[None, :], 0.0)
    fsum = fw.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.nansum(np.where(eligible, fw * np.arctanh(np.where(eligible, R, 0.0)), 0.0), axis=1) / np.maximum(fsum, 1e-300)
    fisher = np.where((fsum > 0) & (~boundary.any(axis=1)), np.tanh(z), np.nan)
    return macro, n_weighted, fisher


def _make_ci(statistic: str, point: float | None, replicates: np.ndarray,
             alpha: float, seed: int,
             point_status: str = STATUS_NO_VALID_TARGETS) -> BootstrapCI:
    B = int(len(replicates))
    valid = replicates[~np.isnan(replicates)]
    valid_fraction = float(len(valid) / B) if B else 0.0
    if point is None:
        # Preserve the point metric's own undefined status (e.g.
        # UNDEFINED_BOUNDARY, CONSTANT_INPUT) instead of overwriting it
        # with NO_VALID_TARGETS (R1 F8).
        status = point_status if point_status != STATUS_OK else STATUS_NO_VALID_TARGETS
        return BootstrapCI(statistic, None, None, None, status, valid_fraction, B, seed)
    if valid_fraction < 1.0 - _MAX_INVALID_FRACTION or len(valid) == 0:
        return BootstrapCI(statistic, point, None, None, STATUS_CI_UNRELIABLE, valid_fraction, B, seed)
    lo = float(np.percentile(valid, 100 * alpha / 2))
    hi = float(np.percentile(valid, 100 * (1 - alpha / 2)))
    return BootstrapCI(statistic, point, lo, hi, STATUS_OK, valid_fraction, B, seed)


def _hash_replicates(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


def _stratified_replicates(targets, B: int, rng: np.random.Generator):
    """Returns (R matrix BxT, pooled replicates) from centered statistics."""
    T = len(targets)
    R = np.full((B, T), np.nan)
    stats_list = []
    ns_list = []
    for j, (_tid, pred, lab) in enumerate(targets):
        n = len(pred)
        idx = rng.integers(0, n, size=(B, n))
        stats = _centered_resample_stats(pred, lab, idx)
        R[:, j] = _r_from_centered(float(n), stats[2], stats[3], stats[4])
        stats_list.append(stats)
        ns_list.append(float(n))
    pooled = _combine_centered(np.array(ns_list)[None, :], *_stack_stats(stats_list))
    return R, pooled


def run_bootstrap(df: pd.DataFrame, config: AnalysisConfig,
                  model_id: str | None = None, run_id: str | None = None) -> BootstrapResult:
    """Run the configured bootstrap for one (model, run) group.

    For method="paired" this dispatches to run_paired_bootstrap using
    the first two sorted model groups.
    """
    method = config.bootstrap.method
    if method == "paired":
        groups = sorted({(str(m), str(r)) for m, r in zip(df["model_id"], df["run_id"])})
        if len(groups) < 2:
            return BootstrapResult(
                method=method, interpretation=INTERPRETATION_PAIRED, cis={}, per_target_ci={},
                status=STATUS_NO_VALID_TARGETS,
                paired_info={"error": "paired bootstrap requires two model/run groups"},
            )
        (ma, ra), (mb, rb) = groups[0], groups[1]
        return run_paired_bootstrap(df, config, ma, ra, mb, rb)

    groups = sorted({(str(m), str(r)) for m, r in zip(df["model_id"], df["run_id"])})
    if model_id is None:
        model_id, run_id = groups[0]
    group = df[(df["model_id"] == model_id) & (df["run_id"] == run_id)]
    metrics = compute_metrics(group, config, model_id=model_id, run_id=run_id)
    agg = aggregate_targets(metrics, config)

    B = int(config.bootstrap.resamples)
    seed = int(config.bootstrap.seed)
    alpha = float(config.bootstrap.alpha)
    rng = np.random.default_rng(seed)
    targets = _target_arrays(group)
    ns = np.array([len(p) for _t, p, _l in targets], dtype=float)
    T = len(targets)

    point_objs = {
        "pooled_pearson": agg.pooled_pearson,
        "macro_r": agg.macro_r,
        "n_weighted_r": agg.n_weighted_r,
        "fisher_z_r": agg.fisher_z_r,
    }
    points = {name: obj.value for name, obj in point_objs.items()}
    point_statuses = {name: obj.status for name, obj in point_objs.items()}

    if method == "target_cluster" and T < 5:
        cis = {
            name: BootstrapCI(name, point, None, None, STATUS_CLUSTER_CI_UNAVAILABLE, 0.0, B, seed)
            for name, point in points.items()
        }
        return BootstrapResult(
            method=method, interpretation=INTERPRETATION_CLUSTER, cis=cis, per_target_ci={},
            warnings=(WARN_FEW_CLUSTERS,), status=STATUS_CLUSTER_CI_UNAVAILABLE,
        )

    per_target_ci: dict[str, BootstrapCI] = {}
    warnings: list[str] = []
    if method == "target_stratified_pair":
        warnings.append(WARN_CONDITIONAL)
        R, pooled = _stratified_replicates(targets, B, rng)
        macro, n_weighted, fisher = _aggregates_from_R(R, ns)
        point_by_target = {t.target_id: t.pearson_r.value for t in metrics.per_target}
        status_by_target = {t.target_id: t.pearson_r.status for t in metrics.per_target}
        for j, (tid, _p, _l) in enumerate(targets):
            per_target_ci[tid] = _make_ci(f"per_target:{tid}", point_by_target.get(tid), R[:, j],
                                          alpha, seed, point_status=status_by_target.get(tid, STATUS_NO_VALID_TARGETS))
        reps = {"pooled_pearson": pooled, "macro_r": macro, "n_weighted_r": n_weighted, "fisher_z_r": fisher}
        dist_hash = _hash_replicates(R, pooled)
        interpretation = INTERPRETATION_STRATIFIED
    else:  # target_cluster
        if T < 10:
            warnings.append(WARN_FEW_CLUSTERS)
        # Full-data per-target r and sufficient statistics.
        r_full = np.array([
            (t.pearson_r.value if t.pearson_r.value is not None else np.nan)
            for t in metrics.per_target
        ], dtype=float)
        stats_full = [_full_centered_stats(p, l) for _t, p, l in targets]
        draws = rng.integers(0, T, size=(B, T))
        R_drawn = r_full[draws]
        ns_drawn = ns[draws]
        # Aggregates over drawn multiset: reuse _aggregates_from_R with
        # per-draw ns by computing manually (ns varies per replicate).
        valid = ~np.isnan(R_drawn)
        counts = valid.sum(axis=1)
        macro = np.where(counts > 0, np.nansum(np.where(valid, R_drawn, 0.0), axis=1) / np.maximum(counts, 1), np.nan)
        wsum = np.where(valid, ns_drawn, 0.0).sum(axis=1)
        n_weighted = np.where(wsum > 0, np.nansum(np.where(valid, R_drawn * ns_drawn, 0.0), axis=1) / np.maximum(wsum, 1e-300), np.nan)
        boundary = valid & (np.abs(R_drawn) >= 1.0)
        eligible = valid & (ns_drawn > 3) & (np.abs(R_drawn) < 1.0)
        fw = np.where(eligible, ns_drawn - 3, 0.0)
        fsum = fw.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.nansum(np.where(eligible, fw * np.arctanh(np.where(eligible, R_drawn, 0.0)), 0.0), axis=1) / np.maximum(fsum, 1e-300)
        fisher = np.where((fsum > 0) & (~boundary.any(axis=1)), np.tanh(z), np.nan)
        drawn_stats = tuple(
            np.array([s[k] for s in stats_full])[draws] for k in range(9)
        )
        pooled = _combine_centered(ns_drawn, *drawn_stats)
        reps = {"pooled_pearson": pooled, "macro_r": macro, "n_weighted_r": n_weighted, "fisher_z_r": fisher}
        dist_hash = _hash_replicates(R_drawn, pooled)
        interpretation = INTERPRETATION_CLUSTER

    cis = {name: _make_ci(name, points[name], reps[name], alpha, seed,
                          point_status=point_statuses[name]) for name in points}
    return BootstrapResult(
        method=method, interpretation=interpretation, cis=cis,
        per_target_ci=per_target_ci, warnings=tuple(warnings),
        distribution_hash=dist_hash, replicates=reps,
    )


def _paired_replicates(paired_targets, B: int, rng: np.random.Generator):
    """Shared-index replicates. paired_targets: (tid, predA, predB, lab)."""
    T = len(paired_targets)
    RA = np.full((B, T), np.nan)
    RB = np.full((B, T), np.nan)
    stats_a_list = []
    stats_b_list = []
    ns_list = []
    for j, (_tid, pa, pb, lab) in enumerate(paired_targets):
        n = len(lab)
        idx = rng.integers(0, n, size=(B, n))  # one draw, shared by both models
        stats_a = _centered_resample_stats(pa, lab, idx)
        stats_b = _centered_resample_stats(pb, lab, idx)
        RA[:, j] = _r_from_centered(float(n), stats_a[2], stats_a[3], stats_a[4])
        RB[:, j] = _r_from_centered(float(n), stats_b[2], stats_b[3], stats_b[4])
        stats_a_list.append(stats_a)
        stats_b_list.append(stats_b)
        ns_list.append(float(n))
    ns_row = np.array(ns_list)[None, :]
    pooled_a = _combine_centered(ns_row, *_stack_stats(stats_a_list))
    pooled_b = _combine_centered(ns_row, *_stack_stats(stats_b_list))
    return RA, RB, pooled_a, pooled_b


def run_paired_bootstrap(df: pd.DataFrame, config: AnalysisConfig,
                         model_a: str, run_a: str, model_b: str, run_b: str) -> BootstrapResult:
    """Paired target-stratified bootstrap for Delta R = R_A - R_B (BOOK §8.3)."""
    B = int(config.bootstrap.resamples)
    seed = int(config.bootstrap.seed)
    alpha = float(config.bootstrap.alpha)

    ga = df[(df["model_id"] == model_a) & (df["run_id"] == run_a)]
    gb = df[(df["model_id"] == model_b) & (df["run_id"] == run_b)]
    keys_a = {(str(t), str(p)): row for t, p, row in zip(ga["target_id"], ga["pair_id"], ga.to_dict("records"))}
    keys_b = {(str(t), str(p)): row for t, p, row in zip(gb["target_id"], gb["pair_id"], gb.to_dict("records"))}
    common = sorted(set(keys_a) & set(keys_b))
    unmatched_a = len(keys_a) - len(common)
    unmatched_b = len(keys_b) - len(common)

    conflicts = [k for k in common if float(keys_a[k]["label"]) != float(keys_b[k]["label"])]
    paired_info: dict[str, Any] = {
        "model_a": model_a, "run_a": run_a, "model_b": model_b, "run_b": run_b,
        "common_pairs": len(common), "unmatched_a": unmatched_a, "unmatched_b": unmatched_b,
        "label_conflicts": [[t, p] for t, p in conflicts],
    }
    if conflicts:
        return BootstrapResult(
            method="paired", interpretation=INTERPRETATION_PAIRED, cis={}, per_target_ci={},
            status=STATUS_LABEL_CONFLICT, paired_info=paired_info,
        )
    if not common:
        return BootstrapResult(
            method="paired", interpretation=INTERPRETATION_PAIRED, cis={}, per_target_ci={},
            status=STATUS_NO_VALID_TARGETS, paired_info=paired_info,
        )

    by_target: dict[str, list[tuple[str, str]]] = {}
    for key in common:
        by_target.setdefault(key[0], []).append(key)
    paired_targets = []
    per_target_n: dict[str, int] = {}
    for tid in sorted(by_target):
        keys = by_target[tid]
        per_target_n[tid] = len(keys)
        paired_targets.append((
            tid,
            np.array([float(keys_a[k]["prediction_t"]) for k in keys]),
            np.array([float(keys_b[k]["prediction_t"]) for k in keys]),
            np.array([float(keys_a[k]["label_t"]) for k in keys]),
        ))
    paired_info["per_target_common_n"] = per_target_n

    # Point estimates on the common pairs.
    def _point(which: int):
        rows = []
        for tid, pa, pb, lab in paired_targets:
            pred = pa if which == 0 else pb
            rows.append(pd.DataFrame({"target_id": tid, "prediction_t": pred, "label_t": lab}))
        frame = pd.concat(rows, ignore_index=True)
        return aggregate_targets(compute_metrics(frame, config), config)

    agg_a = _point(0)
    agg_b = _point(1)
    point_objs = {
        "delta_pooled_pearson": (agg_a.pooled_pearson, agg_b.pooled_pearson),
        "delta_macro_r": (agg_a.macro_r, agg_b.macro_r),
        "delta_n_weighted_r": (agg_a.n_weighted_r, agg_b.n_weighted_r),
        "delta_fisher_z_r": (agg_a.fisher_z_r, agg_b.fisher_z_r),
    }
    point_deltas = {
        name: (None if a.value is None or b.value is None else a.value - b.value)
        for name, (a, b) in point_objs.items()
    }
    point_statuses = {
        name: (STATUS_OK if a.value is not None and b.value is not None
               else (a.status if a.value is None else b.status))
        for name, (a, b) in point_objs.items()
    }

    rng = np.random.default_rng(seed)
    RA, RB, pooled_a, pooled_b = _paired_replicates(paired_targets, B, rng)
    ns = np.array([len(lab) for _t, _a, _b, lab in paired_targets], dtype=float)
    macro_a, nw_a, fisher_a = _aggregates_from_R(RA, ns)
    macro_b, nw_b, fisher_b = _aggregates_from_R(RB, ns)
    reps = {
        "delta_pooled_pearson": pooled_a - pooled_b,
        "delta_macro_r": macro_a - macro_b,
        "delta_n_weighted_r": nw_a - nw_b,
        "delta_fisher_z_r": fisher_a - fisher_b,
    }
    cis = {name: _make_ci(name, point_deltas[name], reps[name], alpha, seed,
                          point_status=point_statuses[name]) for name in reps}
    return BootstrapResult(
        method="paired", interpretation=INTERPRETATION_PAIRED, cis=cis, per_target_ci={},
        warnings=(WARN_CONDITIONAL,),
        distribution_hash=_hash_replicates(RA, RB),
        paired_info=paired_info, replicates=reps,
    )
=== END FILE: src/affinityrepro/bootstrap.py ===

=== START FILE: src/affinityrepro/synthetic.py (sha256 2ad08ab5c1fdd8d2ccbd9d509149c625704c6ac7524b42c3a6f907c5f9dcfc24) ===
"""Deterministic synthetic fixtures (BOOK §11.1).

Every fixture is generated from a fixed seed with
``numpy.random.default_rng``; identical seed/config produce
byte-identical CSV output. No real CASP16/Boltz values are used.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_SEED = 20261129

_COLUMNS = ["target_id", "pair_id", "model_id", "run_id", "label", "prediction", "molecular_weight"]

# SYN-H coverage design (PLAN §7.3): 10 targets, unbalanced n in 30..120.
COVERAGE_TARGET_NS = (30, 45, 60, 75, 90, 105, 120, 50, 80, 100)
COVERAGE_RHO = 0.55


@dataclass(frozen=True)
class FixtureSpec:
    name: str
    description: str
    seed: int
    params: tuple[tuple[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "seed": int(self.seed),
            "params": {k: v for k, v in self.params},
            "synthetic": True,
        }


def _bivariate(rng: np.random.Generator, n: int, rho: float) -> tuple[np.ndarray, np.ndarray]:
    label = rng.standard_normal(n)
    eps = rng.standard_normal(n)
    prediction = rho * label + np.sqrt(1.0 - rho * rho) * eps
    return label, prediction


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(rows, columns=_COLUMNS)
    return df.sort_values(["model_id", "run_id", "target_id", "pair_id"], kind="mergesort").reset_index(drop=True)


def _rows_for_target(rng, target_id, n, rho, model_id="Model_A", run_id="seed_1",
                     label_shift=0.0, pred_shift=0.0, mw_range=(250.0, 600.0)):
    label, prediction = _bivariate(rng, n, rho)
    mw = rng.uniform(mw_range[0], mw_range[1], n)
    return [
        {
            "target_id": target_id,
            "pair_id": f"{target_id}_P{i + 1:03d}",
            "model_id": model_id,
            "run_id": run_id,
            "label": float(label[i] + label_shift),
            "prediction": float(prediction[i] + pred_shift),
            "molecular_weight": float(mw[i]),
        }
        for i in range(n)
    ]


def make_balanced(seed: int = BASE_SEED) -> tuple[pd.DataFrame, FixtureSpec]:
    """SYN-A: 10 targets x 30 pairs, common rho=0.6."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for t in range(1, 11):
        rows += _rows_for_target(rng, f"SYN_T{t:02d}", 30, 0.6)
    spec = FixtureSpec("SYN-A-balanced", "10 targets x 30 pairs, rho=0.6", seed,
                       (("targets", 10), ("pairs_per_target", 30), ("rho", 0.6)))
    return _frame(rows), spec


def make_unbalanced(seed: int = BASE_SEED + 1) -> tuple[pd.DataFrame, FixtureSpec]:
    """SYN-B: 12 targets, n from 5 to 200, per-target rho in [0.2, 0.8]."""
    rng = np.random.default_rng(seed)
    ns = [5, 8, 12, 17, 25, 40, 60, 90, 123, 150, 180, 200]
    rhos = [round(float(x), 6) for x in rng.uniform(0.2, 0.8, len(ns))]
    rows: list[dict] = []
    for i, (n, rho) in enumerate(zip(ns, rhos), start=1):
        rows += _rows_for_target(rng, f"SYN_U{i:02d}", n, rho)
    spec = FixtureSpec("SYN-B-unbalanced", "12 targets, n=5..200", seed,
                       (("target_ns", ns), ("rhos", rhos)))
    return _frame(rows), spec


def make_two_target_17_123(seed: int = BASE_SEED + 2) -> tuple[pd.DataFrame, FixtureSpec]:
    """Two-target 17/123 shape mirroring BOOK §2.1 arithmetic (synthetic draws)."""
    rng = np.random.default_rng(seed)
    rows = _rows_for_target(rng, "SYN_T17", 17, 0.44) + _rows_for_target(rng, "SYN_T123", 123, 0.59)
    spec = FixtureSpec("SYN-B2-two-target-17-123", "n=17 rho=0.44; n=123 rho=0.59 (population)", seed,
                       (("target_ns", [17, 123]), ("rhos", [0.44, 0.59])))
    return _frame(rows), spec


def make_between_target_shift(seed: int = BASE_SEED + 3) -> tuple[pd.DataFrame, FixtureSpec]:
    """SYN-C: weak within-target rho, strong between-target mean shifts."""
    rng = np.random.default_rng(seed)
    shifts = [-3.0, -1.5, 0.0, 1.5, 3.0, 4.5]
    rows: list[dict] = []
    for i, shift in enumerate(shifts, start=1):
        rows += _rows_for_target(rng, f"SYN_S{i:02d}", 40, 0.05, label_shift=shift, pred_shift=shift)
    spec = FixtureSpec("SYN-C-between-target-shift", "within rho=0.05, shifted target means", seed,
                       (("shifts", shifts), ("rho", 0.05), ("pairs_per_target", 40)))
    return _frame(rows), spec


def make_label_transform(seed: int = BASE_SEED + 4) -> tuple[pd.DataFrame, FixtureSpec]:
    """SYN-D: label = IC50 in uM; prediction = log10(IC50 uM) + noise."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for t in range(1, 5):
        n = 40
        ic50 = np.exp(rng.normal(np.log(2.0), 0.8, n))
        prediction = np.log10(ic50) + rng.normal(0.0, 0.15, n)
        mw = rng.uniform(250.0, 600.0, n)
        tid = f"SYN_D{t:02d}"
        rows += [
            {"target_id": tid, "pair_id": f"{tid}_P{i + 1:03d}", "model_id": "Model_A",
             "run_id": "seed_1", "label": float(ic50[i]), "prediction": float(prediction[i]),
             "molecular_weight": float(mw[i])}
            for i in range(n)
        ]
    spec = FixtureSpec("SYN-D-label-transform", "label IC50 uM, prediction log10(IC50 uM)+noise", seed,
                       (("targets", 4), ("pairs_per_target", 40), ("noise_sd", 0.15)))
    return _frame(rows), spec


def make_mw_correction(seed: int = BASE_SEED + 5) -> tuple[pd.DataFrame, FixtureSpec]:
    """SYN-E: MW-confounded predictions for transform mechanics tests."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for t in range(1, 6):
        n = 50
        label = rng.standard_normal(n)
        mw = rng.uniform(200.0, 800.0, n)
        prediction = label + 0.004 * (mw - 400.0) + rng.normal(0.0, 0.3, n)
        tid = f"SYN_E{t:02d}"
        rows += [
            {"target_id": tid, "pair_id": f"{tid}_P{i + 1:03d}", "model_id": "Model_A",
             "run_id": "seed_1", "label": float(label[i]), "prediction": float(prediction[i]),
             "molecular_weight": float(mw[i])}
            for i in range(n)
        ]
    spec = FixtureSpec("SYN-E-mw-correction", "prediction = label + 0.004*(MW-400) + noise", seed,
                       (("targets", 5), ("pairs_per_target", 50), ("mw_coef", 0.004)))
    return _frame(rows), spec


def make_invalid(seed: int = BASE_SEED + 6) -> tuple[pd.DataFrame, FixtureSpec]:
    """SYN-F: planted defects (string-typed so ingest+validate is exercised).

    Defects: duplicate unique key, missing label, non-finite prediction,
    constant-prediction target, cross-model label conflict, non-positive
    label (for log-transform tests). Base: 2 targets x 10 valid pairs.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for tid in ("SYN_F01", "SYN_F02"):
        label, prediction = _bivariate(rng, 10, 0.6)
        mw = rng.uniform(250.0, 600.0, 10)
        rows += [
            {"target_id": tid, "pair_id": f"{tid}_P{i + 1:03d}", "model_id": "Model_A",
             "run_id": "seed_1", "label": f"{label[i]:.10f}", "prediction": f"{prediction[i]:.10f}",
             "molecular_weight": f"{mw[i]:.10f}"}
            for i in range(10)
        ]
    # Constant-prediction target (valid rows; Pearson undefined downstream).
    for i in range(8):
        rows.append({"target_id": "SYN_F03", "pair_id": f"SYN_F03_P{i + 1:03d}", "model_id": "Model_A",
                     "run_id": "seed_1", "label": f"{0.1 * i:.10f}", "prediction": "1.5000000000",
                     "molecular_weight": "400.0000000000"})
    # Duplicate unique key of the first row.
    rows.append(dict(rows[0]))
    # Missing label.
    rows.append({"target_id": "SYN_F01", "pair_id": "SYN_F01_P900", "model_id": "Model_A",
                 "run_id": "seed_1", "label": "", "prediction": "0.5000000000",
                 "molecular_weight": "400.0000000000"})
    # Non-finite prediction.
    rows.append({"target_id": "SYN_F01", "pair_id": "SYN_F01_P901", "model_id": "Model_A",
                 "run_id": "seed_1", "label": "0.5000000000", "prediction": "inf",
                 "molecular_weight": "400.0000000000"})
    # Non-positive label (log-transform defect).
    rows.append({"target_id": "SYN_F02", "pair_id": "SYN_F02_P900", "model_id": "Model_A",
                 "run_id": "seed_1", "label": "-2.0000000000", "prediction": "0.1000000000",
                 "molecular_weight": "400.0000000000"})
    # Cross-model label conflict on SYN_F01_P001.
    conflict = dict(rows[0])
    conflict["model_id"] = "Model_B"
    conflict["label"] = "99.0000000000"
    rows.append(conflict)

    df = pd.DataFrame.from_records(rows, columns=_COLUMNS)
    spec = FixtureSpec(
        "SYN-F-missing-duplicate",
        "planted defects: duplicate key, missing label, inf prediction, constant target, label conflict, non-positive label",
        seed,
        (("defects", ["DUPLICATE_KEY", "MISSING_VALUE", "NON_FINITE", "CONSTANT_TARGET", "LABEL_CONFLICT", "NON_POSITIVE_LABEL"]),),
    )
    return df, spec


def make_paired_models(seed: int = BASE_SEED + 7) -> tuple[pd.DataFrame, FixtureSpec]:
    """SYN-G: two models on shared pairs plus unmatched pairs."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for t in range(1, 7):
        tid = f"SYN_G{t:02d}"
        n = 40
        label = rng.standard_normal(n)
        pred_a = 0.7 * label + np.sqrt(1 - 0.49) * rng.standard_normal(n)
        pred_b = 0.5 * label + np.sqrt(1 - 0.25) * rng.standard_normal(n)
        mw = rng.uniform(250.0, 600.0, n)
        for i in range(n):
            base = {"target_id": tid, "pair_id": f"{tid}_P{i + 1:03d}", "run_id": "seed_1",
                    "label": float(label[i]), "molecular_weight": float(mw[i])}
            rows.append({**base, "model_id": "Model_A", "prediction": float(pred_a[i])})
            rows.append({**base, "model_id": "Model_B", "prediction": float(pred_b[i])})
    # Unmatched: 5 A-only, 3 B-only on SYN_G01.
    for i in range(5):
        rows.append({"target_id": "SYN_G01", "pair_id": f"SYN_G01_PA{i + 1:03d}", "model_id": "Model_A",
                     "run_id": "seed_1", "label": float(rng.standard_normal()),
                     "prediction": float(rng.standard_normal()), "molecular_weight": 400.0})
    for i in range(3):
        rows.append({"target_id": "SYN_G01", "pair_id": f"SYN_G01_PB{i + 1:03d}", "model_id": "Model_B",
                     "run_id": "seed_1", "label": float(rng.standard_normal()),
                     "prediction": float(rng.standard_normal()), "molecular_weight": 400.0})
    spec = FixtureSpec("SYN-G-paired-model", "6x40 shared pairs, A rho=0.7 B rho=0.5, 5 A-only + 3 B-only", seed,
                       (("shared_pairs", 240), ("a_only", 5), ("b_only", 3), ("rho_a", 0.7), ("rho_b", 0.5)))
    return _frame(rows), spec


def make_coverage_dataset(sim_index: int, base_seed: int = BASE_SEED) -> pd.DataFrame:
    """SYN-H Monte Carlo dataset: seed = base_seed + 100003*sim_index (PLAN §7.3)."""
    seed = base_seed + 100003 * int(sim_index)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for i, n in enumerate(COVERAGE_TARGET_NS, start=1):
        rows += _rows_for_target(rng, f"SYN_H{i:02d}", n, COVERAGE_RHO)
    return _frame(rows)


def fixture_csv_bytes(df: pd.DataFrame) -> bytes:
    """Deterministic CSV bytes: sorted rows, %.10f floats, LF endings."""
    out = df.copy()
    sort_cols = [c for c in ["model_id", "run_id", "target_id", "pair_id"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    cols = [c for c in _COLUMNS if c in out.columns]
    buf = io.StringIO()
    out.to_csv(buf, index=False, columns=cols, float_format="%.10f", lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def write_fixture_csv(df: pd.DataFrame, path: str | Path) -> str:
    """Write fixture CSV bytes; returns the SHA-256 hex digest."""
    data = fixture_csv_bytes(df)
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


_GENERATORS = {
    "SYN-A-balanced": make_balanced,
    "SYN-B-unbalanced": make_unbalanced,
    "SYN-B2-two-target-17-123": make_two_target_17_123,
    "SYN-C-between-target-shift": make_between_target_shift,
    "SYN-D-label-transform": make_label_transform,
    "SYN-E-mw-correction": make_mw_correction,
    "SYN-F-missing-duplicate": make_invalid,
    "SYN-G-paired-model": make_paired_models,
}


def fixture_manifest() -> dict[str, Any]:
    """Manifest with seed, params, per-target n and CSV SHA-256 per fixture."""
    fixtures: dict[str, Any] = {}
    for name, gen in _GENERATORS.items():
        df, spec = gen()
        data = fixture_csv_bytes(df)
        per_target = (
            df.groupby("target_id").size().sort_index().to_dict()
            if "target_id" in df.columns else {}
        )
        fixtures[name] = {
            **spec.to_dict(),
            "rows": int(len(df)),
            "per_target_n": {str(k): int(v) for k, v in per_target.items()},
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return {"synthetic": True, "base_seed": BASE_SEED, "fixtures": fixtures}


_SAMPLE_FILES = {
    "synthetic_balanced.csv": make_balanced,
    "synthetic_unbalanced.csv": make_unbalanced,
    "synthetic_two_target_17_123.csv": make_two_target_17_123,
    "synthetic_between_target_shift.csv": make_between_target_shift,
    "synthetic_label_transform.csv": make_label_transform,
    "synthetic_mw_correction.csv": make_mw_correction,
    "synthetic_paired_models.csv": make_paired_models,
}


def generate_all_sample_data(out_dir: str | Path) -> dict[str, Any]:
    """Write sample_data CSVs + fixture_manifest.json; returns manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for filename, gen in _SAMPLE_FILES.items():
        df, _spec = gen()
        write_fixture_csv(df, out / filename)
    manifest = fixture_manifest()
    (out / "fixture_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
=== END FILE: src/affinityrepro/synthetic.py ===

=== START FILE: src/affinityrepro/manifest.py (sha256 66e59ca723739c8b91d46f1802c529ccd33fd54052ebb75fd08c8ab46cb2a8e0) ===
"""Reproducibility manifest (BOOK §7.5, §10.3, §11.3).

The manifest is the protocol receipt: input SHA-256, full config
snapshot, transform log, seed, software versions, inclusion counts
and inference metadata (UNKNOWN where not supplied, never inferred).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from typing import Any

from . import __version__
from .ingest import input_sha256
from .schema import AnalysisConfig, ValidationResult, merged_inference_metadata
from .transforms import TransformedData


def software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "affinityrepro": __version__}
    for pkg in ("numpy", "pandas", "scipy", "streamlit", "plotly"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "UNKNOWN"
    return versions


def build_manifest(file_bytes: bytes, validation: ValidationResult,
                   transformed: TransformedData | None, config: AnalysisConfig,
                   *, synthetic: bool = False,
                   versions: dict[str, str] | None = None) -> dict[str, Any]:
    """Assemble the reproducibility manifest dict."""
    # Inclusion counts reflect the frame that actually entered the
    # analysis: after a successful transform (drop_invalid exclusions
    # included), counts come from the transformed frame (R1 F6).
    if transformed is not None and transformed.ok:
        rows_used = int(len(transformed.df))
        rows_excluded = int(len(validation.excluded) + len(transformed.excluded))
        target_count = int(transformed.df["target_id"].nunique()) if rows_used else 0
        counts = transformed.df.groupby("target_id").size().sort_index() if rows_used else None
    else:
        rows_used = int(validation.rows_used)
        rows_excluded = int(len(validation.excluded))
        target_count = int(validation.target_count)
        counts = None
        if validation.clean_df is not None:
            counts = validation.clean_df.groupby("target_id").size().sort_index()
    target_n: dict[str, int] = {}
    if counts is not None:
        target_n = {str(k): int(v) for k, v in counts.items()}
    return {
        "input_sha256": input_sha256(file_bytes),
        "synthetic": bool(synthetic),
        "rows_input": int(validation.rows_input),
        "rows_used": rows_used,
        "rows_excluded": rows_excluded,
        "target_count": target_count,
        "target_n": target_n,
        "model_runs": [[m, r] for m, r in validation.model_runs],
        "config": config.to_dict(),
        "transform_log": list(transformed.log) if transformed is not None else [],
        "bootstrap_seed": int(config.bootstrap.seed),
        "software_versions": versions if versions is not None else software_versions(),
        "inference_metadata": merged_inference_metadata(config),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, no NaN."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _strip_generated_at(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_generated_at(v)
            for k, v in obj.items()
            if k not in {"generated_at", "result_fingerprint"}
        }
    if isinstance(obj, list):
        return [_strip_generated_at(v) for v in obj]
    return obj


def result_fingerprint(summary: dict[str, Any]) -> str:
    """SHA-256 of the canonical summary excluding generated_at fields.

    Same input + same config + same seed must produce the same
    fingerprint on re-run (BOOK §13.4).
    """
    return hashlib.sha256(canonical_json(_strip_generated_at(summary)).encode("utf-8")).hexdigest()
=== END FILE: src/affinityrepro/manifest.py ===

=== START FILE: src/affinityrepro/report.py (sha256 db04b52fbe9585d9138730396adfdc187fd1327a9912863eb03f205e3de0b5b6) ===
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
=== END FILE: src/affinityrepro/report.py ===
