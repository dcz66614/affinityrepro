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
