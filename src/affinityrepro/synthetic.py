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
