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
