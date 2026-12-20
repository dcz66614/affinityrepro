# P057 AffinityRepro — 亲和复现实验台

AffinityRepro is a local, offline analysis tool for affinity-evaluation
protocol sensitivity. It takes already-produced predictions, experimental
labels, target IDs and pair IDs, then shows how the conclusion changes when
the same pairs are summarized as pooled Pearson, per-target Pearson, macro
(equal-weight) target mean, n-weighted target mean, or Fisher-z weighted
mean. Bootstrap intervals make the resampling unit explicit: pairs within
observed targets, targets as clusters, or paired model deltas on common
pairs.

The tool is designed for protocol review, not for training or running an
affinity model. It does not infer missing units, fit calibration constants,
silently drop invalid rows, or relabel pooled Pearson as a target average.

## What it computes

- Input validation for `affinityrepro.input/v1` CSV/TSV tables with unique
  key `(model_id, run_id, target_id, pair_id)`.
- Explicit label/prediction transforms: identity, log10, negative log10,
  pIC50 from M/uM/nM, user-supplied affine constants, and the optional
  prediction-side `boltz2_mw_v1` molecular-weight preset (off by default).
- Per-target Pearson r, Kendall tau-b, MAE and RMSE with explicit statuses.
  MAE/RMSE are valued only when transformed label and prediction units are
  declared consistent.
- Five distinct aggregation views: pooled Pearson, per-target Pearson,
  macro target mean, n-weighted target mean, and Fisher-z weighted mean.
- Bootstrap confidence intervals with three labelled interpretations:
  `conditional_on_observed_targets`, `target_population_exploratory`, and
  `paired_conditional_on_observed_targets`.
- Reproducible exports: `summary.json`, `per_target_metrics.csv`,
  `scenario_comparison.csv`, `reproducibility_manifest.json`, and a
  standalone offline `report.html`. Raw user CSV is not included by default.

## Quick start

Python 3.11+ is required. The release evidence was produced on Python
3.12.3 / Linux x86_64. Windows was not tested for RC2.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
python -m streamlit run src/affinityrepro/ui/app.py
```

The Streamlit configuration binds to `127.0.0.1` and disables browser usage
statistics. Open the local URL printed by Streamlit, choose a synthetic
fixture or upload a CSV/TSV file, review validation results, set units and
transforms explicitly, then run the analysis and download the report bundle.

## Core API example

```python
from pathlib import Path

from affinityrepro.report import run_analysis, write_report_bundle
from affinityrepro.schema import AnalysisConfig, BootstrapConfig

data = Path("sample_data/synthetic_balanced.csv").read_bytes()
config = AnalysisConfig(
    label_unit="pIC50",
    prediction_unit="pIC50",
    bootstrap=BootstrapConfig(method="target_stratified_pair", resamples=2000, seed=20261129),
)
report, bootstraps = run_analysis(data, config, synthetic=True)
paths = write_report_bundle(report, "out", bootstraps=bootstraps)
print(report["status"], report["result_fingerprint"])
print(paths)
```

See `docs/CORE_API.md` for the public functions and result structures,
`docs/DATA_SCHEMA.md` for the frozen input/config/report contracts,
`docs/METRIC_PROTOCOL.md` for formulas and status semantics, and
`docs/LIMITATIONS.md` for interpretation limits.

## Input format

Required columns are `target_id`, `pair_id`, `label`, and `prediction`.
Optional columns are `model_id`, `run_id`, and `molecular_weight`. Column
names can be remapped in `AnalysisConfig`. The default missing-data policy is
`strict`: row-level problems block analysis and are listed. `drop_invalid`
must be selected explicitly; every excluded row is recorded. A label conflict
for the same `(target_id, pair_id)` blocks paired comparison; under
`drop_invalid` it does not by itself block single-model analysis.

MVP scale limits are explicit and fail closed: 50,000 rows, 200 targets, and
5 model/run combinations after validation. Larger inputs should be split
before analysis; the tool never truncates silently.

## Privacy and offline behavior

AffinityRepro runs locally. Product source contains no network client calls,
telemetry, upload path, or external report assets. The HTML report inlines
Plotly assets so it can be opened offline. User data stays in process memory
and in files the user explicitly downloads. The bundled sample data are
synthetic fixtures generated from fixed seeds.

## Verification

```bash
python -m pytest -q
python -m compileall -q src
python -m pip check
python scripts/verify_release.py
```

Release evidence is stored under `evidence/`, including the S0 prior-art
matrix, environment record, task handoffs, coverage and performance logs,
offline checks, screenshots as standalone HTML chart snapshots, and the T013
review findings. The release gate checks the source manifest against disk
and ZIP contents, rebuilds the ZIP deterministically, runs a one-byte tamper
control, asserts frozen spec literals, and scans product source for network
APIs.

## Release files

- `release/P057-affinityrepro-1.0.0-rc2.zip` — deterministic source release.
- `SOURCE_MANIFEST.csv` — path, byte count and SHA-256 for every ZIP entry.
- `SHA256SUMS.txt` — SHA-256 sums for the ZIP, manifest and SBOM.
- `release/SBOM.cdx.json` — CycloneDX-style component inventory.
- `THIRD_PARTY_NOTICES.md` — dependency license audit for `requirements.lock`.
- `evidence/review/REVIEW_INDEX.md` and `REVIEW_PACK_*.md` — byte-verbatim
  first-party source packs for independent final review.

## License

MIT. See `LICENSE`. Third-party dependencies keep their own licenses; see
`THIRD_PARTY_NOTICES.md`.
