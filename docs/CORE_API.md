# AffinityRepro core API

The supported programmatic entry point is `affinityrepro.report.run_analysis`.
Lower-level functions are importable for tests and advanced local workflows,
but report consumers should prefer the `affinityrepro.report/v1` dictionary
returned by `run_analysis`.

## Configuration

```python
from affinityrepro.schema import AnalysisConfig, BootstrapConfig, TransformSpec
```

### `TransformSpec`

Fields:

- `name`: one of `identity`, `log10`, `negative_log10`, `pIC50_from_M`,
  `pIC50_from_uM`, `pIC50_from_nM`, `affine`, `boltz2_mw_v1`.
- `params`: tuple of `(key, value)` pairs. `affine` requires exactly
  `(("a", ...), ("b", ...))`; other transforms take no params.
- `output_unit`: explicit output unit, or `UNKNOWN` to use the transform's
  effective-unit rule.

Methods: `param(key, default=None)`, `to_dict()`, `from_dict(d)`.

### `BootstrapConfig`

Fields:

- `method`: `target_stratified_pair`, `target_cluster`, or `paired`.
- `resamples`: integer 500–5000.
- `seed`: non-negative integer.
- `alpha`: float in `(0, 1)`; intervals are percentile intervals at
  `1 - alpha`.

Methods: `to_dict()`, `from_dict(d)`.

### `AnalysisConfig`

Key fields:

- Column mapping: `target_col`, `pair_col`, `label_col`, `prediction_col`,
  `model_col`, `run_col`, `mw_col`.
- Transforms: `label_transform`, `prediction_transform`.
- Declared input units: `label_unit`, `prediction_unit`.
- Inclusion policy: `missing_policy` (`strict` or `drop_invalid`).
- Requested aggregation names: `aggregations`.
- Bootstrap settings: `bootstrap`.
- Inference metadata overrides: `inference_metadata` as `(key, value)` pairs;
  missing keys are filled with `UNKNOWN` in the manifest.

`AnalysisConfig.to_dict()` returns the `affinityrepro.config/v1` snapshot.
`AnalysisConfig.from_dict(d)` reconstructs a config from that snapshot.
`boltz2_mw_v1` is rejected on the label side.

## Pipeline

```python
from affinityrepro.report import run_analysis, run_scenarios, scenario_rows, write_report_bundle
```

### `run_analysis(file_bytes, config, *, synthetic=False, run_bootstrap_flag=True)`

Runs ingest → validate → transform → aggregate → bootstrap → manifest.
Returns `(report, bootstraps)` where `report` is a JSON-serializable
`affinityrepro.report/v1` dict and `bootstraps` maps model keys (or
`"paired"`) to `BootstrapResult` objects for charting.

Report statuses:

- `OK`: validation and transforms succeeded; model results are present.
- `INPUT_INVALID`: load or validation failed closed; inspect
  `report["validation"]`.
- `TRANSFORM_INVALID`: validation succeeded but transform-domain rules
  blocked analysis; inspect `report["transform_errors"]` and
  `report["transform_excluded"]`.

Important report fields:

- `schema`, `status`, `dataset`, `config`, `validation`, `transform_log`,
  `models`, `warnings`, `manifest`, `result_fingerprint`.
- `models["<model_id>/<run_id>"]["aggregate"]`: per-target metrics, pooled
  metrics, `macro_r`, `n_weighted_r`, `fisher_z_r`, target counts, excluded
  targets, and weights.
- `models["<model_id>/<run_id>"]["bootstrap"]`: method, interpretation,
  status, aggregate CIs, per-target CIs when applicable, warnings,
  distribution hash, and paired info when applicable.
- `paired_bootstrap`: present when `config.bootstrap.method == "paired"` and
  bootstrap execution was enabled.

### `run_scenarios(file_bytes, scenarios, *, synthetic=False)`

Runs aggregate-only analyses for `(name, AnalysisConfig)` pairs and returns
`(reports, rows)`. The first scenario is the baseline for
`delta_vs_baseline`.

### `scenario_rows(reports)`

Flattens `(name, report)` pairs into rows with `scenario`, `model`,
`aggregation`, `value`, `status`, and `delta_vs_baseline`.

### `write_report_bundle(report, out_dir, scenarios=None, bootstraps=None)`

Writes and returns paths for:

- `summary.json`
- `reproducibility_manifest.json`
- `per_target_metrics.csv`
- `scenario_comparison.csv`
- `report.html`

The bundle does not include the raw input CSV.

## Lower-level functions

### Ingest and validation

- `affinityrepro.ingest.input_sha256(file_bytes) -> str`
- `affinityrepro.ingest.load_table(file_bytes, delimiter=None) -> pandas.DataFrame`
  Loads CSV/TSV bytes as string-typed cells. Raises `ValueError` for empty or
  headerless input.
- `affinityrepro.validate.validate_table(df, config) -> ValidationResult`
  Returns `ok`, `clean_df`, `errors`, `warnings`, `excluded`, row/target
  counts, model/run list, label conflicts, and `paired_comparison_blocked`.

### Transforms

- `affinityrepro.transforms.effective_output_unit(spec, input_unit) -> str`
- `affinityrepro.transforms.apply_transform(values, spec, mw=None)`
  Returns `(out, bad_mask, error_code)`.
- `affinityrepro.transforms.apply_transforms(clean_df, config) -> TransformedData`
  Adds `label_t` and `prediction_t`, records the transform log, and applies
  strict/drop-invalid domain handling.

### Metrics and aggregation

- `affinityrepro.metrics.pearson_r(x, y) -> MetricValue`
- `affinityrepro.metrics.kendall_tau_b(x, y) -> MetricValue`
- `affinityrepro.metrics.mae(x, y) -> MetricValue`
- `affinityrepro.metrics.rmse(x, y) -> MetricValue`
- `affinityrepro.metrics.compute_metrics(df, config, model_id=..., run_id=...)`
  Computes per-target and pooled metrics for one transformed model/run frame.
- `affinityrepro.aggregation.macro_mean(valid_targets)`
- `affinityrepro.aggregation.n_weighted_mean(valid_targets)`
- `affinityrepro.aggregation.fisher_z_mean(valid_targets, n_excluded_invalid=0)`
- `affinityrepro.aggregation.aggregate_targets(metric_result, config)`
- `affinityrepro.aggregation.aggregate_all(transformed_df, config)`

`MetricValue` fields are `value`, `n`, `status`, and `warning_codes`.
`AggregateValue` fields are `value`, `status`, `n_targets_valid`,
`n_targets_excluded`, `n_pairs`, and `weights`.

### Bootstrap

- `affinityrepro.bootstrap.run_bootstrap(df, config, model_id=None, run_id=None)`
  Dispatches by `config.bootstrap.method`. For non-paired methods, pass one
  model/run group or use `run_analysis` to iterate groups. For paired method,
  the transformed frame should contain the model/run groups to compare.
- `affinityrepro.bootstrap.run_paired_bootstrap(df, config, seed=None)`
  Computes paired deltas on common pairs and refuses label conflicts.

`BootstrapResult.to_dict()` serializes CIs and metadata but excludes raw
replicate arrays. Replicates remain available on the object for charting.

### Manifest

- `affinityrepro.manifest.build_manifest(file_bytes, validation, transformed, config, synthetic=False)`
- `affinityrepro.manifest.canonical_json(obj)`
- `affinityrepro.manifest.result_fingerprint(summary)`
- `affinityrepro.manifest.software_versions()`

### Synthetic fixtures

`affinityrepro.synthetic` provides deterministic fixture generators
`make_balanced`, `make_unbalanced`, `make_two_target_17_123`,
`make_between_target_shift`, `make_label_transform`, `make_mw_correction`,
`make_invalid`, `make_paired_models`, plus `fixture_csv_bytes`,
`fixture_manifest`, and `generate_all_sample_data`. Fixture CSV bytes are
sorted and formatted deterministically for byte-for-byte reproducibility.

### Charts

`affinityrepro.ui.charts` provides Plotly figure builders:
`forest_figure`, `scatter_figure`, `scatter_small_multiples`,
`bootstrap_figure`, `scenario_figure`, and `n_contribution_figure`. Figure
titles name the aggregation/method and units; undefined targets remain
visible in the forest plot with their status text.

## Status and warning codes

Metric/bootstrap statuses include `OK`, `INSUFFICIENT_N`, `CONSTANT_INPUT`,
`NON_FINITE_INPUT`, `UNDEFINED_BOUNDARY`, `NO_VALID_TARGETS`,
`UNITS_MISMATCH`, `CI_UNRELIABLE`, `CLUSTER_CI_UNAVAILABLE`,
`LABEL_CONFLICT`, and `NOT_COMPUTED`.

Warning codes include `LOW_N_STRONG`, `LOW_N_CAUTION`, `FEW_CLUSTERS_WARN`,
and `CONDITIONAL_ON_TARGETS`.

Validation and transform issue codes are documented in
`docs/DATA_SCHEMA.md` and `docs/METRIC_PROTOCOL.md`.
