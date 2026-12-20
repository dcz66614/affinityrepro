# AffinityRepro metric protocol

This document states the implemented statistical protocol for
`affinityrepro.report/v1`. It mirrors PROJECT_BOOK §7 and §8. Where a
displayed example in the frozen book conflicts with a frozen formula, the
formula governs; the known §11.2 example discrepancy is recorded in
`docs/LIMITATIONS.md`.

## Analysis order

1. Load CSV/TSV bytes as text-typed cells and record the input SHA-256.
2. Validate columns, IDs, numeric finiteness, unique keys, label consistency,
   molecular-weight requirements, and MVP scale limits.
3. Apply the explicitly selected label and prediction transforms.
4. Compute per-target metrics and pooled metrics for each
   `(model_id, run_id)` group.
5. Aggregate per-target Pearson values into macro, n-weighted, and Fisher-z
   target means.
6. Run the selected bootstrap with a fixed seed.
7. Emit a report and reproducibility manifest. The result fingerprint is the
   SHA-256 of canonical report JSON after removing `generated_at` and
   `result_fingerprint` fields.

Invalid input produces `INPUT_INVALID`; transform-domain failure under the
selected policy produces `TRANSFORM_INVALID`. Neither state is a partial
numeric pass.

## Validation and inclusion policy

The unique key is `(model_id, run_id, target_id, pair_id)`. The same
`(target_id, pair_id)` may appear under multiple models/runs only if the
experimental label is identical; otherwise the report records
`LABEL_CONFLICT` and paired comparison is blocked.

- `strict` is the default. Any row-level problem blocks analysis.
- `drop_invalid` is explicit opt-in. Invalid rows are excluded and each
  exclusion records row, target/pair when available, and reason code.
  Duplicate keys keep the first occurrence. Under `drop_invalid`, a label
  conflict blocks paired comparison only; scale-limit violations still block.
- Scale limits are evaluated on validated rows: at most 50,000 rows, 200
  targets, and 5 model/run combinations. Exceeding a limit is an explicit
  error, never a truncation.

## Transforms

Transforms are selected by the user and recorded in the transform log.
Coefficients are never fitted.

| Transform | Formula | Domain / notes |
|---|---|---|
| `identity` | `x` | Preserves the declared input unit unless an explicit output unit is supplied. |
| `log10` | `log10(x)` | Requires `x > 0`; output unit `log10[<input unit>]` when known. |
| `negative_log10` | `-log10(x)` | Requires `x > 0`; output unit `-log10[<input unit>]` when known (a distinct scale from `log10[...]`). |
| `pIC50_from_M` | `-log10(x[M])` | Requires `x > 0`; output unit `pIC50`. |
| `pIC50_from_uM` | `6 - log10(x[uM])` | Requires `x > 0`; output unit `pIC50`. |
| `pIC50_from_nM` | `9 - log10(x[nM])` | Requires `x > 0`; output unit `pIC50`. |
| `affine` | `a*x + b` | Requires explicit finite user-supplied `a` and `b`; constants are not fitted. Output unit is the declared `output_unit`; with no declaration only the identity map (a=1, b=0) preserves the input unit — any other affine map yields UNKNOWN so the units gate cannot pass silently. |
| `boltz2_mw_v1` | `1.03525938*pred - 0.59992683*MW^0.3 + 2.83288489` | Prediction side only; off by default; requires finite `molecular_weight > 0`; output unit `log10[uM]` unless explicitly overridden. |

Log-family domain violations use `LOG_NON_POSITIVE`. In strict mode they
block the transform stage. In `drop_invalid` mode the affected rows are
excluded with recorded reasons. If no valid rows remain, the transform stage
fails with `NO_VALID_ROWS`.

MAE and RMSE are computed only when the effective transformed label unit and
prediction unit are equal and not `UNKNOWN`. Otherwise their status is
`UNITS_MISMATCH` and no numeric error is reported.

## Per-target and pooled metrics

For one target with transformed predictions `x_i` and labels `y_i`:

- Pearson r is the usual product-moment correlation. It requires `n >= 3`,
  finite values, and non-constant input on both sides. `n < 3` gives
  `INSUFFICIENT_N`; non-finite input gives `NON_FINITE_INPUT`; a side whose
  values are all exactly equal (detected before centering, so non-dyadic
  constants such as 0.1 are caught) gives `CONSTANT_INPUT`. A tiny floating-point
  overshoot within `1e-12` of ±1 is normalized to ±1; larger values are not
  clipped into validity by the point metric.
- Kendall tau-b uses SciPy's tau-b statistic. It also requires `n >= 3`,
  finite values, and non-constant input.
- MAE is `mean(|x_i - y_i|)` and RMSE is `sqrt(mean((x_i - y_i)^2))` for
  `n >= 1`, subject to the units gate above.
- Sample-size warnings are attached to Pearson results: `LOW_N_STRONG` for
  `n < 10`, `LOW_N_CAUTION` for `10 <= n < 30`, and no low-n warning for
  `n >= 30`.

Pooled Pearson/Kendall/MAE/RMSE concatenate all pairs in the model/run group.
Pooled Pearson is a pair-level statistic. It is never labelled as a target
average.

## Target aggregation

Let valid targets be those whose per-target Pearson status is `OK`. Invalid
targets are listed in `excluded_targets` with their Pearson status.

- **Macro target mean**: `mean(r_t)` over valid targets. Each valid target
  has weight `1 / T_valid`.
- **N-weighted target mean**: `sum(n_t * r_t) / sum(n_t)` over valid
  targets. Each valid target has weight `n_t / sum(n_t)`.
- **Fisher-z weighted mean**: for eligible targets with `n_t > 3` and
  `|r_t| < 1`, compute `z = sum((n_t - 3) * atanh(r_t)) / sum(n_t - 3)` and
  report `tanh(z)`. Weights are `(n_t - 3) / sum(n_t - 3)`. If any valid
  target has `|r_t| >= 1`, the Fisher-z aggregate is `UNDEFINED_BOUNDARY`
  with no value; boundary correlations are never silently clipped. This
  conservative scope includes a valid boundary target even when its `n_t`
  would make it ineligible by the `n_t > 3` rule.
- If there are no valid targets, target means report `NO_VALID_TARGETS`.
  If Fisher-z has valid targets but none eligible and no boundary target,
  it also reports `NO_VALID_TARGETS` with exclusion accounting.

Aggregate results include `n_targets_valid`, `n_targets_excluded`,
`n_pairs`, and per-target weights for valued aggregates.

## Bootstrap

Bootstrap resamples are bounded to 500–5000. Intervals are percentile
intervals at level `1 - alpha` from a fixed-seed NumPy Generator. The same
input, config, and seed reproduce the same interval and distribution hash.

### Target-stratified pair bootstrap

Pairs are resampled with replacement inside each observed target. The target
set and each `n_t` stay fixed. Per-target CIs, pooled Pearson CI, macro CI,
n-weighted CI, and Fisher-z CI are reported. Interpretation:
`conditional_on_observed_targets`. This interval does not generalize to a
new target population.

### Target-cluster bootstrap

Targets are resampled with replacement; each drawn target instance is its
own cluster. Per-target CIs are not reported for this method. If fewer than
5 targets are available, aggregate CIs are `CLUSTER_CI_UNAVAILABLE`. With
5–9 targets, CIs may be computed but carry `FEW_CLUSTERS_WARN`.
Interpretation: `target_population_exploratory`.

### Paired bootstrap

Paired comparison uses the common `(target_id, pair_id)` pairs shared by the
first two sorted model/run groups. One shared pair-index draw per target is
applied to both models, so model deltas are paired on identical resampled
pairs. The report includes common-pair counts, unmatched counts, point
deltas, and delta CIs for pooled Pearson, macro, n-weighted, and Fisher-z.
Interpretation: `paired_conditional_on_observed_targets`. If labels conflict
for a common pair, paired bootstrap returns `LABEL_CONFLICT` and no delta CI.

### Invalid replicates

A replicate statistic is invalid when its Pearson denominator is undefined,
when no valid target remains for an aggregate, or when Fisher-z encounters a
boundary replicate. If more than 10% of replicates are invalid for a
statistic, the CI status is `CI_UNRELIABLE` and `ci_low`/`ci_high` are null.
The valid fraction is still reported.

## Scenarios

Scenario comparison runs multiple named configs on the same input bytes.
The first scenario is the baseline. For each model and aggregation, the row
reports the scenario value, status, and `delta_vs_baseline` (scenario value
minus baseline value, or null when either side has no value). Scenario runs
compute aggregates without bootstrap unless the caller runs a full analysis
separately.

## Manifest and fingerprint

The reproducibility manifest records input SHA-256, synthetic flag, row and
target counts, per-target validated counts, model/run list, full config
snapshot, transform log, bootstrap seed, software versions, and inference
metadata. Missing inference metadata values are `UNKNOWN`; they are never
inferred from predictions or file names.

`result_fingerprint` hashes canonical JSON with sorted keys and compact
separators after removing every `generated_at` and `result_fingerprint`
field. Re-running the same input and config must reproduce the fingerprint.
