# AffinityRepro limitations and interpretation notes

AffinityRepro is a protocol-sensitivity lab for already-produced affinity
predictions. It helps compare aggregation and transform choices; it does not
validate a model, repair a benchmark, or prove that one protocol is
scientifically correct for a new dataset.

## Statistical limits

- **Bootstrap is conditional.** Resampling existing prediction/label pairs is
  not model re-inference and does not include model-training variance,
  assay-repeat variance, compound-selection bias, or target-selection bias
  unless those factors are represented in the input design.
- **Stratified pair CIs condition on observed targets.** The
  `target_stratified_pair` interval answers: "with these targets and these
  per-target sample sizes, how unstable is the statistic under pair
  resampling?" It is not a target-population interval.
- **Cluster CIs are exploratory.** The `target_cluster` method resamples
  targets, but with few targets the interval is fragile. Below 5 targets no
  cluster CI is reported; with 5–9 targets the report warns
  `FEW_CLUSTERS_WARN`. Even with more targets, targets are treated as
  exchangeable clusters, which may be false across assay families or protein
  classes.
- **Paired deltas are common-pair deltas.** Paired bootstrap compares the
  first two sorted model/run groups on shared `(target_id, pair_id)` pairs.
  Unmatched pairs are counted but do not enter the paired delta. A paired CI
  that excludes zero supports a difference on those common pairs under the
  stated transforms; it is not a universal model ranking.
- **Small targets remain small.** `LOW_N_STRONG` and `LOW_N_CAUTION` are
  warnings, not corrections. A target with very few pairs can have an
  unstable Pearson value even when its status is `OK`.
- **Constant means all values exactly equal.** Pearson/Kendall report
  `CONSTANT_INPUT` when every value on a side is exactly equal, detected
  before centering so non-dyadic constants (e.g. 0.1) cannot slip through
  floating-point rounding. Near-constant but not exactly constant data can still produce
  a defined correlation; users should inspect scatter plots and per-target
  sample sizes before interpreting such values.
- **Fisher-z boundary handling is conservative.** If any valid target has
  `|r_t| >= 1`, Fisher-z reports `UNDEFINED_BOUNDARY` instead of clipping or
  dropping that target silently. This includes a boundary target whose
  `n_t <= 3` would otherwise be ineligible for Fisher-z weighting.
- **Units are user-declared.** The tool does not infer whether labels are
  IC50, Ki, pIC50, log10[uM], or another scale. Wrong unit declarations can
  make MAE/RMSE meaningless; the units gate only checks declared consistency
  after transforms.
- **Transforms are explicit, not fitted.** Affine constants and the
  `boltz2_mw_v1` preset are protocol choices. The MW preset is a Boltz-2-style
  post-processing formula supplied as an opt-in scenario; RC2 does not claim
  it is the correct correction for other models or for a particular paper
  table.
- **Coverage evidence is synthetic.** The 500-simulation coverage gate used a
  fixed synthetic bivariate-normal design with known macro estimand. It checks
  implementation behavior under that design; it is not a guarantee of nominal
  coverage for heavy-tailed, clustered, censored, or assay-heterogeneous real
  data.

## Data and product limits

- MVP scale limits are 50,000 validated rows, 200 targets, and 5 model/run
  combinations. The limits are counted after validation, so under
  `drop_invalid` a target whose rows are all invalid does not count toward
  the target limit. Inputs above the limits must be split by the user.
- The tool accepts CSV/TSV-style tables through the local UI/API. It does not
  connect to assay databases, model servers, or cloud storage.
- The UI is a local Streamlit app bound to `127.0.0.1`. It is not a
  multi-user service and has no authentication layer.
- RC2 was verified on Linux x86_64 with Python 3.12.3. Windows behavior is
  `WINDOWS_NOT_TESTED` for this release candidate.
- Screenshot evidence for RC2 consists of standalone HTML chart snapshots and
  Streamlit AppTest/server smoke evidence, not desktop-browser captures.

## Known specification erratum

PROJECT_BOOK §11.2 contains an illustrative JSON example whose pooled Pearson
value does not follow the frozen §7.2A pooled definition for the §6.3 sample.
Under §7.2A, the pooled value is `0.75` (`sxy = 3`, `sxx = syy = 4`). The
implementation and tests follow the formula definition, not the illustrative
JSON number. Macro and n-weighted values in that example agree with the
formula result.

## Review-status note

T013 independent review attempted heterogeneous-model routes first. Those
routes were unavailable in the build environment (rate-limit/empty-response
failures recorded in `evidence/review/T013_FINDINGS.md`), so T013 was
completed as an adversarial coordinator self-review with automated oracle,
coverage, performance, offline, and release gates. Findings F1–F4 were fixed
with regression tests; F5 documentation clarifications are reflected in this
file, `docs/METRIC_PROTOCOL.md`, and `docs/DATA_SCHEMA.md`. External
independence for RC2 rests on the final Gemini review (R1 returned FAIL;
RC2 fixes its findings for R2 re-examination in the same conversation).

## Prior-art gate note

The S0 gate verdict was `CLEAR` on a verifiable-code basis: the publicly
readable Boltz PR #231 `affinity-eval` snapshot did not simultaneously
implement target-aware aggregation, explicit transforms, stratified bootstrap,
and a reproducible protocol receipt/manifest. A private successor repository
mentioned in the removal commit was not accessible, so that sub-item remains
`NOT_VERIFIED`; it was not treated as evidence of absence. See
`evidence/prior_art_matrix.md`.
