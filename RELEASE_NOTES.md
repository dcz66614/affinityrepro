# P057 AffinityRepro 1.0.0-rc2 release notes

Release candidate for independent final review (R2). RC2 fixes every
finding from the R1 final review (FAIL: 3 P0, 2 P1, 6 P2, 1 P3) with
regression tests that fail on the RC1 code. This RC is a local, offline
protocol-sensitivity tool for affinity evaluation: it compares pooled,
per-target, macro, n-weighted, and Fisher-z Pearson summaries under
explicit transforms and labelled bootstrap resampling units.

## RC2 changes (R1 findings)

- **F1 (P0)** Pearson constancy is detected by exact equality before
  centering, so non-dyadic constants (0.1, 0.3, …) report
  `CONSTANT_INPUT` instead of a fabricated correlation. The test oracle
  received the same fix.
- **F2 (P0)** Bootstrap replicates use centered two-pass statistics with
  exact per-resample constancy detection. Constant resamples are invalid
  (NaN) replicates, large-offset inputs no longer suffer catastrophic
  cancellation, and pooled replicates use a Chan parallel combine.
- **F3 (P0)** `negative_log10` output unit is `-log10[...]` (distinct
  from `log10[...]`); an affine map with no declared output unit
  preserves the input unit only for the identity map, so the MAE/RMSE
  units gate cannot pass on a silently rescaled axis.
- **F4 (P1)** The UI always renders the bootstrap status, warnings
  (including `FEW_CLUSTERS_WARN`), and CI table, so
  `CLUSTER_CI_UNAVAILABLE` is visible when no replicates exist;
  per-target `LOW_N_CAUTION` warnings and report-level warnings are
  rendered.
- **F5 (P1)** The label transform dropdown no longer offers the
  prediction-only `boltz2_mw_v1` preset.
- **F6 (P2)** Dataset/manifest row counts, exclusions, and per-target n
  reflect post-transform exclusions under `drop_invalid`.
- **F7 (P2)** Blank or non-numeric `molecular_weight` cells are enforced
  only when the MW preset requires them.
- **F8 (P2)** Bootstrap CIs preserve the point metric's undefined status
  (e.g. Fisher-z `UNDEFINED_BOUNDARY`) instead of overwriting it with
  `NO_VALID_TARGETS`.
- **F9 (P2)** The invalid-input UI offers `report.html` for download,
  and the HTML report renders validation/transform error and exclusion
  details plus report warnings.
- **F10 (P2)** License detection reads Trove classifier metadata
  (itsdangerous/Jinja2 now resolve to BSD-3-Clause); SBOM license
  entries use valid SPDX ids only; the no-network release scan adds an
  AST import check that catches from-imports.
- **F11 (P2)** Fisher-z `n_pairs` counts only eligible targets
  (`n_t > 3`, `|r| < 1`).
- **F12 (P3)** Non-finite affine coefficients are rejected; pIC50
  transforms block on declared-unit contradictions and warn on
  undeclared units; log transforms warn on UNKNOWN units. Regression
  tests were added for T013 F2/F3/F4.

## Included

- Streamlit UI bound to `127.0.0.1` with usage statistics disabled.
- Core API pipeline: ingest → validate → transform → aggregate → bootstrap →
  manifest/report export.
- Explicit transforms including pIC50 unit conversions, user-supplied affine
  constants, and the opt-in prediction-side `boltz2_mw_v1` preset.
- Fail-closed validation and metric statuses; no silent row dropping, unit
  inference, boundary clipping, or pooled/target-average relabelling.
- Reproducible JSON/CSV/HTML exports with a protocol manifest and result
  fingerprint.
- Deterministic synthetic fixtures SYN-A..H under `sample_data/`.
- Independent pure-Python oracle tests, Monte Carlo coverage gate,
  performance evidence, offline checks, and T013 review findings.

## Gate summary

- S0 prior-art gate: `CLEAR` on verifiable code. The readable Boltz PR #231
  `affinity-eval` snapshot did not simultaneously implement all four
  differentiating capabilities. A private successor repository mentioned in
  the removal commit remains `NOT_VERIFIED` and is not treated as absence
  evidence.
- S1 schema/fixtures: PASS.
- S2 metrics/transforms/aggregation: PASS, including the BOOK §11.2 pooled
  example erratum handled by following the §7.2A formula.
- S3 bootstrap/oracle/coverage: PASS. Coverage figures are re-measured
  for RC2 in `evidence/test_logs/` (RC1 gate: macro 0.966, n-weighted
  0.934, pooled 0.942 in the 500-simulation gate).
- S4 manifest/UI/charts: PASS.
- S5 integration/review/release: E2E, performance evidence, offline
  server smoke, T013 findings F1–F4 fixed with regression tests, F5
  documentation clarifications included; R1 final-review findings
  F1–F12 fixed in RC2 as listed above.

Final full-suite and clean-environment logs are recorded in
`evidence/test_logs/full_suite_builder.log` and
`evidence/test_logs/clean_env_full_suite.log`. The release gate is
`scripts/verify_release.py`.

## Packaging

- `release/P057-affinityrepro-1.0.0-rc2.zip` is built deterministically by
  `scripts/build_release.py` (sorted entries, fixed ZIP timestamps).
- `SOURCE_MANIFEST.csv` lists every ZIP entry with byte count and SHA-256.
- `SHA256SUMS.txt` covers the ZIP, manifest, and SBOM.
- `release/SBOM.cdx.json` inventories the pinned dependency set.
- `THIRD_PARTY_NOTICES.md` records the dependency license audit.
- Review packs under `evidence/review/` contain byte-verbatim first-party
  source with START/END markers for final review.
- Generated HTML screenshot snapshots remain under `evidence/screenshots/`
  and in the Drive evidence archive; they are not duplicated into the source
  ZIP.

## Known limits

Windows is `WINDOWS_NOT_TESTED` for RC2. Bootstrap intervals are conditional
on the stated resampling unit and observed predictions; they are not model
re-inference repeats. See `docs/LIMITATIONS.md` for the full interpretation
limits, the Fisher-z boundary scope, the exact-equality constant rule,
and the T013 review-route disclosure.
