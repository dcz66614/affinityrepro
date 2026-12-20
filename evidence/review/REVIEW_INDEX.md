# P057 AffinityRepro — REVIEW_INDEX

Coverage: 30 first-party files in 4 packs. Reviewer: read every file; check formulas against PROJECT_BOOK §7/§8, fail-closed states, privacy (no network/telemetry), UI labelling, and packaging. Report findings as P0/P1/P2/P3 with file:line evidence. P0/P1 must be zero to pass final review.

| File | Lines | SHA-256 | Requirement | Pack | Included |
|---|---:|---|---|---|---|
| pyproject.toml | 26 | 8f3f8ade70b16adfd1d8f33659ee1b93f73caf5ff664a4551917035fbbafd324 | BOOK §9.2 packaging | REVIEW_PACK_01.md | included |
| src/affinityrepro/__init__.py | 83 | 19e71fa00bde2be80611982a30aeea433e1c7df0521cd77bb32fe6928be30dff | BOOK §10 package API | REVIEW_PACK_01.md | included |
| src/affinityrepro/schema.py | 377 | 11601eb1827c2d5ddeb9295d341c9cce693be03336178d6c64effa766dbafdd8 | BOOK §6/§10 contracts | REVIEW_PACK_01.md | included |
| src/affinityrepro/ingest.py | 37 | 29687ef792ba15f29dc32ba76d50b21d72a8a2d722e329dcfc1e68e135775993 | BOOK §6/§10.2 load_table | REVIEW_PACK_01.md | included |
| src/affinityrepro/validate.py | 252 | 22486bc02fdd26ebece65f97c4796d1feb13357365c2cd59ea621dc3e34b05ce | BOOK §6.1/§6.2 validation | REVIEW_PACK_01.md | included |
| src/affinityrepro/transforms.py | 269 | 46c89b3aa5960790a10893f69c989c2a846aa39ba4fb577ec1b5af6e235666b5 | BOOK §7.4 transforms | REVIEW_PACK_01.md | included |
| src/affinityrepro/metrics.py | 190 | b1930d10bb44b920c6a00619931cd662a40704b2163e4142a0ba072dea727677 | BOOK §7.1/§7.3 metrics | REVIEW_PACK_01.md | included |
| src/affinityrepro/aggregation.py | 174 | b79ba355df9c6ada9dc31c4027415fec6695421d61fc737965fa83eeafcb12ef | BOOK §7.2 aggregation | REVIEW_PACK_01.md | included |
| src/affinityrepro/bootstrap.py | 498 | 2e141fcc7e46951f35326d86d2a0d4551304e81c8a7d79f3547bc9398f4818e4 | BOOK §8 bootstrap | REVIEW_PACK_02.md | included |
| src/affinityrepro/synthetic.py | 327 | 2ad08ab5c1fdd8d2ccbd9d509149c625704c6ac7524b42c3a6f907c5f9dcfc24 | BOOK §11.1 synthetic fixtures | REVIEW_PACK_02.md | included |
| src/affinityrepro/manifest.py | 97 | 66e59ca723739c8b91d46f1802c529ccd33fd54052ebb75fd08c8ab46cb2a8e0 | BOOK §7.5/§11.3 manifest | REVIEW_PACK_02.md | included |
| src/affinityrepro/report.py | 338 | db04b52fbe9585d9138730396adfdc187fd1327a9912863eb03f205e3de0b5b6 | BOOK §11 report/export | REVIEW_PACK_02.md | included |
| src/affinityrepro/ui/__init__.py | 1 | 47aff8008cee6c5eec48d05a31d4e01d8a00755d235fd165383ef05f0b766d3f | BOOK §5 UI | REVIEW_PACK_03.md | included |
| src/affinityrepro/ui/app.py | 308 | 7db4581647eaed6d01c3d0ee79d5878eb363dacac0bbef22ce7a2a3157788124 | BOOK §5/§9.3 Streamlit UI | REVIEW_PACK_03.md | included |
| src/affinityrepro/ui/charts.py | 199 | 71819be1cc6b5956bcda62286975981818606d07c73f84398276873bc5b9af4a | BOOK §5.3 charts | REVIEW_PACK_03.md | included |
| scripts/verify_release.py | 218 | 9bcde9fa314c9d447a5e0bf91fbf04724e81c0e4c9e3b3d6feccbe4a6e221ca5 | PLAN §12 release gate | REVIEW_PACK_03.md | included |
| scripts/build_release.py | 418 | a1ec2d6e22c379c0378f0ca277735f13d55c3f5c83b39cfd2fdd2b7aa8356aab | PLAN T014 release packaging | REVIEW_PACK_03.md | included |
| tests/oracle.py | 145 | 6ff7434f5540926c02d39df6c7d6613c5a0f8e0edbad357918ef74b3b999324d | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_aggregation.py | 179 | acd0b0954b2579b0d97334910bbfb162cdb26db54dc2bab4cc366f83b12af3cf | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_bootstrap.py | 295 | 10d27b1edb70230c2a54738c594bf085c586c52785f8431611228e7738b1ba1b | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_bootstrap_coverage.py | 68 | 30f8871911a6d6f58174b26818b3c9dff69776e0f91b2a6541c3052ab2b8a589 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_e2e.py | 114 | 02ee5394f6554397da2e1d232e402569053bceec55c683cf45895527f6108203 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_ingest_validate.py | 373 | e0ca3f9f3bf59475e7b3835b7a10f99defccdb69e1ac6dc08d45ae482937bc95 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_metrics.py | 149 | 766ee3346c391b92ad1e33909f52641550ffb8fad86538a17cafb8dd231ee6c2 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_oracle_cases.py | 149 | 9258d3505c8cfcf1aed3a6129064119d92d92f291db0da4e06d61a03c9866da2 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_release_gate.py | 56 | 64c54faa881490078143e0e122211aeade5355091e79464e3247f1507a52de49 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_report.py | 211 | 3b5820ab344884cb173580fd432591755e7d96a57f0bfaf4d7ca6c2feaf2f525 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_reproducibility.py | 106 | c5a1cd206aa39cc4d2403c810525a5eb1acd7cc7e2177a07f4675469b45be9dd | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_transforms.py | 256 | c16c80640a20907b548de0123177a385c685060be75399a1a7b0dcca79419312 | tests (PLAN §7) | REVIEW_PACK_04.md | included |
| tests/test_ui_flow.py | 208 | 40e618bfaa50d478503360af52fd2150e64270f2edc741470104d03c168dc1d9 | tests (PLAN §7) | REVIEW_PACK_04.md | included |

Test evidence: evidence/test_logs/coverage_summary.json, evidence/test_logs/performance.json, evidence/test_logs/offline_check.txt, evidence/test_logs/full_suite_builder.log, evidence/test_logs/clean_env_full_suite.log, and evidence/review/T013_FINDINGS.md.
