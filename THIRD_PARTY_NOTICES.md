# Third-party notices

AffinityRepro itself is MIT-licensed (see `LICENSE`). The source
release does not vendor third-party code. Runtime and test
dependencies are installed from `requirements.lock`; their licenses
remain with their respective projects. Generated HTML reports inline
Plotly JavaScript from the installed `plotly` package at report
generation time (Plotly is MIT-licensed). Streamlit static assets are
served from the installed `streamlit` package and are not copied into
the source ZIP.

License values below were audited from installed distribution metadata
for the exact versions pinned in `requirements.lock`. SciPy is listed
as BSD-3-Clause; its binary distribution also carries bundled-component
notices (for example OpenBLAS/LAPACK) in the installed SciPy package.

| Package | Version | License | Role |
|---|---:|---|---|
| altair | 6.4.0 | BSD-3-Clause | transitive (via requirements.lock) |
| anyio | 4.16.0 | MIT | transitive (via requirements.lock) |
| attrs | 26.1.0 | MIT | transitive (via requirements.lock) |
| certifi | 2026.11.20 | MPL-2.0 | transitive (via requirements.lock) |
| charset-normalizer | 3.5.3 | MIT | transitive (via requirements.lock) |
| click | 8.5.1 | BSD-3-Clause | transitive (via requirements.lock) |
| h11 | 0.16.0 | MIT | transitive (via requirements.lock) |
| idna | 3.22 | BSD-3-Clause | transitive (via requirements.lock) |
| iniconfig | 2.3.1 | MIT | transitive (via requirements.lock) |
| itsdangerous | 2.2.0 | BSD-3-Clause | transitive (via requirements.lock) |
| Jinja2 | 3.1.6 | BSD-3-Clause | transitive (via requirements.lock) |
| jsonschema | 4.26.0 | MIT | transitive (via requirements.lock) |
| jsonschema-specifications | 2025.9.1 | MIT | transitive (via requirements.lock) |
| MarkupSafe | 3.0.4 | BSD-3-Clause | transitive (via requirements.lock) |
| narwhals | 2.31.0 | MIT | transitive (via requirements.lock) |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | direct runtime |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | transitive (via requirements.lock) |
| pandas | 3.1.2 | BSD-3-Clause | direct runtime |
| pillow | 13.0.0 | MIT-CMU | transitive (via requirements.lock) |
| plotly | 7.2.0 | MIT | direct runtime |
| pluggy | 1.7.0 | MIT | transitive (via requirements.lock) |
| protobuf | 7.37.1 | BSD-3-Clause | transitive (via requirements.lock) |
| pyarrow | 26.0.1 | Apache-2.0 | transitive (via requirements.lock) |
| pydeck | 0.9.4 | Apache-2.0 | transitive (via requirements.lock) |
| Pygments | 2.21.0 | BSD-2-Clause | transitive (via requirements.lock) |
| pytest | 9.2.0 | MIT | test |
| python-dateutil | 4.0.0 | BSD-3-Clause | transitive (via requirements.lock) |
| python-multipart | 0.0.37 | Apache-2.0 | transitive (via requirements.lock) |
| referencing | 0.37.0 | MIT | transitive (via requirements.lock) |
| requests | 2.34.2 | Apache-2.0 | transitive (via requirements.lock) |
| rpds-py | 2026.9.1 | MIT | transitive (via requirements.lock) |
| scipy | 1.18.1 | BSD-3-Clause | direct runtime |
| starlette | 1.11.2 | BSD-3-Clause | transitive (via requirements.lock) |
| streamlit | 1.68.0 | Apache-2.0 | direct runtime |
| typing_extensions | 4.16.0 | PSF-2.0 | transitive (via requirements.lock) |
| tzdata | 2026.6 | Apache-2.0 | transitive (via requirements.lock) |
| urllib3 | 2.8.1 | MIT | transitive (via requirements.lock) |
| uvicorn | 0.58.0 | BSD-3-Clause | transitive (via requirements.lock) |
| watchdog | 7.1.1 | Apache-2.0 | transitive (via requirements.lock) |
| websockets | 17.4 | BSD-3-Clause | transitive (via requirements.lock) |
