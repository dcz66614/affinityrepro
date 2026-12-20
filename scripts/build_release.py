"""Build P057 AffinityRepro RC2 release artifacts deterministically.

Outputs:
- THIRD_PARTY_NOTICES.md (dependency license audit from requirements.lock)
- release/SBOM.cdx.json (CycloneDX-style component inventory)
- evidence/review/REVIEW_INDEX.md + REVIEW_PACK_*.md (byte-verbatim source)
- SOURCE_MANIFEST.csv (path, bytes, sha256 for every ZIP entry)
- release/P057-affinityrepro-1.0.0-rc2.zip (deterministic ZIP)
- SHA256SUMS.txt (ZIP, manifest, SBOM)

The ZIP scope is the source release: product source, tests, scripts, docs,
sample data, and compact evidence (handoffs, logs, review packs). Generated
HTML screenshot snapshots stay in evidence/screenshots/ and the Drive
evidence archive; they are not duplicated into the source ZIP.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = ROOT / "release"
ZIP_NAME = "P057-affinityrepro-1.0.0-rc2.zip"
ZIP_PATH = RELEASE_DIR / ZIP_NAME
MANIFEST_PATH = ROOT / "SOURCE_MANIFEST.csv"
SUMS_PATH = ROOT / "SHA256SUMS.txt"
SBOM_PATH = RELEASE_DIR / "SBOM.cdx.json"
NOTICES_PATH = ROOT / "THIRD_PARTY_NOTICES.md"
ZIP_DATE = (1980, 1, 1, 0, 0, 0)

DIRECT_RUNTIME = {"numpy", "pandas", "scipy", "streamlit", "plotly"}
TEST_ONLY = {"pytest"}

LICENSE_OVERRIDES = {
    # SciPy's distribution metadata carries the full BSD text plus bundled
    # component notices; the SciPy project license is BSD-3-Clause.
    "scipy": "BSD-3-Clause",
}

# SPDX identifiers accepted as SBOM license "id" values; anything else is
# emitted as a license "name" (CycloneDX allows both, but "id" must be a
# valid SPDX identifier).
SPDX_IDS = {
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0",
    "MIT", "MIT-CMU", "MPL-2.0", "PSF-2.0", "Zlib",
}

# Trove "License :: ..." classifiers mapped to SPDX identifiers. The
# locked set's BSD-classifier packages (itsdangerous, Jinja2 — Pallets
# projects) ship BSD-3-Clause LICENSE files.
CLASSIFIER_LICENSES = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
}

# Free-text License field values normalized to SPDX identifiers.
LICENSE_TEXT_NORMALIZED = {
    "Apache License 2.0": "Apache-2.0",
    "Apache Software License": "Apache-2.0",
    "MIT License": "MIT",
    "BSD License": "BSD-3-Clause",
}

REVIEW_REQUIREMENTS = {
    "pyproject.toml": "BOOK §9.2 packaging",
    "src/affinityrepro/__init__.py": "BOOK §10 package API",
    "src/affinityrepro/schema.py": "BOOK §6/§10 contracts",
    "src/affinityrepro/ingest.py": "BOOK §6/§10.2 load_table",
    "src/affinityrepro/validate.py": "BOOK §6.1/§6.2 validation",
    "src/affinityrepro/transforms.py": "BOOK §7.4 transforms",
    "src/affinityrepro/metrics.py": "BOOK §7.1/§7.3 metrics",
    "src/affinityrepro/aggregation.py": "BOOK §7.2 aggregation",
    "src/affinityrepro/bootstrap.py": "BOOK §8 bootstrap",
    "src/affinityrepro/synthetic.py": "BOOK §11.1 synthetic fixtures",
    "src/affinityrepro/manifest.py": "BOOK §7.5/§11.3 manifest",
    "src/affinityrepro/report.py": "BOOK §11 report/export",
    "src/affinityrepro/ui/__init__.py": "BOOK §5 UI",
    "src/affinityrepro/ui/app.py": "BOOK §5/§9.3 Streamlit UI",
    "src/affinityrepro/ui/charts.py": "BOOK §5.3 charts",
    "scripts/verify_release.py": "PLAN §12 release gate",
    "scripts/build_release.py": "PLAN T014 release packaging",
}

REVIEW_PACKS = {
    "REVIEW_PACK_01.md": [
        "pyproject.toml",
        "src/affinityrepro/__init__.py",
        "src/affinityrepro/schema.py",
        "src/affinityrepro/ingest.py",
        "src/affinityrepro/validate.py",
        "src/affinityrepro/transforms.py",
        "src/affinityrepro/metrics.py",
        "src/affinityrepro/aggregation.py",
    ],
    "REVIEW_PACK_02.md": [
        "src/affinityrepro/bootstrap.py",
        "src/affinityrepro/synthetic.py",
        "src/affinityrepro/manifest.py",
        "src/affinityrepro/report.py",
    ],
    "REVIEW_PACK_03.md": [
        "src/affinityrepro/ui/__init__.py",
        "src/affinityrepro/ui/app.py",
        "src/affinityrepro/ui/charts.py",
        "scripts/verify_release.py",
        "scripts/build_release.py",
    ],
    "REVIEW_PACK_04.md": sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("*.py")
    ),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def parse_lock() -> list[tuple[str, str]]:
    packages: list[tuple[str, str]] = []
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==", 1)
        packages.append((name, version))
    return packages


def license_for_package(name: str) -> str:
    key = name.lower()
    if key in LICENSE_OVERRIDES:
        return LICENSE_OVERRIDES[key]
    try:
        metadata = importlib.metadata.metadata(name)
    except importlib.metadata.PackageNotFoundError:
        return "UNKNOWN"
    expression = metadata.get("License-Expression")
    if expression:
        return " ".join(expression.split())
    # Classifier metadata carries the license for packages whose License
    # field is empty (itsdangerous, Jinja2) — read it before giving up.
    for classifier in metadata.get_all("Classifier") or []:
        if classifier in CLASSIFIER_LICENSES:
            return CLASSIFIER_LICENSES[classifier]
    license_text = metadata.get("License") or ""
    compact = " ".join(license_text.split())
    if not compact:
        return "UNKNOWN"
    if compact in LICENSE_TEXT_NORMALIZED:
        return LICENSE_TEXT_NORMALIZED[compact]
    if len(compact) <= 120:
        return compact
    if "Apache License" in compact:
        return "Apache-2.0"
    if "MIT License" in compact:
        return "MIT"
    if "BSD" in compact:
        return "BSD-3-Clause"
    return "UNKNOWN"


def package_role(name: str) -> str:
    key = name.lower()
    if key in DIRECT_RUNTIME:
        return "direct runtime"
    if key in TEST_ONLY:
        return "test"
    return "transitive (via requirements.lock)"


def write_notices(packages: list[tuple[str, str]]) -> None:
    lines = [
        "# Third-party notices",
        "",
        "AffinityRepro itself is MIT-licensed (see `LICENSE`). The source",
        "release does not vendor third-party code. Runtime and test",
        "dependencies are installed from `requirements.lock`; their licenses",
        "remain with their respective projects. Generated HTML reports inline",
        "Plotly JavaScript from the installed `plotly` package at report",
        "generation time (Plotly is MIT-licensed). Streamlit static assets are",
        "served from the installed `streamlit` package and are not copied into",
        "the source ZIP.",
        "",
        "License values below were audited from installed distribution metadata",
        "for the exact versions pinned in `requirements.lock`. SciPy is listed",
        "as BSD-3-Clause; its binary distribution also carries bundled-component",
        "notices (for example OpenBLAS/LAPACK) in the installed SciPy package.",
        "",
        "| Package | Version | License | Role |",
        "|---|---:|---|---|",
    ]
    for name, version in packages:
        lines.append(f"| {name} | {version} | {license_for_package(name)} | {package_role(name)} |")
    lines.append("")
    NOTICES_PATH.write_text("\n".join(lines), encoding="utf-8")


def license_entry(license_value: str) -> dict[str, object] | None:
    """CycloneDX license entry with a valid SPDX id, or None if UNKNOWN.

    Expressions are kept only when every token is a known SPDX id;
    single values that are not SPDX ids are emitted as license names
    rather than invalid ids.
    """
    if license_value == "UNKNOWN":
        return None
    if " AND " in license_value or " OR " in license_value:
        tokens = [t.strip("()") for t in license_value.replace("(", " ").replace(")", " ").split()
                  if t not in {"AND", "OR", "WITH"}]
        if tokens and all(t in SPDX_IDS for t in tokens):
            return {"expression": license_value}
        return {"license": {"name": license_value}}
    if license_value in SPDX_IDS:
        return {"license": {"id": license_value}}
    return {"license": {"name": license_value}}


def write_sbom(packages: list[tuple[str, str]]) -> None:
    components = []
    for name, version in packages:
        license_value = license_for_package(name)
        component: dict[str, object] = {
            "type": "library",
            "name": name,
            "version": version,
            "purl": f"pkg:pypi/{name.lower()}@{version}",
            "properties": [{"name": "affinityrepro:role", "value": package_role(name)}],
        }
        entry = license_entry(license_value)
        if entry is not None:
            component["licenses"] = [entry]
        components.append(component)
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "affinityrepro",
                "version": "1.0.0rc2",
                "licenses": [{"license": {"id": "MIT"}}],
            },
            "tools": [{"vendor": "P057", "name": "build_release.py", "version": "1.0.0"}],
        },
        "components": components,
    }
    SBOM_PATH.parent.mkdir(parents=True, exist_ok=True)
    SBOM_PATH.write_text(json.dumps(sbom, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_review_packs() -> list[tuple[str, int, str, str, str]]:
    out_dir = ROOT / "evidence" / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, int, str, str, str]] = []
    for pack, files in REVIEW_PACKS.items():
        chunks = [
            f"# {pack} — P057 AffinityRepro source review pack\n\n"
            "Byte-verbatim first-party source. Each file is wrapped in "
            "START/END markers with its SHA-256.\n"
        ]
        for rel in files:
            data = (ROOT / rel).read_bytes()
            digest = sha256_bytes(data)
            text = data.decode("utf-8")
            line_count = text.count("\n") + (0 if text.endswith("\n") else 1)
            requirement = REVIEW_REQUIREMENTS.get(rel, "tests (PLAN §7)")
            rows.append((rel, line_count, digest, requirement, pack))
            chunks.append(f"\n=== START FILE: {rel} (sha256 {digest}) ===\n")
            chunks.append(text if text.endswith("\n") else text + "\n")
            chunks.append(f"=== END FILE: {rel} ===\n")
        (out_dir / pack).write_text("".join(chunks), encoding="utf-8")

    index = [
        "# P057 AffinityRepro — REVIEW_INDEX",
        "",
        f"Coverage: {len(rows)} first-party files in {len(REVIEW_PACKS)} packs. "
        "Reviewer: read every file; check formulas against PROJECT_BOOK §7/§8, "
        "fail-closed states, privacy (no network/telemetry), UI labelling, and "
        "packaging. Report findings as P0/P1/P2/P3 with file:line evidence. "
        "P0/P1 must be zero to pass final review.",
        "",
        "| File | Lines | SHA-256 | Requirement | Pack | Included |",
        "|---|---:|---|---|---|---|",
    ]
    for rel, line_count, digest, requirement, pack in rows:
        index.append(f"| {rel} | {line_count} | {digest} | {requirement} | {pack} | included |")
    index.append(
        "\nTest evidence: evidence/test_logs/coverage_summary.json, "
        "evidence/test_logs/performance.json, evidence/test_logs/offline_check.txt, "
        "evidence/test_logs/full_suite_builder.log, "
        "evidence/test_logs/clean_env_full_suite.log, and "
        "evidence/review/T013_FINDINGS.md.\n"
    )
    (out_dir / "REVIEW_INDEX.md").write_text("\n".join(index), encoding="utf-8")
    return rows


def release_files() -> list[str]:
    files: set[str] = set()

    def add(rel: str) -> None:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"release file missing: {rel}")
        files.add(rel)

    def add_glob(pattern: str) -> None:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                files.add(str(path.relative_to(ROOT)))

    for rel in (
        ".gitignore",
        ".streamlit/config.toml",
        "pyproject.toml",
        "requirements.lock",
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "RELEASE_NOTES.md",
    ):
        add(rel)
    add_glob("docs/*.md")
    add_glob("src/affinityrepro/**/*.py")
    add_glob("tests/*.py")
    add_glob("scripts/*.py")
    add_glob("sample_data/*")
    add_glob("evidence/*.md")
    add_glob("evidence/handoffs/*.md")
    add_glob("evidence/test_logs/*")
    add_glob("evidence/review/*.md")

    excluded_parts = {"__pycache__", ".pytest_cache"}
    cleaned = []
    for rel in sorted(files):
        parts = Path(rel).parts
        if excluded_parts.intersection(parts):
            continue
        if any(part.endswith(".egg-info") for part in parts):
            continue
        if rel in {"SOURCE_MANIFEST.csv", "SHA256SUMS.txt"}:
            continue
        cleaned.append(rel)
    return cleaned


def build_zip_bytes(rel_paths: list[str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in sorted(rel_paths):
            info = zipfile.ZipInfo(rel, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, (ROOT / rel).read_bytes())
    return buffer.getvalue()


def write_manifest(rel_paths: list[str]) -> None:
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["path", "bytes", "sha256"])
        for rel in sorted(rel_paths):
            data = (ROOT / rel).read_bytes()
            writer.writerow([rel, len(data), sha256_bytes(data)])


def write_sums() -> None:
    entries = [
        (ZIP_PATH, f"release/{ZIP_NAME}"),
        (MANIFEST_PATH, "SOURCE_MANIFEST.csv"),
        (SBOM_PATH, "release/SBOM.cdx.json"),
    ]
    lines = [f"{sha256_file(path)}  {rel}" for path, rel in entries]
    SUMS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    packages = parse_lock()
    write_notices(packages)
    write_sbom(packages)
    review_rows = write_review_packs()
    files = release_files()
    write_manifest(files)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    zip_bytes = build_zip_bytes(files)
    ZIP_PATH.write_bytes(zip_bytes)
    write_sums()
    summary = {
        "zip": f"release/{ZIP_NAME}",
        "zip_sha256": sha256_bytes(zip_bytes),
        "zip_bytes": len(zip_bytes),
        "zip_files": len(files),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "sbom_sha256": sha256_file(SBOM_PATH),
        "review_files": len(review_rows),
        "packages": len(packages),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
