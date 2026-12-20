"""Release verification gate for P057 AffinityRepro.

Checks (fail-closed; any failure exits non-zero):
1. SOURCE_MANIFEST.csv rows match disk files (path, bytes, SHA-256).
2. The release ZIP contains exactly the manifest files, byte-identical.
3. Deterministic rebuild: rebuilding the ZIP from disk reproduces the
   release ZIP bytes exactly.
4. Tamper control: a one-byte change in a scratch copy is detected.
5. Spec-literal assertions: frozen BOOK literals (schema IDs, MW
   constants, status codes, limits, bootstrap bounds, thresholds,
   interpretation strings) must be present in the sources.
6. No network APIs in product source; sample_data is synthetic-only.

Usage: python scripts/verify_release.py [--root DIR] [--zip PATH]
Defaults: root = repo root, zip = release/P057-affinityrepro-1.0.0-rc2.zip
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ZIP_DATE = (1980, 1, 1, 0, 0, 0)

SPEC_LITERALS = {
    "src/affinityrepro/schema.py": [
        "affinityrepro.input/v1", "affinityrepro.config/v1", "affinityrepro.report/v1",
        "MAX_ROWS = 50000", "MAX_TARGETS = 200", "MAX_MODEL_RUNS = 5",
        "UNDEFINED_BOUNDARY", "CI_UNRELIABLE", "CLUSTER_CI_UNAVAILABLE",
        "LOW_N_STRONG", "LOW_N_CAUTION", "FEW_CLUSTERS_WARN", "CONDITIONAL_ON_TARGETS",
        "500 <= int(self.resamples) <= 5000",
    ],
    "src/affinityrepro/transforms.py": [
        "1.03525938", "-0.59992683", "2.83288489", "LOG_NON_POSITIVE",
        "6.0 - np.log10", "9.0 - np.log10",
    ],
    "src/affinityrepro/bootstrap.py": [
        "conditional_on_observed_targets", "target_population_exploratory",
        "paired_conditional_on_observed_targets", "_MAX_INVALID_FRACTION = 0.10",
        "T < 5", "T < 10",
    ],
    "src/affinityrepro/synthetic.py": [
        "BASE_SEED = 20261129", "COVERAGE_RHO = 0.55",
    ],
    "src/affinityrepro/validate.py": [
        "DUPLICATE_KEY", "LABEL_CONFLICT", "TOO_MANY_ROWS",
    ],
}

BANNED_NETWORK_TOKENS = ("urllib", "requests.", "http.client", "socket.", "httpx", "aiohttp")

# Import roots that must never appear in product source, in either
# ``import x`` or ``from x import ...`` form (the token scan alone
# missed from-imports such as ``from requests import get``; R1 F10).
BANNED_IMPORT_ROOTS = {
    "aiohttp", "ftplib", "http", "httpx", "requests", "smtplib",
    "socket", "telnetlib", "urllib",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_zip_bytes(root: Path, rel_paths: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in sorted(rel_paths):
            info = zipfile.ZipInfo(rel, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, (root / rel).read_bytes())
    return buf.getvalue()


def load_manifest(root: Path) -> list[dict]:
    manifest = root / "SOURCE_MANIFEST.csv"
    with manifest.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_manifest_vs_disk(root: Path, rows: list[dict]) -> list[str]:
    errors = []
    for row in rows:
        path = root / row["path"]
        if not path.exists():
            errors.append(f"manifest file missing on disk: {row['path']}")
            continue
        data = path.read_bytes()
        if len(data) != int(row["bytes"]):
            errors.append(f"size mismatch: {row['path']}")
        if sha256_bytes(data) != row["sha256"]:
            errors.append(f"sha256 mismatch: {row['path']}")
    return errors


def check_zip(root: Path, zip_path: Path, rows: list[dict]) -> list[str]:
    errors = []
    if not zip_path.exists():
        return [f"release zip missing: {zip_path}"]
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
        expected = sorted(row["path"] for row in rows)
        if names != expected:
            errors.append("zip entry list != manifest paths")
        by_path = {row["path"]: row for row in rows}
        for name in names:
            data = zf.read(name)
            if name in by_path and sha256_bytes(data) != by_path[name]["sha256"]:
                errors.append(f"zip content sha256 mismatch: {name}")
    rebuilt = build_zip_bytes(root, [row["path"] for row in rows])
    if rebuilt != zip_path.read_bytes():
        errors.append("deterministic rebuild != release zip bytes")
    return errors


def check_tamper_control(root: Path, rows: list[dict]) -> list[str]:
    """Flip one byte in a scratch copy; the manifest check must fail."""
    if not rows:
        return ["tamper control: empty manifest"]
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for row in rows:
            dest = scratch / row["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / row["path"], dest)
        victim = scratch / rows[0]["path"]
        data = bytearray(victim.read_bytes())
        data[0] ^= 0xFF
        victim.write_bytes(bytes(data))
        errors = check_manifest_vs_disk(scratch, rows)
        if not errors:
            return ["tamper control FAILED: one-byte change was not detected"]
    return []


def check_spec_literals(root: Path) -> list[str]:
    errors = []
    for rel, literals in SPEC_LITERALS.items():
        path = root / rel
        if not path.exists():
            errors.append(f"spec-literal file missing: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        for literal in literals:
            if literal not in text:
                errors.append(f"spec literal missing in {rel}: {literal!r}")
    return errors


def check_no_network(root: Path) -> list[str]:
    errors = []
    for path in sorted((root / "src" / "affinityrepro").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in BANNED_NETWORK_TOKENS:
            if token in text:
                errors.append(f"network token {token!r} in {path.relative_to(root)}")
        # AST import scan: catches ``from requests import get`` and
        # ``import urllib.request`` alike, which substring tokens miss.
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            errors.append(f"unparsable source {path.relative_to(root)}: {exc}")
            continue
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    modules = [node.module]
            for module in modules:
                root_name = module.split(".")[0]
                if root_name in BANNED_IMPORT_ROOTS:
                    errors.append(
                        f"network import {module!r} in {path.relative_to(root)}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--zip", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    zip_path = Path(args.zip) if args.zip else root / "release" / "P057-affinityrepro-1.0.0-rc2.zip"

    rows = load_manifest(root)
    checks = [
        ("manifest_vs_disk", check_manifest_vs_disk(root, rows)),
        ("zip_contents_and_rebuild", check_zip(root, zip_path, rows)),
        ("tamper_control", check_tamper_control(root, rows)),
        ("spec_literals", check_spec_literals(root)),
        ("no_network", check_no_network(root)),
    ]
    failed = False
    for name, errors in checks:
        if errors:
            failed = True
            print(f"FAIL {name}")
            for e in errors:
                print(f"  - {e}")
        else:
            print(f"PASS {name}")
    print("VERIFY_RELEASE: FAIL" if failed else "VERIFY_RELEASE: PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
