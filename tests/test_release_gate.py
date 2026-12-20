"""Release-gate regression tests (R1 F10): license audit + network scan."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_license_detection_reads_classifiers():
    build = _load_script("build_release")
    # itsdangerous/Jinja2 carry the license only in Trove classifiers.
    assert build.license_for_package("itsdangerous") == "BSD-3-Clause"
    assert build.license_for_package("Jinja2") == "BSD-3-Clause"


def test_license_entry_uses_valid_spdx_ids():
    build = _load_script("build_release")
    assert build.license_entry("MIT") == {"license": {"id": "MIT"}}
    assert build.license_entry("Apache License 2.0") == {"license": {"name": "Apache License 2.0"}}
    assert build.license_entry("UNKNOWN") is None
    expr = build.license_entry("BSD-3-Clause AND MIT")
    assert expr == {"expression": "BSD-3-Clause AND MIT"}


def test_sbom_has_no_unknown_or_invalid_license_ids():
    build = _load_script("build_release")
    for name, _version in build.parse_lock():
        value = build.license_for_package(name)
        assert value != "UNKNOWN", name
        entry = build.license_entry(value)
        assert entry is not None, name
        if "license" in entry and "id" in entry["license"]:
            assert entry["license"]["id"] in build.SPDX_IDS, (name, value)


def test_no_network_scan_catches_from_imports(tmp_path):
    verify = _load_script("verify_release")
    src = tmp_path / "src" / "affinityrepro"
    src.mkdir(parents=True)
    (src / "evil.py").write_text("from requests import get\n\n\ndef f():\n    return get\n")
    (src / "evil2.py").write_text("import urllib.request\n")
    (src / "clean.py").write_text("import math\n\n\ndef f():\n    return math.pi\n")
    errors = verify.check_no_network(tmp_path)
    assert any("requests" in e for e in errors)
    assert any("urllib" in e for e in errors)
    assert not any("clean.py" in e for e in errors)
