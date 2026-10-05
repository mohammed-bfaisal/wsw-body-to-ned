"""Vendored-core drift test (copied from wsw-body-to-ned dist/core_vendor/test_vendor_drift.py).

Set VENDOR_DIR to the folder that holds VENDOR_MANIFEST.json and check_vendor.py, and PACKAGE_DIR to the vendored
package (for example src/<pkg>/_core). Fails if any vendored file differs from the upstream bundle.
"""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VENDOR_DIR = REPO / "src" / "CHANGE_ME_PKG" / "_core"          # holds VENDOR_MANIFEST.json + check_vendor.py
PACKAGE_DIR = VENDOR_DIR                                       # the vendored package itself


def test_vendored_core_has_not_drifted():
    spec = importlib.util.spec_from_file_location("check_vendor", VENDOR_DIR / "check_vendor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    problems = mod.check(VENDOR_DIR, PACKAGE_DIR)
    assert not problems, problems
