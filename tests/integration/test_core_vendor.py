"""dist/core_vendor (task 7.11): up to date, self-contained (isolated import from a temp dir under a new package
name), drift detection works, no imports outside the bundle, and it is committed (git ls-files)."""

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DIST = REPO / "dist" / "core_vendor"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ALLOWED_TOP = {"__future__", "numpy", "scipy", "matplotlib", "yaml", "satsim", "satsim_client", "json", "csv", "re",
               "hashlib", "struct", "dataclasses", "enum", "pathlib", "typing", "math"}


def _load_export():
    spec = importlib.util.spec_from_file_location("export_core", REPO / "scripts" / "export_core.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundle_up_to_date_with_src():
    assert _load_export().check() == [], "run: python scripts/export_core.py"


def test_manifest_contents():
    man = json.loads((DIST / "VENDOR_MANIFEST.json").read_text(encoding="utf-8"))
    assert man["schema"] == "wsw-vendor-manifest-v1" and man["core_version"] == "1.0.0"
    assert len(man["source_commit"]) == 40 and man["source_repo"] == "wsw-body-to-ned"
    core = [k for k in man["files"] if k.startswith("core/")]
    assert "core/quat.py" in core and "core/data/loaders.py" in core and "core/sim/trajectory.py" in core
    assert all(len(v["sha256"]) == 64 for v in man["files"].values())
    assert {"README.md", "check_vendor.py", "test_vendor_drift.py"} <= set(man["files"])


def test_only_relative_or_allowed_imports():
    for p in (DIST / "core").rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] in ALLOWED_TOP, f"{p.name}: import {a.name}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] in ALLOWED_TOP, f"{p.name}: from {node.module}"
            elif isinstance(node, ast.ImportFrom):
                assert "e07" not in (node.module or ""), f"{p.name}: experiment-specific import"


SMOKE = r"""
import sys
import numpy as np
from gyrodrift_like._core import quat as Q, frames as F, metrics as M, Quat, Convention
from gyrodrift_like._core.conventions import ConventionMismatchError
from gyrodrift_like._core.data.schema import ImuLog
from gyrodrift_like._core.data import loaders
from gyrodrift_like._core.sim.trajectory import generate
assert "bodyned" not in sys.modules, "bundle imported the source repo"
q = Q.from_axis_angle([0, 0, 1], np.pi / 2)
assert np.allclose(Q.rotate_active(q, [1, 0, 0]), [0, 1, 0])
s = Quat(*q).to(Convention.SHUSTER_SCALAR_LAST)
assert np.allclose(s.to(Convention.HAMILTON_SCALAR_FIRST).data, q)
try:
    Quat(*q) * s
    raise SystemExit("mixed conventions not refused")
except ConventionMismatchError:
    pass
e = Q.euler_zyx(Q.from_euler_zyx(0.1, np.pi / 2, 0.2))
assert e.singular.all()
g = F.predict_gravity_body(F.q_flu_enu_to_frd_ned(Q.IDENTITY))
log = generate(seed=1).log
assert log.source == "SYNTHETIC" and len(log) == 6000
print("SMOKE OK", np.round(g, 3).tolist())
"""


def test_isolated_import_from_temp_dir(tmp_path):
    pkg = tmp_path / "gyrodrift_like"
    shutil.copytree(DIST / "core", pkg / "_core")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    r = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(tmp_path)!r})\n" + SMOKE],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120, env=env, creationflags=NO_WINDOW)
    assert r.returncode == 0, r.stderr
    assert "SMOKE OK" in r.stdout


def test_check_vendor_detects_drift(tmp_path):
    dst = tmp_path / "_core"
    shutil.copytree(DIST / "core", dst)
    for f in ("VENDOR_MANIFEST.json", "check_vendor.py"):
        shutil.copy(DIST / f, dst / f)
    run = [sys.executable, str(dst / "check_vendor.py"), str(dst)]
    ok = subprocess.run(run, capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
    assert ok.returncode == 0 and "vendor OK" in ok.stdout, ok.stdout + ok.stderr
    # CRLF conversion is not drift
    p = dst / "metrics.py"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert subprocess.run(run, capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW).returncode == 0
    # an edit is
    p.write_text(p.read_text(encoding="utf-8") + "\n# local edit\n", encoding="utf-8")
    (dst / "extra.py").write_text("x = 1\n", encoding="utf-8")
    bad = subprocess.run(run, capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
    assert bad.returncode == 1 and "changed: core/metrics.py" in bad.stdout and "extra: core/extra.py" in bad.stdout


def test_rebuild_is_deterministic(tmp_path):
    ex = _load_export()
    ex.build(tmp_path / "v")
    a = json.loads((tmp_path / "v" / "VENDOR_MANIFEST.json").read_text())
    b = json.loads((DIST / "VENDOR_MANIFEST.json").read_text())
    assert a["files"] == b["files"] and a["core_tree_sha256"] == b["core_tree_sha256"]


def test_bundle_is_committed():
    if shutil.which("git") is None:
        pytest.skip("tool missing: git")
    r = subprocess.run(["git", "ls-files", "dist/core_vendor"], cwd=REPO, capture_output=True, text=True,
                       timeout=30, creationflags=NO_WINDOW)
    files = set(r.stdout.split())
    assert "dist/core_vendor/VENDOR_MANIFEST.json" in files and "dist/core_vendor/core/quat.py" in files
