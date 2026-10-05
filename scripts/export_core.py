"""Build dist/core_vendor/ — the copy-in bundle of bodyned.core for wsw-gyro-drift (E8), wsw-sensor-fusion (E9) and
wsw-rate-estimation (E10). Repos never import each other: they COPY this folder.

    python scripts/export_core.py              # (re)build dist/core_vendor/
    python scripts/export_core.py --check      # exit 1 if dist/core_vendor/ is out of date with src/bodyned/core

Output (deterministic: no timestamps, LF line endings, so a rebuild of unchanged sources is byte-identical):

    dist/core_vendor/
      core/                     the package (relative imports only; rename it freely, e.g. src/<pkg>/_core/)
      VENDOR_MANIFEST.json      sha256 + size of every file (LF-normalised), core version, source repo + commit
      check_vendor.py           standalone drift checker the consumer copies along
      test_vendor_drift.py      ready-made pytest for the consumer repo
      README.md                 how to copy, check and update
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "bodyned" / "core"
DIST = REPO / "dist" / "core_vendor"
SCHEMA = "wsw-vendor-manifest-v1"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def sha256_lf(path: Path) -> str:
    """sha256 of the file with CRLF normalised to LF (so git autocrlf in a consumer repo is not 'drift')."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def core_files() -> list[Path]:
    return sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)


def core_version() -> str:
    for line in (SRC / "__init__.py").read_text(encoding="utf-8").splitlines():
        if line.startswith("CORE_VERSION"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("CORE_VERSION not found in core/__init__.py")


def git(*args: str) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=30,
                           creationflags=NO_WINDOW)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


CHECK_VENDOR = '''"""Drift check for a vendored copy of wsw-body-to-ned's core (copied from dist/core_vendor/check_vendor.py).

    python check_vendor.py <folder holding VENDOR_MANIFEST.json> [<package folder>]

The package folder defaults to <folder>/core when it exists (upstream bundle), else <folder> itself
(consumer layout, manifest copied into src/<pkg>/_core).

Exit 0 when every file listed in the manifest exists with the recorded sha256 (CRLF normalised to LF) and no
extra .py file is present; exit 1 with a list of differences otherwise. Fixes go to wsw-body-to-ned first; then
re-copy the bundle (never edit the vendored files in place).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OWN_FILES = {"check_vendor.py", "test_vendor_drift.py"}


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest()


def check(manifest_dir, package_dir=None) -> list:
    manifest_dir = Path(manifest_dir)
    man = json.loads((manifest_dir / "VENDOR_MANIFEST.json").read_text(encoding="utf-8"))
    if package_dir:
        pkg = Path(package_dir)
    elif (manifest_dir / man.get("package_dir", "core")).is_dir():
        pkg = manifest_dir / man.get("package_dir", "core")      # the upstream bundle layout
    else:
        pkg = manifest_dir                                          # consumer layout: manifest inside the package
    problems = []
    for rel, info in man["files"].items():
        if not rel.startswith("core/"):
            continue
        p = pkg / rel[len("core/"):]
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif sha256_lf(p) != info["sha256"]:
            problems.append(f"changed: {rel}")
    listed = {rel[len("core/"):] for rel in man["files"] if rel.startswith("core/")}
    for p in sorted(pkg.rglob("*.py")):
        if "__pycache__" in p.parts or (p.parent == pkg and p.name in OWN_FILES):
            continue
        rel = p.relative_to(pkg).as_posix()
        if rel not in listed:
            problems.append(f"extra: core/{rel}")
    return problems


if __name__ == "__main__":
    probs = check(*sys.argv[1:3]) if len(sys.argv) > 1 else check(Path(__file__).parent)
    for p in probs:
        print(p)
    print("vendor OK" if not probs else f"vendor DRIFT: {len(probs)} problem(s)")
    sys.exit(1 if probs else 0)
'''

TEST_TEMPLATE = '''"""Vendored-core drift test (copied from wsw-body-to-ned dist/core_vendor/test_vendor_drift.py).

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
'''


def readme(version: str, commit: str, n_files: int) -> str:
    return f"""# core_vendor — bodyned.core {version}, the shared maths for WSW E7-E10

Built by `wsw-body-to-ned/scripts/export_core.py` from `src/bodyned/core` (source commit recorded in
`VENDOR_MANIFEST.json`). {n_files} Python files. This bundle is the contract between wsw-body-to-ned (E7) and
wsw-gyro-drift (E8), wsw-sensor-fusion (E9) and wsw-rate-estimation (E10). The repos never import each other:
they COPY this folder.

## What is inside (`core/`)

| module | content |
|---|---|
| `conventions.py` | `Convention` (BNO055 Hamilton scalar-first; scipy scalar-last; Shuster/JPL scalar-last as in 42, generic_adcs, COTS-Star-Tracker; GUNNS/Trick left-handed), `Quat` wrapper that refuses mixed conventions, `convert` |
| `quat.py` | normalise, conjugate, multiply, `rotate_active` / `rotate_passive`, DCM <-> quaternion, Euler for all 12 sequences with a GUNNS-style singular flag, slerp, angle between, exp/log map, first-order and exact rate integration |
| `frames.py` | ENU <-> NED, FLU <-> FRD, the BNO055 (chip FLU -> ENU magnetic) to FRD -> NED re-expression, `predict_gravity_body`, gravity constants |
| `metrics.py` | summary statistics (mean, RMS, p95, max), vector residuals, attitude error, worst/median/spread for sweeps |
| `plotting.py` | headless matplotlib helpers (lazy import) |
| `data/schema.py` | canonical BNO055-shaped IMU log (`ImuLog`), units, frames, source labels TWIN / REPLAY / REAL / SYNTHETIC |
| `data/loaders.py` | CSV and JSON-lines loaders/writers with tolerant column mapping and unit conversion, units sidecar |
| `data/satsim_loader.py` | OPTIONAL satsim access at BNO055 register level (private in-process twin scenarios, HAL devices, read-only shared-twin peek); satsim imported lazily |
| `sim/trajectory.py` | pure-Python BNO055-like streams for scripted motion (hover, forward, yaw sweep, pitch ramp), static poses, pitch sweeps (SIMULATED) |

Dependencies: numpy (required); scipy, matplotlib, PyYAML (optional, imported where used); satsim (optional).
Only relative imports are used inside `core/`, so the folder can be renamed. Conventions are documented in
`core/conventions.py` and `core/frames.py`; the BNO055 sign trap is explained in wsw-body-to-ned
`docs/E7_FRAME_CONVENTIONS.md` (the BNO055 quaternion is chip -> ENU w.r.t. magnetic north; the gravity register
points UP, like the accelerometer).

## How a sibling repo copies it

PowerShell, from the sibling repo root (example for wsw-gyro-drift, package `gyrodrift`):

```
$src = "..\\wsw-body-to-ned\\dist\\core_vendor"
Remove-Item -Recurse -Force src\\gyrodrift\\_core -ErrorAction SilentlyContinue
Copy-Item -Recurse "$src\\core" src\\gyrodrift\\_core
Copy-Item "$src\\VENDOR_MANIFEST.json","$src\\check_vendor.py" src\\gyrodrift\\_core\\
Copy-Item "$src\\test_vendor_drift.py" tests\\test_vendor_drift.py     # then set CHANGE_ME_PKG = gyrodrift
python src\\gyrodrift\\_core\\check_vendor.py src\\gyrodrift\\_core       # prints "vendor OK"
```

Then import it as `from gyrodrift._core import quat, frames` (or `from ._core import ...` inside the package).
`check_vendor.py` skips itself and the drift-test template when they sit next to the package files.

## Rules

- Never edit the vendored files. Fixes go to wsw-body-to-ned first (with a test), then re-export and re-copy.
- The drift test fails if a vendored file changes; hashes are of LF-normalised content (git autocrlf is fine).
- Results move between repos only as files (for example E8's `drift_rate.json`), never as imports.
- Data produced with `sim/` is SIMULATED; with `data/satsim_loader.py` it is TWIN; label it so.
"""


def build(out: Path = DIST) -> dict:
    files = core_files()
    if out.exists():
        shutil.rmtree(out)
    (out / "core").mkdir(parents=True)
    entries = {}
    for p in files:
        rel = p.relative_to(SRC).as_posix()
        dst = out / "core" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        entries[f"core/{rel}"] = {"sha256": sha256_lf(dst), "bytes": dst.stat().st_size}
    (out / "check_vendor.py").write_text(CHECK_VENDOR, encoding="utf-8", newline="\n")
    (out / "test_vendor_drift.py").write_text(TEST_TEMPLATE, encoding="utf-8", newline="\n")
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "src/bodyned/core"))
    tree = hashlib.sha256("".join(f"{k}:{v['sha256']}\n" for k, v in sorted(entries.items())).encode()).hexdigest()
    version = core_version()
    (out / "README.md").write_text(readme(version, commit, len(files)), encoding="utf-8", newline="\n")
    for extra in ("check_vendor.py", "test_vendor_drift.py", "README.md"):
        entries[extra] = {"sha256": sha256_lf(out / extra), "bytes": (out / extra).stat().st_size}
    manifest = {"schema": SCHEMA, "name": "bodyned.core", "core_version": version,
                "source_repo": "wsw-body-to-ned", "source_path": "src/bodyned/core",
                "source_commit": commit or "unknown", "source_dirty": dirty, "core_tree_sha256": tree,
                "package_dir": "core", "python_requires": ">=3.11",
                "dependencies": {"required": ["numpy"], "optional": ["scipy", "matplotlib", "PyYAML", "satsim"]},
                "consumers": ["wsw-gyro-drift", "wsw-sensor-fusion", "wsw-rate-estimation"],
                "files": dict(sorted(entries.items()))}
    (out / "VENDOR_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def check(out: Path = DIST) -> list[str]:
    """Differences between the committed bundle and the current src/bodyned/core (ignores source_commit)."""
    man_p = out / "VENDOR_MANIFEST.json"
    if not man_p.exists():
        return ["dist/core_vendor/VENDOR_MANIFEST.json missing: run scripts/export_core.py"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    probs = []
    want = {f"core/{p.relative_to(SRC).as_posix()}": sha256_lf(p) for p in core_files()}
    have = {k: v["sha256"] for k, v in man["files"].items() if k.startswith("core/")}
    for k in sorted(set(want) | set(have)):
        if k not in have:
            probs.append(f"not in bundle: {k}")
        elif k not in want:
            probs.append(f"stale in bundle: {k}")
        elif want[k] != have[k]:
            probs.append(f"out of date: {k}")
        elif not (out / k).exists() or sha256_lf(out / k) != have[k]:
            probs.append(f"bundle file edited or missing: {k}")
    if man.get("core_version") != core_version():
        probs.append(f"core_version {man.get('core_version')} != {core_version()}")
    return probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check that dist/core_vendor is up to date")
    ap.add_argument("--out", default=str(DIST))
    a = ap.parse_args(argv)
    if a.check:
        probs = check(Path(a.out))
        for p in probs:
            print(p)
        print("core_vendor up to date" if not probs else f"core_vendor OUT OF DATE ({len(probs)})")
        return 1 if probs else 0
    man = build(Path(a.out))
    n = sum(1 for k in man["files"] if k.startswith("core/"))
    print(f"built {a.out}: {n} core files, core {man['core_version']}, tree {man['core_tree_sha256'][:16]}, "
          f"from {man['source_commit'][:10]}{' (dirty)' if man['source_dirty'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
