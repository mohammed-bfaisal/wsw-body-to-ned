# core_vendor — bodyned.core 1.0.0, the shared maths for WSW E7-E10

Built by `wsw-body-to-ned/scripts/export_core.py` from `src/bodyned/core` (source commit recorded in
`VENDOR_MANIFEST.json`). 12 Python files. This bundle is the contract between wsw-body-to-ned (E7) and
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
$src = "..\wsw-body-to-ned\dist\core_vendor"
Remove-Item -Recurse -Force src\gyrodrift\_core -ErrorAction SilentlyContinue
Copy-Item -Recurse "$src\core" src\gyrodrift\_core
Copy-Item "$src\VENDOR_MANIFEST.json","$src\check_vendor.py" src\gyrodrift\_core\
Copy-Item "$src\test_vendor_drift.py" tests\test_vendor_drift.py     # then set CHANGE_ME_PKG = gyrodrift
python src\gyrodrift\_core\check_vendor.py src\gyrodrift\_core       # prints "vendor OK"
```

Then import it as `from gyrodrift._core import quat, frames` (or `from ._core import ...` inside the package).
`check_vendor.py` skips itself and the drift-test template when they sit next to the package files.

## Rules

- Never edit the vendored files. Fixes go to wsw-body-to-ned first (with a test), then re-export and re-copy.
- The drift test fails if a vendored file changes; hashes are of LF-normalised content (git autocrlf is fine).
- Results move between repos only as files (for example E8's `drift_rate.json`), never as imports.
- Data produced with `sim/` is SIMULATED; with `data/satsim_loader.py` it is TWIN; label it so.
