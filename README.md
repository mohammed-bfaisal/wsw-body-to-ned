# wsw-body-to-ned — WSW 2026 Experiment 7 (Body-to-NED attitude transformation)

Use the BNO055 quaternion to transform vectors between the CubeSat body frame and the local NED frame, validate
the transform against the sensor's own gravity vector, and show where Euler angles become ill-conditioned near
+-90 degrees pitch while the quaternion form does not.

Status: built and tested on SIMULATED data (the satsim digital twin and a pure-Python synthetic generator).
Real BNO055 logs are NOT MEASURED yet; the pipeline runs unchanged on a real CSV log.

## Layout

| path | what |
|---|---|
| `src/bodyned/core/` | vendorable maths shared with E8-E10: conventions, quaternions, frames, data loaders, synthetic generators, metrics, plotting |
| `src/bodyned/e07/` | Experiment 7: sample selection, gravity validation, gimbal-lock demo, frame-sign check, report |
| `src/bodyned/cli.py` | `bodyned` command line |
| `src/bodyned/satsim_seam.py` | optional hook used by satsim's all-repos integration check |
| `tests/{unit,oracle,property,integration}` | pytest suites |
| `scripts/export_core.py` | builds `dist/core_vendor/` (committed) for the sibling repos |
| `docs/` | conventions, provenance, progress, hardware-day path |

## Install (offline)

Python 3.11+ with numpy, scipy, matplotlib, PyYAML (pytest, hypothesis for tests). From the repo folder:

```
python -m pip install --no-deps --no-build-isolation -e .
```

or run without installing: `set PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH="src"`) and `python -m bodyned`.

## Tests

```
python -m pytest -q -p no:cacheprovider
```
