# wsw-body-to-ned — WSW 2026 Experiment 7 (Body-to-NED attitude transformation)

Use the BNO055 quaternion to transform vectors between the CubeSat body frame and the local NED frame, validate
the transform against the sensor's own gravity vector, and show where Euler angles become ill-conditioned near
+-90 degrees pitch while the quaternion form does not.

Status: built and tested on SIMULATED data (the satsim digital twin and a pure-Python synthetic generator).
Real BNO055 logs are NOT MEASURED yet; the pipeline runs unchanged on a real CSV log.

## Quick start

```
python -m pip install --no-deps --no-build-isolation -e .     # or: set PYTHONPATH=src
bodyned run --source synthetic --out reports/e07              # SIMULATED synthetic, no satsim needed
bodyned run --source satsim --out reports/e07_twin            # SIMULATED via satsim (private in-process twin)
bodyned run --source csv:path\to\flight.csv --out reports/e07_real   # a real log (REAL)
bodyned --help
```

`bodyned run` writes `e07_report.md` and `e07_report.pdf` (two pages), `e07_results.json` (every number with its
source tag), `e07_residuals.png` and `e07_gimbal.png`, and prints the headline residuals.

| command | what it does |
|---|---|
| `bodyned run --source {synthetic,satsim,csv:<path>,jsonl:<path>,replay:<dir>} --out <dir>` | load, select quasi-static samples, gravity validation, gimbal demo, report. Options: `--seed`, `--profile nominal/quiet/harsh/worst`, `--mapping <yaml> --mapping-profile <name>` (organiser logs), `--mode rule/labels/both`, `--g`, `--gyro-max`, `--accel-tol`, `--window` |
| `bodyned frames [--csv log.csv --windows flat=2:4,pitched_30deg=10:12,rolled_90deg=20:22]` | the frame-sign truth table from static poses (twin by default; a real log on hardware day) |
| `bodyned gimbal --out <dir>` | gimbal-lock table and figure only |
| `bodyned peek` | read-only look at the shared `satsim up` twin's BNO055 (port from `config/satsim_endpoints.json`) |
| `bodyned sweep --out <dir>` | twin-sensitivity sweep over the satsim profiles (Appendix T5) |

Python entry without installing: `python -m bodyned ...` with `PYTHONPATH=src`.

## What the experiment shows

1. **Pipeline check** (the challenge's validation): predicted `g_body = q*(0,0,+9.81)q` from the BNO055 quaternion
   vs the chip's gravity register, after the one documented frame transformation
   (`docs/E7_FRAME_CONVENTIONS.md`: the BNO055 quaternion is chip -> ENU(magnetic), and the gravity register points
   UP). Agreement is register quantisation (about 0.02 deg) on every sample when the conventions are right; a sign
   or order error shows up as 180 deg or tens of degrees.
2. **Physical check**: predicted gravity vs the raw accelerometer on quasi-static samples only (hover / constant
   velocity: |gyro| < 50 dps and | |a| - 9.81 | < 0.3 m/s^2 for 0.5 s, plus flight-plan labels when available,
   because a constant acceleration at constant tilt is indistinguishable from tilt for an accelerometer).
3. **Gimbal lock**: ZYX Euler extraction amplifies 0.1 deg of attitude noise by about 1/cos(pitch) (x518 at
   89.9 deg) and is undefined at 90 deg (we return finite angles and a singular flag, like NASA GUNNS); the
   quaternion carries the 0.1 deg unchanged at every pitch.

## Layout

| path | what |
|---|---|
| `src/bodyned/core/` | vendorable maths shared with E8-E10: conventions, quaternions, frames, data loaders, synthetic generators, metrics, plotting |
| `src/bodyned/e07/` | Experiment 7: sample selection, gravity validation, gimbal-lock demo, frame-sign check, truth scoring (separate), report, pipeline |
| `src/bodyned/cli.py` | `bodyned` command line |
| `src/bodyned/satsim_seam.py` | optional hook used by satsim's all-repos integration check |
| `scenarios/e07_hover_forward_yaw.yaml` | the experiment scenario in satsim's format |
| `config/` | `site.yaml` (twin / replay / real), `satsim_endpoints.json`, `column_map.example.yaml` |
| `tests/{unit,oracle,property,integration}` | pytest suites (NASA oracles in `tests/oracle`) |
| `scripts/export_core.py` | builds `dist/core_vendor/` (committed) for the sibling repos |
| `docs/` | conventions, provenance, oracle findings, progress, hardware-day path |

## Install (offline)

Python 3.11+ with numpy, scipy, matplotlib, PyYAML (pytest, hypothesis for tests); satsim is optional (sibling
checkout `..\wsw-satsim`, add `..\wsw-satsim\src` to `PYTHONPATH`). No network is needed at any point.

## Tests

```
python -m pytest -q -p no:cacheprovider                    # everything (satsim tests skip without satsim)
set BODYNED_NO_SATSIM=1 & python -m pytest -q -p no:cacheprovider   # prove it passes without satsim
```

## Satsim (digital twin) connection

satsim is optional. With the sibling checkout on `PYTHONPATH` (`..\wsw-satsim\src`):

- `bodyned run --source satsim` runs `scenarios/e07_hover_forward_yaw.yaml` on a PRIVATE in-process twin (event clock,
  deterministic) and reads the BNO055 register block on every 100 Hz sample. The shared `satsim up` twin is a
  free-falling LEO CubeSat (no gravity to validate against); `bodyned peek` only reads it.
- Ports come from `config/satsim_endpoints.json`; the driver (twin / replay / real) is one line in `config/site.yaml`.
- `bodyned.satsim_seam.probe(twin)` is the hook satsim's all-repos check calls (E7 row: PASS).
- Twin tuning per PLAN_00 Appendix T: `docs/SATSIM_CONNECTION.md` (T1-T10 map and the circularity statement),
  `docs/TWIN_SENSITIVITY_E7.md` (`bodyned sweep`), `docs/HARDWARE_DAY_wsw-body-to-ned.md`, fault rehearsal in
  `docs/evidence/e07_fault_rehearsal.md`, golden replay set `tests/data/golden_e07/`
  (`bodyned run --source replay:tests/data/golden_e07`, works offline without satsim).
- Requests to satsim: `docs/SATSIM_REQUESTS.md` (bodyned-01 gravity register in the HAL sample and datasets;
  bodyned-02 twin fusion tilt error, observation).
  Both DONE in satsim (2026-10-06): the golden set is satsim's own dataset format with the gravity register
  (bodyned-01, shim removed); the twin's fused tilt error is documented in satsim 7a97675 (bodyned-02).

## Core vendor bundle for E8-E10

`python scripts/export_core.py` builds `dist/core_vendor/` (committed): `core/`, `VENDOR_MANIFEST.json` (sha256 of
every file), `check_vendor.py`, `test_vendor_drift.py`, and a README with the copy commands. wsw-gyro-drift,
wsw-sensor-fusion and wsw-rate-estimation copy it into `src/<pkg>/_core/`; they never import this repo.
`python scripts/export_core.py --check` fails if the bundle is out of date with `src/bodyned/core`.
