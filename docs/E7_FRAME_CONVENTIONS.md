# E7 frame conventions: the BNO055 sign trap, decided by test

The challenge writes `g_body = q_(NED->Body) (x) g_NED (x) q*_(NED->Body)` with `g_NED = (0, 0, +9.81)` (NED, down
positive). The BNO055 does not report in NED, and its gravity register does not point down. This page records what
each quantity means, how that was decided, and the single transformation this repo applies. Nothing is flipped
silently in the code: every sign below lives in `src/bodyned/core/frames.py` and is used by name.

Evidence: `python scripts/frame_conventions.py` runs three static poses (flat, pitched 30 deg, rolled 90 deg) on a
private in-process satsim twin (scenario `bodyned.e07.frame_check.STATIC_POSES_SCENARIO`, BNO055 in NDOF, seed 5,
satsim commit 33b1c46) and writes `docs/evidence/e07_frame_conventions.json`. The twin's BNO055 register map is
scored 100 against the Adafruit CircuitPython driver (satsim `docs/SCORECARD.md`). **SIMULATED via satsim: this
result is from the digital twin; it has not been measured on hardware.** The same script takes a real log
(`--csv`) on hardware day; until then the real-chip column is NOT MEASURED.
The BNO055 datasheet (BST-BNO055-DS000) is not available locally; datasheet facts below are as coded and cited in
satsim's model (`wsw-satsim/src/satsim/devices/bno055.py`, `src/satsim/hal/imu.py`).

## Truth table

| quantity | finding | how decided (twin numbers, last 2 s of each pose) | real chip |
|---|---|---|---|
| BNO055 quaternion (0x20-0x27) order | (w, x, y, z), 2^14 LSB, Hamilton | register order in the datasheet map and the Adafruit driver; test `test_twin_quaternion_is_scalar_first_wxyz` (30 dps yaw sweep appears about q index 3, scalar first) | NOT MEASURED |
| BNO055 quaternion meaning | chip -> world, ACTIVE: `v_world = q v_chip q*` | accelerometer mapped by `q acc q*` is world +z within 0.05 / 0.18 / 1.19 deg (flat / pitched / rolled); the passive reading `q* acc q` is off by 0.3 / 34.9 / 64.2 deg | NOT MEASURED |
| BNO055 world axes | ENU with respect to MAGNETIC north: x east, y magnetic north, z up (not NED) | gravity maps to world -z (above); horizontal magnetic field in world frame points along +y within 0.2 / -0.4 / 4.1 deg | NOT MEASURED (heading is magnetic; declination not applied) |
| gravity register (0x2E-0x33) sign | same sign as the accelerometer: **+9.81 on chip z when flat**, i.e. it points UP; it is the reaction `-g`, not `g` | angle(gravity register, accelerometer) 0.05 / 0.18 / 1.20 deg in the three poses; flat reading (0.00, 0.05, 9.81) m/s^2 | NOT MEASURED |
| gravity register origin | computed by the chip FROM its fused orientation (the chip's estimate of "up" times g) | satsim model: `grav = rotate_inv(q_fused, (0, 0, G))`; matches the datasheet's description of fusion outputs | as datasheet |
| chip frame vs body | satsim mounts the chip x forward, y left, z up when level (FLU) | satsim truth sidecar `conventions.body_frame` | depends on our mounting; set `config/site.yaml` mapping |
| satsim `pitch_deg` sign | positive = NOSE DOWN (ZYX on FLU -> ENU: +pitch is about +y = left) | pitched pose `pitch_ramp to_deg: 30` gives accelerometer x = -4.9 m/s^2 (forward axis below the horizon) | n/a |
| NED mapping | `C_ENU_TO_NED = [[0,1,0],[1,0,0],[0,0,-1]]`, `C_FLU_TO_FRD = diag(1,-1,-1)`; both proper rotations (det +1), self-inverse | `tests/unit/test_conventions_frames.py` | n/a |

## The single transformation this repo applies

1. Attitude: `q_FRD->NED = q(C_ENU_TO_NED) (x) q_BNO (x) q(C_FRD_TO_FLU)`
   (`frames.q_flu_enu_to_frd_ned`). Heading stays magnetic.
2. Prediction (the challenge formula, with `q_(NED->Body) = conj(q_FRD->NED)`):
   `g_pred_FRD = q*_FRD->NED (x) (0, 0, +9.81) (x) q_FRD->NED` (`frames.predict_gravity_body`); points DOWN.
3. Measurement in the same frame and with the same meaning (gravitational acceleration, down):
   `g_meas_FRD = -C_FLU_TO_FRD @ grav_register` — the minus is the gravity-sign trap (the register points up),
   the matrix is FLU -> FRD. For the accelerometer the same line applies (`-C_FLU_TO_FRD @ acc`), valid only when
   the board is not accelerating.

Why this is one transformation and not three flips: substituting step 1 into step 2 gives
`g_pred_FRD = C_FLU_TO_FRD R_BNO^T C_ENU_TO_NED^T (0,0,g)_NED = -C_FLU_TO_FRD R_BNO^T (0,0,g)_ENU`, and
`R_BNO^T (0,0,g)_ENU` is exactly what the chip writes into the gravity register. Predicted and measured therefore
agree to quantisation when the convention is right, and differ by 180 deg when the sign is ignored:

| pose | residual with our transform (deg) | residual if the gravity sign is ignored (deg) |
|---|---|---|
| flat | 0.009 | 179.99 |
| pitched 30 deg (nose down) | 0.017 | 179.98 |
| rolled 90 deg | 0.004 | 180.00 |

These are the assertions of `tests/integration/test_frame_conventions.py` (twin) and
`tests/unit/test_frame_check.py` (synthetic, no satsim).

## Two consequences for the experiment

- **The gravity-register comparison checks the pipeline, not physics.** Because the chip derives the gravity
  register from its own quaternion, "predicted vs measured gravity" agrees to quantisation (about 0.01 deg) whenever
  the frame conventions are right, in every flight phase; any convention mistake shows up as 2x the tilt or 180 deg.
  That is exactly what the challenge asks to validate (the whole quaternion pipeline). The independent, physical
  check is the comparison with the raw accelerometer on hover / constant-velocity samples (task 7.4).
- **Heading does not matter for the gravity check.** Gravity is vertical, so a heading error (magnetic vs true north,
  an uncalibrated hard iron: the twin's fused heading differs from its truth by 16-26 deg in these poses) leaves the
  residual unchanged; `test_gravity_residual_invariant_to_heading` proves it.
