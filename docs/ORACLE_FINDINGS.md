# ORACLE_FINDINGS — wsw-body-to-ned (task 7.6)

Agreement numbers are printed at the end of every pytest run ("NASA oracle agreement") and written to
`reports/oracle_agreement.json`. Run of 2026-10-05 (48 oracle tests, all passed):

| oracle (NASA source, licence, role) | our function | n | max abs error |
|---|---|---|---|
| COTS-Star-Tracker `quat2attitude_matrix` (BSD-3, ORACLE, imported directly) | `to_dcm(q)^T` (scalar-last passive -> ours) | 10 000 | 8.9e-16 |
| COTS-Star-Tracker `rx/ry/rz_passive` | `to_dcm(axis)^T` | 183 | 2.8e-16 |
| COTS-Star-Tracker `attitude_matrix2quat` | `from_dcm` (deg) | 2 000 | 2.7e-10 deg |
| muscat `quaternionToRotationMatrix.m` (Apache-2.0, ORACLE, ported in the test) | `to_dcm` (scalar-last, active) | 5 000 | 1.3e-15 |
| muscat `func_quat2euler.m` | `euler_zyx` | 5 000 | 2.2e-14 rad |
| muscat `ConvertAttitude.m` quaternion -> DCM | `to_dcm^T` (scalar-first, passive) | 5 000 | 8.9e-16 |
| muscat `ConvertAttitude.m` DCM -> '321' | `euler_zyx` | 5 000 | 2.2e-14 rad |
| GUNNS `GunnsDynEuler{123,132,213,231,312,321}` (NOSA-1.3, ORACLE, compiled) non-singular | `to_euler` intrinsic | 6 x 200 | <= 2.3e-10 rad |
| GUNNS, inside the 1e-6 rad singular band (flags identical) | `to_euler` (third angle 0) | 6 x 200 | <= 6.3e-7 rad |
| 42 `dcmkit.c` Q2C / C2Q (NOSA-1.3, ORACLE, compiled) | `to_dcm^T` / `from_dcm` | 2 000 | 1.6e-15 / 5.6e-16 |
| 42 `dcmkit.c` A2C / C2A, 12 sequences | `from_euler` / `to_euler` | 720 | 7.8e-16 / 1.8e-15 rad |
| 42 `mathkit.c` QxQ | `Quat(SHUSTER) * Quat(SHUSTER)` | 500 | 2.2e-16 |
| generic_adcs `QxV`, `QTxV`, `Q2C`, `SimpRot` (no licence: CITED-ONLY, numeric comparison only) | `rotate_passive`, `rotate_active`, `to_dcm^T` | 2 000 / 500 | <= 1.6e-15 |
| simupy-flight `body_to_NED_dcm` (NOSA-1.3, ORACLE) | `to_dcm(from_euler_zyx)` **transposed** | 2 000 | 7.8e-16 |
| scipy `Rotation` / `Slerp` (always-available oracle) | dcm, apply, from_matrix, 24 Euler sequences, slerp, rotvec | 10 000 | <= 2.2e-15 |

## Findings

- F1 (trap, encoded as a test): simupy-flight `body_to_NED_dcm(phi, theta, psi)` returns the NED -> body matrix
  (its rows are body axes in NED). Used as named it is wrong by up to 2 (max element); the transpose matches our
  FRD -> NED matrix to 7.8e-16. `tests/oracle/test_oracle_simupy.py`.
- F2 (MINOR, behaviour at 90 deg): muscat `ConvertAttitude.m` extracts '321' pitch with `-asin(C(1,3))` and no
  clamp; at exactly +-90 deg rounding can put |C13| a few ulp above 1, where MATLAB returns a complex angle (NaN
  in NumPy). `func_quat2euler.m` clamps pitch to +-pi/2 but gives no singularity indication, so its yaw and roll
  there are whatever atan2 of two near-zero numbers returns. Ours returns finite angles and a `singular` flag
  (GUNNS behaviour). `test_ConvertAttitude_has_no_clamp_but_ours_is_finite`, `test_func_quat2euler_and_clamp`.
- F3 (convention, found by test): generic_adcs `QxV(QAB, Vb)` returns `Q2C(QAB) @ Vb` (= our `rotate_passive`),
  `QTxV` the transpose (= `rotate_active`). The first test assumed the reverse; diagnosis in `docs/ATTEMPT_LOG.md`.
- F4 (not usable here): nasa/giant is present but `import giant.rotations` fails on Python 3.12 with
  `TypeError: unsupported operand type(s) for |: 'typing.TypeAliasType' and 'str'` (giant/_typing.py). Not used;
  42, COTS-Star-Tracker, GUNNS, muscat and scipy cover the same maths. Exploring this import wrote `__pycache__`
  into nasa_repos; removed (see ATTEMPT_LOG).
- F5 (from PLAN 15, not re-found): muscat `rotationMatrixToQuaternion.m` calls an undefined `quatproperize`; we do
  not use that file (see ROOT/tools/nasa_oracles/ORACLE_FINDINGS.md).
- F6: nasa/jeod and nasa/trick are present locally but are large C++ frameworks; not built. Their left-handed
  quaternion convention is represented by GUNNS (same family) in `Convention.LEFT_HANDED_SCALAR_FIRST`.
  nasa/libSPRITE (math/Quaternion, DCM, Euler) is present; its licence is only in `license.pdf`; not used.
