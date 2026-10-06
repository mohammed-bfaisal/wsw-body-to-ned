Source: TWIN. This result is from the digital twin; it has not been measured on hardware.

| profile | pipeline max (deg) median / worst / spread | physical hover mean (deg) median / worst / spread | chip tilt error vs truth (deg) median / worst / spread |
|---|---|---|---|
| nominal | 0.0494 / 0.0498 / 0.000787 | 0.437 / 0.743 / 0.519 | 2.87 / 3.78 / 1.7 |
| quiet | 0.0492 / 0.0501 / 0.00337 | 0.224 / 0.419 / 0.291 | 2.12 / 2.59 / 0.848 |
| harsh | 0.0472 / 0.049 / 0.00287 | 0.844 / 0.93 / 0.571 | 3.89 / 4.39 / 1.52 |
| worst | 0.0495 / 0.0526 / 0.00588 | 2.79 / 2.93 / 2.31 | 7.61 / 8.7 / 3.31 |

Quasi-static rule chosen by the WORST case over all profiles and seeds (min coverage 10%): {'gyro_max_dps': 50.0, 'accel_tol_mps2': 0.5, 'window_s': 0.25, 'g': 9.81}; tuned on nominal only: {'gyro_max_dps': 50.0, 'accel_tol_mps2': 0.1, 'window_s': 1.0, 'g': 9.81}.

| rule | profile | worst p95 contamination of selected samples (deg) | worst coverage |
|---|---|---|---|
| worst-case choice | nominal | 10 | 1.00 |
| tuned on nominal | nominal | 0.395 | 0.85 |
| default (50 dps, 0.3 m/s^2, 0.5 s) | nominal | 10 | 1.00 |
| worst-case choice | quiet | 10 | 1.00 |
| tuned on nominal | quiet | 4.6e-05 | 0.86 |
| default (50 dps, 0.3 m/s^2, 0.5 s) | quiet | 10 | 1.00 |
| worst-case choice | harsh | 10 | 1.00 |
| tuned on nominal | harsh | 7.82 | 0.11 |
| default (50 dps, 0.3 m/s^2, 0.5 s) | harsh | 10 | 0.99 |
| worst-case choice | worst | 10 | 1.00 |
| tuned on nominal | worst | inf | 0.00 |
| default (50 dps, 0.3 m/s^2, 0.5 s) | worst | 10 | 0.65 |

Rule grid (best 6 of 30, and the default):

| gyro max (dps) | accel tol (m/s^2) | window (s) | worst p95 contamination (deg) | median (deg) | worst coverage |
|---|---|---|---|---|---|
| 50 | 0.1 | 0.5 | 10 | 0.903 | 0.01 |
| 50 | 0.1 | 0.25 | 10 | 1.43 | 0.02 |
| 20 | 0.1 | 0.5 | 10 | 2.46 | 0.01 |
| 20 | 0.1 | 0.25 | 10 | 2.96 | 0.02 |
| 20 | 0.2 | 0.25 | 10 | 10 | 0.14 |
| 50 | 0.2 | 0.25 | 10 | 10 | 0.14 |
| 50 | 0.3 | 0.5 | 10 | 10 | 0.65 |

| knob (x4, others nominal, seed 1) | physical hover mean (deg) | change vs nominal (deg) | chip tilt error (deg) |
|---|---|---|---|
| gyro_bias | 1.9 | +1.47 | 2.46 |
| gyro_noise | 0.44 | +0.00351 | 2.08 |
| accel_noise | 0.512 | +0.0756 | 2.08 |
| accel_bias | 0.433 | -0.0039 | 2.79 |
| mag_hard_iron | 0.686 | +0.249 | 4.09 |
