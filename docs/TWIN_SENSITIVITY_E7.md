# Twin sensitivity of the E7 headline (PLAN_00 Appendix T5)

Run: `bodyned sweep --out reports/e07_sweep` (satsim commit 33b1c46; e07 scenario; profiles nominal, quiet x0.5,
harsh x2, worst x4; seeds 1, 2, 3; one-knob x4 profiles written to `reports/e07_sweep/profiles`, never into
satsim). Full output: `docs/evidence/e07_sweep.md`, `.json`, `.png` (robustness plot, one dot per run).
**TWIN: this result is from the digital twin; it has not been measured on hardware.**

| profile | pipeline residual max (deg) median / worst / spread | physical hover residual mean (deg) median / worst / spread | chip tilt error vs truth (deg) median / worst / spread |
|---|---|---|---|
| nominal | 0.0494 / 0.0498 / 0.0008 | 0.437 / 0.743 / 0.519 | 2.87 / 3.78 / 1.7 |
| quiet | 0.0492 / 0.0501 / 0.0034 | 0.224 / 0.419 / 0.291 | 2.12 / 2.59 / 0.848 |
| harsh | 0.0472 / 0.049 / 0.0029 | 0.844 / 0.93 / 0.571 | 3.89 / 4.39 / 1.52 |
| worst | 0.0495 / 0.0526 / 0.0059 | 2.79 / 2.93 / 2.31 | 7.61 / 8.7 / 3.31 |

## What the headline is sensitive to

- **Pipeline residual** (predicted gravity vs gravity register): insensitive to every noise profile (0.047-0.053 deg
  worst case at x0.5 to x4). It is set by register quantisation (2^-14 quaternion, 0.01 m/s^2 gravity), i.e. it
  measures the conventions and code, not the sensor.
- **Physical residual** (predicted gravity vs accelerometer, hover): sensitive to the chip's fusion error. One knob
  at x4, others nominal (seed 1, nominal 0.433 deg): gyro bias +1.47 deg (the dominant knob: the fusion's steady
  tilt is bias / gain), magnetometer hard iron +0.25 deg (the twin's 3-D magnetometer correction leaks into tilt,
  request bodyned-02), accelerometer noise +0.08 deg, gyro noise +0.004 deg, accelerometer bias -0.004 deg.
- The magnetic-disturbance fault raises it from 1.42 to 2.28 deg (fault rehearsal), the same leak.

## Hyperparameters chosen by the worst case

Objective: the quasi-static rule alone (no flight-plan labels) should select samples that are close to pure
gravity. Score per run: p95 over selected samples of the angle between the TRUE specific force and the TRUE vertical
("contamination"), and the coverage. A rule is eligible if it keeps >= 10 % of the samples in every run; among
those, the smallest worst-case contamination wins (ties: smaller median, then larger coverage). Grid: accel tol
0.05-0.5 m/s^2, window 0.25-1 s, gyro max 20/50 dps (30 rules).

Result: every eligible rule has a worst-case contamination of 10 deg. That is the accelerating forward segment
(constant 10 deg tilt, |f| = g / cos 10 deg = 9.96 m/s^2), which no |a|-based rule can reject without also rejecting
noisy hover samples on the harsh / worst profiles: the equivalence-principle blind spot stated in
`bodyned.e07.selection`. Profile mismatch: the rule tuned on nominal only (0.1 m/s^2, 1 s) gives 0.40 deg on nominal
and 0.00005 deg on quiet, but 7.8 deg with 11 % coverage on harsh and NO samples at all (coverage 0) on worst. The
default rule (50 dps, 0.3 m/s^2, 0.5 s) keeps 65 % coverage on worst.

Decision: keep the default rule (the challenge's 0.3 m/s^2), and use the flight-plan labels whenever they exist
(`mode both`, the default when a log has a `segment` column). With labels the forward segment is excluded on every
profile; without labels the report shows the forward-flight contamination separately (per-segment table). For a real
flight, log the segment labels.
