# Satsim connection and twin tuning (task 7.12; PLAN_00 Appendix T1-T10)

No hardware exists yet. The satsim twin serves the BNO055 through the same register interface the real chip has
(I2C bridge 7710 / UART 7711 / in process), so this repo's code runs unchanged on hardware day. Everything below
that comes from the twin is labelled TWIN: **This result is from the digital twin; it has not been measured on
hardware.**

| rule | how this repo meets it | evidence |
|---|---|---|
| T1 contract only | ports from `config/satsim_endpoints.json` (`satsim endpoints --write`), never hard-coded (`satsim_loader.endpoint`, `site_with_endpoints`); devices through `satsim_client.kit.connect("imu")` + `config/site.yaml` (`driver: twin | replay | real`, one line); satsim import optional (lazy; tests skip with `satsim not installed`) | `tests/integration/test_satsim_loader.py`, `BODYNED_NO_SATSIM=1` suite run |
| T2 inject the clock | the algorithm (selection, validation, gimbal, quality) works on logged timestamps and never calls `time.time` / `sleep`; recording uses the HAL device's clock (event clock in process, wall clock on hardware) | `tests/unit/test_twin_rules.py::test_algorithm_is_clock_free` |
| T3 provenance on every number | `ImuLog.meta.source` in TWIN / REPLAY / REAL / SYNTHETIC; TWIN carries satsim commit, scenario, seed, profile (`kit.provenance`); every report, JSON, figure and table is stamped; reports never mix sources | `tests/integration/test_report.py`, `tests/integration/test_twin_connection.py::test_sources_tagged` |
| T4 conformance first | `python -m satsim conformance imu --driver twin --inproc --site config/site.yaml` -> PASS, 100 on all six dimensions; scorecard basis: BNO055 register map **oracle-verified** against the Adafruit CircuitPython driver (satsim SCORECARD), noise **datasheet-level**, not calibrated on a real trace | `docs/evidence/conformance_bno055_twin_inproc.md` |
| T5 twin sensitivity | `bodyned sweep`: 4 profiles x 3 seeds, median / worst / spread; selection rule chosen by the worst case; profile-mismatch test; one-knob x4 sensitivity | `docs/TWIN_SENSITIVITY_E7.md`, `docs/evidence/e07_sweep.*` |
| T6 hardware day | `docs/HARDWARE_DAY_wsw-body-to-ned.md`; `scripts/twin_vs_real.py` prints `quantity | twin | real | ratio | verdict` with NOT MEASURED | doc + `tests/integration/test_twin_connection.py::test_twin_vs_real_table` |
| T7 replay without satsim | golden set `tests/data/golden_e07/` (591 KiB, 50 Hz, recorded from the twin with `scripts/make_golden.py`, sha256 in dataset.json); `bodyned run --source replay:tests/data/golden_e07` runs offline | `tests/integration/test_twin_connection.py::test_golden_replay_offline` |
| T8 fault rehearsal | the six E7 faults of satsim `docs/FAULTS_BY_EXPERIMENT.md`: no crash, each detected by `bodyned.e07.quality`, bad samples excluded, pipeline residual unchanged | `docs/evidence/e07_fault_rehearsal.md`, `tests/integration/test_twin_connection.py::test_fault_rehearsal` |
| T9 circularity | see below | this page, the report |
| T10 truth sidecars | truth is read only by `bodyned.e07.scoring` and `bodyned.e07.sensitivity` (scoring); a test fails if an algorithm module imports or names truth | `tests/unit/test_truth_isolation.py` |

Satsim's all-repos integration check: `bodyned.satsim_seam.probe(twin)` exists; `python -m satsim scenario run
..\wsw-satsim\scenarios\e07_hover_forward_yaw.yaml --out reports\satsim_e07 --repos-dir ..` reports
`E7 wsw-body-to-ned | PASS` (given twin: chip 0xA0, gravity residual 0.027 deg; private 12 s e07 run: pipeline max
0.041 deg, hover physical 1.42 deg). On the LEO twin of `all_repos.yaml` the row also PASSes (gravity register 0 in
free fall is reported, not failed).

Which twin: the shared `satsim up` twin is the LEO CubeSat in free fall (accelerometer and gravity register about
0), which cannot exercise a gravity check; it is only peeked at read-only (`bodyned peek`). All E7 numbers come from
PRIVATE in-process twins running `scenarios/e07_hover_forward_yaw.yaml` (drone platform), so the shared twin's
state is never changed.

## T9 circularity statement

The twin's BNO055 register map was verified against the Adafruit driver, not against this repo, so register
decoding agreement is independent. But the twin computes its gravity register from its own fused quaternion
exactly as the datasheet describes, using the same conventions this repo then assumes; therefore the PIPELINE
residual (about 0.02-0.05 deg on the twin) shows that our transformation matches the twin's conventions, and the
twin's conventions are only as right as satsim's reading of the datasheet. It is a wiring and convention test, not
independent validation. The real chip's world frame and gravity sign must be re-checked on hardware with
`bodyned frames --csv` (docs/HARDWARE_DAY_wsw-body-to-ned.md step 3). The PHYSICAL residual (predicted gravity vs
the raw accelerometer) is not circular in this sense, but its size on the twin is the twin's fusion-model error
(see request bodyned-02), not the real chip's.

## Shims

- bodyned-01 (OPEN): gravity and linear acceleration registers are read directly from the register block because
  satsim's `ImuSample`, replay trace and `dataset record` CSV drop them. The golden set is therefore in our
  canonical CSV, not satsim's dataset format.
  UPDATE 2026-10-06: DONE in satsim (96954a7, 706bd8a, 33e8db8); shim removed. The golden set is satsim's own
  dataset format and the REPLAY driver carries gravity (`bodyned.satsim_dataset`). bodyned-02 DONE as documentation
  (satsim 7a97675, TWIN_FIDELITY_PLAN16.md tilt table). See docs/SATSIM_REQUESTS.md, follow-up section.
