# Hardware day — wsw-body-to-ned (Experiment 7)

Until these steps are run every real-hardware number is NOT MEASURED. Commands are PowerShell from the repo root
(`$env:PYTHONPATH="src"` unless the package is installed). The same code runs as on the twin; only the driver
and the data source change.

1. **Switch the driver** in `config/site.yaml`: `devices.imu.driver: twin` -> `real` (Raspberry Pi, I2C bus 1,
   address 0x28/0x29). If the board is mounted rotated, set `mapping.axis_remap` / `axis_sign` there, not in code.
2. **Conformance on the real chip**: `python -m satsim conformance imu --driver real --site config/site.yaml --out reports\conformance_real`
   (compare with `docs/evidence/conformance_bno055_twin_inproc.md`; all six dimensions should pass).
3. **Re-decide the frame signs on the real chip** (the twin's answer is circular, see docs/SATSIM_CONNECTION.md T9):
   record three static poses for >= 4 s each (flat; nose pitched about 30 deg; rolled 90 deg), with the same
   recorder as step 4, then
   `bodyned frames --csv reports\poses.csv --windows flat=2:4,pitched_30deg=10:12,rolled_90deg=20:22`.
   Expected (twin): quaternion chip -> world ACTIVE, world ENU (magnetic), gravity register same sign as the
   accelerometer, residual with our transform < 0.1 deg and 180 deg with the sign ignored. If the real chip differs,
   update `docs/E7_FRAME_CONVENTIONS.md` and `bodyned.core.frames` together, with a test, and re-export the core.
4. **Record the flight** at 50-100 Hz through hover, forward flight and a yaw turn (log the flight-plan segment in a
   `segment` column: hover / forward / yaw_sweep). Recorder: `bodyned.core.data.satsim_loader.record_device` on an
   opened HAL device (`connect_imu(driver="real")`), then `bodyned.core.data.loaders.save_csv`; or any logger whose
   columns are mapped with `config/column_map.example.yaml`.
5. **Run the headline** with `source: REAL`: `bodyned run --source csv:reports\flight_01.csv --out reports\e07_real`
   (organiser logs: add `--mapping config\column_map.example.yaml --mapping-profile organiser_v1` after filling it in).
6. **Twin vs real**: `python scripts\twin_vs_real.py tests\data\golden_e07 reports\flight_01.csv --out reports\twin_vs_real.md`
   prints `quantity | twin | real | ratio | verdict` (NOT MEASURED in empty cells).
7. **Re-run the sweep on a measured profile**: `python -m satsim calibrate-from-trace ...` on a real trace (satsim
   docs/HARDWARE_DAY.md), then `bodyned sweep --profiles <measured profile dir>`; re-check the selection rule.

## The five things most likely to differ, and what to do

| # | likely difference | why | what to do |
|---|---|---|---|
| 1 | world frame or gravity sign of the real chip | the twin's convention is satsim's reading of the datasheet (circular) | step 3; fix conventions in one place with a test |
| 2 | fused tilt error (physical residual) | the twin's fusion is a Mahony model, the chip's is Bosch's; the twin's tilt error is gyro-bias and hard-iron driven (bodyned-02) | report the real number; calibrate the chip (CALIB_STAT 3/3/3/3) before the flight |
| 3 | vibration on a flying multirotor | not in the twin; accelerometer noise is datasheet-level | widen `--accel-tol` only if coverage collapses; rely on segment labels |
| 4 | timing: jitter, dropped samples, repeated images | host scheduling; the twin publishes on an event clock | `bodyned.e07.quality` flags gaps / repeats / NACK rows; check counts in `e07_results.json` |
| 5 | board mounting (axes not FLU) | real mounting is unknown today | `config/site.yaml` mapping; repeat step 3 after any remount |
