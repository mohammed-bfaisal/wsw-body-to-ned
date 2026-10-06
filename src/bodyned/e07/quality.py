"""Per-sample data-quality flags for a BNO055 log (Appendix T8 fault rehearsal; also real logs).

Flags (each a boolean array) and what produces them on the twin (satsim fault catalogue) or a real board:

    nan             a row without values: our register reader records a NaN row on an I2C NACK (``bus_nack``)
    gap_before      time step > ``gap_factor`` x the median step: dropped samples (``imu_drop``) or a frozen
                    stream (``imu_stuck`` publishes nothing on the event stream)
    repeat_image    accel, gyro and quaternion identical to the previous row: a stuck register image (HAL polling)
    saturated       |accel| >= 156 m/s^2 (16 g), |gyro| >= 2000 dps or |mag| >= 1300 uT, or a register at
                    int16 full scale (``imu_saturation``)
    gyro_axis_stuck one gyro axis exactly constant for >= ``stuck_run`` samples while another axis changes
                    (``imu_gyro_stuck_axis``)
    mag_jump        magnetometer norm changes by more than ``mag_jump_ut`` within 0.1 s, a step (``imu_mag_disturbance``;
                    a slow norm change with attitude from an uncalibrated hard iron is not flagged); reported
                    only: the gravity check does not use the magnetometer and is heading-invariant

``bad`` = nan | repeat_image | saturated | gyro_axis_stuck (samples excluded from the residual statistics).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.data.schema import ImuLog

ACC_FS, GYR_FS, MAG_FS = 156.0, 2000.0, 1300.0
REG_FS = 32767


def _run_lengths_constant(x: np.ndarray) -> np.ndarray:
    """For each sample, the length of the run of identical consecutive values it belongs to."""
    n = x.size
    out = np.ones(n, dtype=int)
    if n == 0:
        return out
    same = np.r_[False, x[1:] == x[:-1]]
    start = 0
    for i in range(1, n + 1):
        if i == n or not same[i]:
            out[start:i] = i - start
            start = i
    return out


def flags(log: ImuLog, gap_factor: float = 2.5, stuck_run: int = 20, mag_jump_ut: float = 5.0) -> dict[str, Any]:
    n = len(log)
    t = log.t
    acc, gyr, q = log.accel, log.gyro_dps, log.quat
    nan = ~(np.isfinite(acc).all(axis=1) & np.isfinite(q).all(axis=1))
    dt = np.diff(t)
    med = float(np.median(dt)) if dt.size else 0.01
    gap_before = np.r_[False, dt > gap_factor * med]
    a0, g0, q0 = np.nan_to_num(acc), np.nan_to_num(gyr), np.nan_to_num(q)
    repeat = np.r_[False, np.all(np.diff(np.c_[a0, g0, q0], axis=0) == 0, axis=1)] & ~nan
    sat = (np.nanmax(np.abs(acc), axis=1, initial=0) >= ACC_FS) | (np.nanmax(np.abs(gyr), axis=1, initial=0) >= GYR_FS)
    if log.has("mx", "my", "mz"):
        sat |= np.nanmax(np.abs(log.mag), axis=1, initial=0) >= MAG_FS
    sat |= np.any(np.abs(np.nan_to_num(acc)) >= REG_FS / 100.0 - 1e-6, axis=1)
    stuck_axis = np.zeros(n, dtype=bool)
    for k in range(3):
        runs = _run_lengths_constant(g0[:, k])
        others = np.delete(g0, k, axis=1)
        moving = np.r_[True, np.any(np.diff(others, axis=0) != 0, axis=1)]
        stuck_axis |= (runs >= stuck_run) & moving & ~nan
    mag_jump = np.zeros(n, dtype=bool)
    if log.has("mx", "my", "mz"):
        mn = np.linalg.norm(log.mag, axis=1)
        k = max(1, int(round(0.1 / max(med, 1e-6))))            # compare with the norm 0.1 s earlier
        if n > k:
            d = np.abs(mn[k:] - mn[:-k])
            mag_jump[k:] = np.nan_to_num(d, nan=0.0) > mag_jump_ut
    bad = nan | repeat | sat | stuck_axis
    out: dict[str, Any] = {"nan": nan, "gap_before": gap_before, "repeat_image": repeat, "saturated": sat,
                           "gyro_axis_stuck": stuck_axis, "mag_jump": mag_jump, "bad": bad}
    out["counts"] = {k: int(np.sum(v)) for k, v in out.items() if isinstance(v, np.ndarray)}
    out["counts"]["n"] = n
    out["counts"]["max_gap_s"] = float(dt.max()) if dt.size else 0.0
    out["median_dt_s"] = med
    return out
