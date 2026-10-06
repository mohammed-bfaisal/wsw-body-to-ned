"""Frame-sign truth table for the BNO055 (task 7.3): which frame, which sign, decided from static poses.

The same function runs on a twin log and, on hardware day, on a real log with the same static poses
(flat, tilted, rolled 90 deg), so the convention is re-checked on the real chip rather than assumed.

Hypotheses tested per pose (all from the chip's own registers; truth is not used):

* Q-ACTIVE: the quaternion maps chip vectors to the world frame, v_world = q v_chip q*. Then the accelerometer
  direction mapped to the world is +z (world up) in every static pose.
* Q-PASSIVE: the quaternion maps world vectors to the chip frame. Then q* acc q would be +z instead.
* WORLD-ENU: the world frame's horizontal magnetic field points along +y (north) and gravity along -z.
* GRAVITY-SIGN: the gravity register has the accelerometer's sign (both point up when static).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import frames as F
from ..core import quat as Q
from ..core.data.schema import ImuLog

#: the static-pose scenario (satsim scenario format, private in-process twin): flat, pitched 30 deg, rolled 90
STATIC_POSES_SCENARIO: dict[str, Any] = {
    "twin": {"name": "e07_static_poses", "seed": 5, "platform": "drone", "devices": ["bno055"]},
    "motion": {"heading_deg": 0, "segments": [
        {"kind": "hover", "duration": 8, "jitter_deg": 0.0},
        {"kind": "pitch_ramp", "duration": 10, "to_deg": 30, "hold_s": 8},
        {"kind": "pitch_ramp", "duration": 3, "to_deg": 0},
        {"kind": "euler_rates", "duration": 3, "rates_dps": [30, 0, 0]},
        {"kind": "hover", "duration": 8, "jitter_deg": 0.0}]},
    "bno055": {"mode": "NDOF"}, "truth": {"rate_hz": 20}, "duration_s": 32,
}
#: evaluation windows (s) in that scenario: the last 2 s of each hold, after the chip's fusion has settled
STATIC_WINDOWS = {"flat": (6.0, 8.0), "pitched_30deg": (16.0, 18.0), "rolled_90deg": (30.0, 32.0)}


def pose_facts(log: ImuLog, window: tuple[float, float]) -> dict[str, Any]:
    m = (log.t >= window[0]) & (log.t < window[1]) & np.isfinite(log.columns["qw"])
    if m.sum() < 10:
        raise ValueError(f"only {int(m.sum())} samples in window {window}")
    acc = log.accel[m].mean(axis=0)
    grv = log.grav[m].mean(axis=0)
    mag = log.mag[m].mean(axis=0)
    q = Q.normalize(Q.canonical(log.quat[m]).mean(axis=0))
    u = acc / np.linalg.norm(acc)
    up_active = Q.rotate_active(q, u)
    up_passive = Q.rotate_passive(q, u)
    mag_world = Q.rotate_active(q, mag)
    z = np.array([0.0, 0.0, 1.0])
    # the single transformation applied in this repo
    q_ned = F.q_flu_enu_to_frd_ned(q)
    g_pred_frd = F.predict_gravity_body(q_ned, F.G_STANDARD)
    g_meas_frd = -F.flu_to_frd(grv)
    g_meas_frd_noflip = F.flu_to_frd(grv)          # what you get if the gravity sign trap is ignored
    return {
        "n": int(m.sum()), "acc_mean": acc.tolist(), "grav_mean": grv.tolist(), "q_mean": q.tolist(),
        "angle_up_active_deg": float(F.vector_angle_deg(up_active, z)),
        "angle_up_passive_deg": float(F.vector_angle_deg(up_passive, z)),
        "mag_world": mag_world.tolist(),
        "mag_world_azimuth_from_y_deg": float(np.degrees(np.arctan2(mag_world[0], mag_world[1]))),
        "grav_dot_acc_sign": float(np.sign(np.dot(grv, acc))),
        "angle_grav_acc_deg": float(F.vector_angle_deg(grv, acc)),
        "residual_deg_our_transform": float(F.vector_angle_deg(g_pred_frd, g_meas_frd)),
        "residual_deg_if_sign_ignored": float(F.vector_angle_deg(g_pred_frd, g_meas_frd_noflip)),
        "euler_registers_hrp_deg": [float(np.nanmean(log.columns[c][m])) if c in log.columns else None
                                    for c in ("eh", "er", "ep")],
    }


def decide(facts: dict[str, dict[str, Any]], tol_deg: float = 3.0) -> dict[str, Any]:
    """Turn per-pose facts into the convention decisions (each with its evidence)."""
    active_ok = all(f["angle_up_active_deg"] < tol_deg for f in facts.values())
    passive_ok = all(f["angle_up_passive_deg"] < tol_deg for f in facts.values())
    enu_ok = all(abs(f["mag_world_azimuth_from_y_deg"]) < 10.0 and f["mag_world"][1] > 0 for f in facts.values())
    sign_same = all(f["grav_dot_acc_sign"] > 0 for f in facts.values())
    ours_ok = all(f["residual_deg_our_transform"] < tol_deg for f in facts.values())
    return {
        "quaternion": ("chip -> world, ACTIVE (v_world = q v_chip q*), Hamilton scalar-first" if active_ok and not
                       passive_ok else "UNDECIDED"),
        "world_frame": "ENU w.r.t. MAGNETIC north (x east, y magnetic north, z up)" if enu_ok else "UNDECIDED",
        "gravity_register_sign": ("same sign as the accelerometer: points UP (+9.81 on z when flat), i.e. it is "
                                  "-g, the reaction to gravity" if sign_same else "opposite to the accelerometer"),
        "our_transform_validated": bool(ours_ok),
        "max_residual_deg_our_transform": max(f["residual_deg_our_transform"] for f in facts.values()),
        "min_residual_deg_if_sign_ignored": min(f["residual_deg_if_sign_ignored"] for f in facts.values()),
        "passive_hypothesis_max_error_deg": max(f["angle_up_passive_deg"] for f in facts.values()),
    }


def run_static_poses(log: ImuLog, windows: dict[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    windows = windows or STATIC_WINDOWS
    facts = {name: pose_facts(log, w) for name, w in windows.items()}
    return {"source": log.source, "provenance": log.meta.get("provenance", {}), "poses": facts,
            "decision": decide(facts)}


def twin_static_poses() -> dict[str, Any]:
    """Run the static-pose scenario on a private in-process twin and decide (satsim required)."""
    from ..core.data.satsim_loader import record_scenario

    log, _truth = record_scenario(STATIC_POSES_SCENARIO)
    return run_static_poses(log)
