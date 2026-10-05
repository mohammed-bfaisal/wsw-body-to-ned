"""Scoring against a satsim truth sidecar (TWIN only). This is the ONLY e07 module that reads truth; the algorithm
modules (selection, validation, gimbal) never import it (PLAN_00 Appendix T10, enforced by
tests/unit/test_truth_isolation.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import frames as F
from ..core import metrics as M
from ..core import quat as Q
from ..core.data.schema import ImuLog


def truth_columns(truth: dict[str, Any]) -> dict[str, np.ndarray]:
    att = truth["attitude"]
    rows = np.asarray(att["rows"], float).reshape(-1, len(att["columns"]))
    return {c: rows[:, i] for i, c in enumerate(att["columns"])}


def score_attitude(log: ImuLog, truth: dict[str, Any]) -> dict[str, Any]:
    """Tilt error (angle between estimated and true body 'up') and total attitude error of the chip's fused
    quaternion, per flight segment; truth is body(FLU) -> ENU (geographic), the chip is FLU -> ENU (magnetic), so
    the total error includes the heading reference offset while the tilt error does not."""
    tc = truth_columns(truth)
    tt = tc["t"]
    qt = np.stack([tc["qw"], tc["qx"], tc["qy"], tc["qz"]], axis=1)
    idx = np.clip(np.searchsorted(log.t, tt), 0, len(log) - 1)
    close = np.abs(log.t[idx] - tt) < 0.011
    qf = log.quat[idx]
    ok = close & np.isfinite(qf).all(axis=1) & (np.linalg.norm(np.nan_to_num(qf), axis=1) > 0.5)
    up = np.array([0.0, 0.0, 1.0])
    qf_ok = Q.normalize(np.where(ok[:, None], qf, Q.IDENTITY))
    tilt = F.vector_angle_deg(Q.rotate_passive(qf_ok, up), Q.rotate_passive(qt, up))
    total = M.attitude_error_deg(qf_ok, qt)
    f_true = np.stack([tc["fx"], tc["fy"], tc["fz"]], axis=1)
    acc_vs_f = F.vector_angle_deg(log.accel[idx], f_true)
    segs = truth.get("motion_segments") or []
    out: dict[str, Any] = {"source": "TWIN", "n": int(ok.sum()),
                           "tilt_error_deg": M.summary(tilt[ok]), "total_error_deg": M.summary(total[ok]),
                           "accel_vs_true_specific_force_deg": M.summary(acc_vs_f[ok]), "by_segment": {}}
    for s in segs:
        m = ok & (tt >= s["t_start"]) & (tt < s["t_end"])
        key = f"{s['kind']}@{s['t_start']:g}-{s['t_end']:g}s"
        out["by_segment"][key] = {"tilt_error_deg": M.summary(tilt[m]),
                                  "accel_vs_true_specific_force_deg": M.summary(acc_vs_f[m])}
    return out
