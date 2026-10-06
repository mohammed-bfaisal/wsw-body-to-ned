"""Frame-check logic on synthetic static poses (no satsim). The synthetic generator is written in our own
convention, so this tests the decision logic, not the chip; the chip evidence is the twin test."""

import numpy as np

from bodyned.core import frames as F
from bodyned.core import quat as Q
from bodyned.core.data.schema import ImuLog
from bodyned.core.sim.trajectory import static_pose
from bodyned.e07 import frame_check as fc


def _three_pose_log():
    poses = [Q.from_euler_zyx(np.pi / 2, 0, 0), Q.from_euler_zyx(np.pi / 2, np.radians(30), 0),
             Q.from_euler_zyx(np.pi / 2, 0, np.radians(90))]
    parts = [static_pose(q, n=200, seed=i).log for i, q in enumerate(poses)]
    cols = {k: np.concatenate([p.columns[k] for p in parts]) for k in parts[0].columns}
    cols["t"] = np.arange(len(cols["t"])) / 100.0
    return ImuLog(cols, {"source": "SYNTHETIC"}), {"flat": (0.5, 2.0), "pitched_30deg": (2.5, 4.0),
                                                   "rolled_90deg": (4.5, 6.0)}


def test_decision_on_synthetic_poses():
    log, wins = _three_pose_log()
    res = fc.run_static_poses(log, wins)
    d = res["decision"]
    assert d["quaternion"].startswith("chip -> world, ACTIVE")
    assert d["world_frame"].startswith("ENU")
    assert d["gravity_register_sign"].startswith("same sign")
    assert d["our_transform_validated"] and d["max_residual_deg_our_transform"] < 0.2
    assert d["min_residual_deg_if_sign_ignored"] > 179.0
    assert d["passive_hypothesis_max_error_deg"] > 30.0


def test_wrong_quaternion_meaning_is_detected():
    """If a logger stored the conjugate (world -> chip), the active hypothesis must fail."""
    log, wins = _three_pose_log()
    q = Q.conjugate(log.quat)
    for i, c in enumerate(("qw", "qx", "qy", "qz")):
        log.columns[c] = q[:, i]
    assert fc.run_static_poses(log, wins)["decision"]["quaternion"] == "UNDECIDED"


def test_gravity_residual_invariant_to_heading():
    q = Q.from_euler_zyx(0.7, np.radians(25), np.radians(-40))       # FLU -> ENU
    grav = Q.rotate_passive(q, [0, 0, 9.80665])                     # what the chip writes
    for dpsi in np.radians([0, 20, 90, 180]):
        q_h = Q.multiply(Q.from_axis_angle([0, 0, 1], dpsi), q)     # heading error about world up
        g_pred = F.predict_gravity_body(F.q_flu_enu_to_frd_ned(q_h), F.G_STANDARD)
        g_meas = -F.flu_to_frd(grav)
        assert F.vector_angle_deg(g_pred, g_meas) < 1e-6
