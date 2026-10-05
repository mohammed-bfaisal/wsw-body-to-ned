"""ORACLE: nasa/muscat (Apache-2.0) Supporting_Functions/attitude_math/*.m — MATLAB, read as SPECIFICATION only.
MATLAB is never run (PLAN_00 convention 1); the arithmetic of each function is re-implemented below in NumPy,
and each re-implementation is tied to the NASA file by checking that the formula lines exist verbatim in it.

Conventions in the oracle:
* quaternionToRotationMatrix(q): q SCALAR LAST; R = I + 2 qw [qv x] + 2 [qv x]^2, the ACTIVE matrix (= ours).
* func_quat2euler(q): q SCALAR LAST (N x 4); ZYX roll/pitch/yaw; pitch CLAMPED to +-pi/2 when |sinp| >= 1.
* ConvertAttitude(x, 'quaternion', ...): q SCALAR FIRST (Euler parameters, Schaub & Junkins), DCM = PASSIVE [BN];
  '321' angles: C = ROT1(x3) ROT2(x2) ROT3(x1), extraction yaw = atan2(C12, C11), pitch = -asin(C13),
  roll = atan2(C23, C33) (no clamping: asin of a value just above 1 is complex in MATLAB / NaN here).
"""

import numpy as np
import pytest

from bodyned.core import quat as Q

from nasa_helpers import NASA

D = NASA / "nasa/muscat/Supporting_Functions/attitude_math"


def _need(name: str, *lines: str) -> None:
    p = D / name
    if not p.exists():
        pytest.skip(f"unavailable-locally: nasa/muscat/.../{name}")
    text = p.read_text(encoding="utf-8", errors="replace")
    for ln in lines:
        assert ln in text, f"{name} no longer contains {ln!r}: re-read the source and update the port"


# ---- ports (NumPy re-implementations of the MATLAB arithmetic) ----
def muscat_quaternionToRotationMatrix(q):          # q scalar last
    qw = q[3]
    s = np.array([[0, -q[2], q[1]], [q[2], 0, -q[0]], [-q[1], q[0], 0]])
    return np.eye(3) + 2 * qw * s + 2 * s @ s


def muscat_func_quat2euler(q):                      # q (N,4) scalar last -> roll, pitch, yaw
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    qw, qx, qy, qz = q[:, 3], q[:, 0], q[:, 1], q[:, 2]
    roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx ** 2 + qy ** 2))
    sinp = 2 * (qw * qy - qz * qx)
    with np.errstate(invalid="ignore"):
        pitch = np.arcsin(sinp)
    pitch[sinp >= 1] = np.pi / 2
    pitch[sinp <= -1] = -np.pi / 2
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
    return roll, pitch, yaw


def muscat_ConvertAttitude_quat_to_dcm(x):          # x scalar first
    return np.array([[x[0]**2 + x[1]**2 - x[2]**2 - x[3]**2, 2*(x[1]*x[2] + x[0]*x[3]), 2*(x[1]*x[3] - x[0]*x[2])],
                     [2*(x[1]*x[2] - x[0]*x[3]), x[0]**2 - x[1]**2 + x[2]**2 - x[3]**2, 2*(x[2]*x[3] + x[0]*x[1])],
                     [2*(x[1]*x[3] + x[0]*x[2]), 2*(x[2]*x[3] - x[0]*x[1]), x[0]**2 - x[1]**2 - x[2]**2 + x[3]**2]])


def muscat_ConvertAttitude_dcm_to_321(C):
    with np.errstate(invalid="ignore"):
        return np.array([np.arctan2(C[0, 1], C[0, 0]), -np.arcsin(C[0, 2]) if abs(C[0, 2]) <= 1 else np.nan,
                         np.arctan2(C[1, 2], C[2, 2])])


@pytest.fixture(scope="module")
def qs():
    return Q.normalize(np.random.default_rng(11).normal(size=(5000, 4)))


@pytest.mark.oracle
def test_quaternionToRotationMatrix(qs, oracle_record):
    _need("quaternionToRotationMatrix.m", "R = eye(3) + 2*qw*qv_skew + 2*qv_skew^2;", "qw = q(4);")
    err = max(float(np.abs(muscat_quaternionToRotationMatrix(q[[1, 2, 3, 0]]) - Q.to_dcm(q)).max()) for q in qs)
    oracle_record("muscat quaternionToRotationMatrix (scalar-last, active)", err, len(qs))
    assert err < 1e-12


@pytest.mark.oracle
def test_func_quat2euler_and_clamp(qs, oracle_record):
    _need("func_quat2euler.m", "sinp = 2 * (qw .* qy - qz .* qx);", "pitch(sinp >= 1) = pi/2;",
          "pitch(sinp <= -1) = -pi/2;")
    roll, pitch, yaw = muscat_func_quat2euler(qs[:, [1, 2, 3, 0]])
    ours = Q.euler_zyx(qs).angles
    err = np.abs(np.c_[yaw, pitch, roll] - ours).max()
    oracle_record("muscat func_quat2euler vs euler_zyx (away from 90 deg)", err, len(qs))
    assert err < 1e-9
    # clamping at +-90: quaternions whose sinp rounds to >= 1 or <= -1
    edge = Q.from_euler_zyx(np.array([0.3, -0.7]), np.array([np.pi / 2, -np.pi / 2]), np.array([0.1, 0.2]))
    edge = edge * (1 + 1e-12)                       # muscat normalises first; push sinp to the boundary
    _, p_m, _ = muscat_func_quat2euler(edge[:, [1, 2, 3, 0]])
    e = Q.euler_zyx(edge)
    assert np.allclose(np.abs(p_m), np.pi / 2) and np.allclose(e.angles[:, 1], p_m, atol=1e-6)
    assert e.singular.all()                         # we flag it; muscat silently clamps


@pytest.mark.oracle
def test_ConvertAttitude_quaternion_dcm_321(qs, oracle_record):
    _need("ConvertAttitude.m", "C = ROT1(x(3))*ROT2(x(2))*ROT3(x(1));", "newAttitude(:,n) = [atan2(C(1,2),C(1,1));...",
          "-asin(C(1,3));...", "atan2(C(2,3),C(3,3))];")
    err_c = err_e = 0.0
    for q in qs:
        C = muscat_ConvertAttitude_quat_to_dcm(q)   # passive [BN] from scalar-first Euler parameters
        err_c = max(err_c, float(np.abs(C - Q.to_dcm(q).T).max()))
        err_e = max(err_e, float(np.abs(muscat_ConvertAttitude_dcm_to_321(C) - Q.euler_zyx(q).angles).max()))
    oracle_record("muscat ConvertAttitude quaternion->DCM (passive) vs to_dcm^T", err_c, len(qs))
    oracle_record("muscat ConvertAttitude DCM->'321' vs euler_zyx", err_e, len(qs))
    assert err_c < 1e-12 and err_e < 1e-9


@pytest.mark.oracle
def test_ConvertAttitude_has_no_clamp_but_ours_is_finite():
    """At exactly 90 deg, rounding can push C13 past -1: muscat ConvertAttitude's asin then fails (NaN here,
    complex in MATLAB); func_quat2euler clamps; ours returns finite angles and a singular flag."""
    q = Q.from_euler_zyx(0.2, np.pi / 2, 0.0)
    C = Q.to_dcm(q).T
    C[0, 2] = -1.0 - 1e-15
    assert np.isnan(muscat_ConvertAttitude_dcm_to_321(C)[1])
    e = Q.euler_zyx(q)
    assert np.isfinite(e.angles).all() and e.singular.all()
