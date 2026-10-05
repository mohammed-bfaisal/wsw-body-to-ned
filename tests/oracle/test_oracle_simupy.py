"""ORACLE and KNOWN TRAP: nasa/simupy-flight (NOSA-1.3) simupy_flight/kinematics.py::body_to_NED_dcm.

Despite its name, body_to_NED_dcm(phi, theta, psi) returns the NED -> body matrix (a passive C_BN; its first
row is [cos(psi)cos(theta), cos(theta)sin(psi), -sin(theta)]). Our FRD -> NED rotation matrix (active,
v_NED = R v_body) built from the same yaw/pitch/roll therefore equals its TRANSPOSE. kinematics.py needs only
numpy, so it is executed directly from source (no bytecode written; the package __init__ needs erfa and is not
imported).
"""

import numpy as np
import pytest

from bodyned.core import frames as F
from bodyned.core import quat as Q

from nasa_helpers import NASA, load_nasa_module

SRC = NASA / "nasa/simupy-flight/simupy_flight/kinematics.py"


@pytest.fixture(scope="module")
def kin():
    return load_nasa_module(SRC, "simupy_flight_kinematics")


@pytest.mark.oracle
def test_body_to_ned_dcm_is_ned_to_body(kin, oracle_record):
    rng = np.random.default_rng(3)
    err_t = err_direct = 0.0
    for _ in range(2000):
        psi, phi = rng.uniform(-np.pi, np.pi, 2)
        theta = rng.uniform(-1.5, 1.5)
        R = Q.to_dcm(Q.from_euler_zyx(psi, theta, phi))           # ours: FRD -> NED, active
        M = kin.body_to_NED_dcm(phi, theta, psi)
        err_t = max(err_t, float(np.abs(M.T - R).max()))
        err_direct = max(err_direct, float(np.abs(M - R).max()))
    oracle_record("simupy-flight body_to_NED_dcm^T vs FRD->NED to_dcm (2000)", err_t, 2000, "transpose trap")
    assert err_t < 1e-12
    assert err_direct > 0.1                                       # used untransposed it is wrong


@pytest.mark.oracle
def test_gravity_prediction_with_simupy_matrix(kin):
    """g_body = body_to_NED_dcm @ g_NED (the matrix is NED -> body) equals our predict_gravity_body."""
    q = Q.from_euler_zyx(0.4, 0.3, -0.2)
    M = kin.body_to_NED_dcm(-0.2, 0.3, 0.4)
    assert np.allclose(M @ F.gravity_ned(), F.predict_gravity_body(q))
