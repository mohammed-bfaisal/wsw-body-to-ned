"""ORACLE: nasa/COTS-Star-Tracker (BSD-3-Clause) py_src/star_tracker/star_tracker/array_transformations.py.

Convention of the oracle: ``quat2attitude_matrix(q13, q4)`` takes a SCALAR-LAST quaternion and returns the
PASSIVE attitude matrix A (Markley & Crassidis 2014 eq. 2.125: reference -> body coordinates);
``rx/ry/rz_passive`` are passive elementary rotations. Ours: Hamilton scalar-first ACTIVE, so
A(q_bar) = to_dcm(q)^T with the same four numbers reordered (Shuster convention, see core/conventions.py).
The module is imported directly (it needs only numpy) by executing its source without writing bytecode.
"""

import numpy as np
import pytest

from bodyned.core import quat as Q
from bodyned.core.conventions import Convention, convert

from nasa_helpers import NASA, load_nasa_module

SRC = NASA / "nasa/COTS-Star-Tracker/py_src/star_tracker/star_tracker/array_transformations.py"


@pytest.fixture(scope="module")
def cots():
    return load_nasa_module(SRC, "cots_array_transformations")


@pytest.mark.oracle
def test_quat2attitude_matrix_10k(cots, oracle_record):
    q = Q.normalize(np.random.default_rng(7).normal(size=(10_000, 4)))
    ql = convert(q, Convention.HAMILTON_SCALAR_FIRST, Convention.SHUSTER_SCALAR_LAST)
    ours = Q.to_dcm(q)
    err = 0.0
    for i in range(q.shape[0]):
        a = cots.quat2attitude_matrix(ql[i, :3], ql[i, 3])
        err = max(err, float(np.abs(a - ours[i].T).max()))
    oracle_record("COTS-ST quat2attitude_matrix vs to_dcm^T (10k)", err, 10_000)
    assert err < 1e-12


@pytest.mark.oracle
def test_passive_elementary_rotations(cots, oracle_record):
    err = 0.0
    for th in np.linspace(-3, 3, 61):
        for ax, f in enumerate((cots.rx_passive, cots.ry_passive, cots.rz_passive)):
            e = np.zeros(3)
            e[ax] = 1.0
            err = max(err, float(np.abs(f(th) - Q.to_dcm(Q.from_axis_angle(e, th)).T).max()))
    oracle_record("COTS-ST r{x,y,z}_passive vs to_dcm(axis)^T", err, 183)
    assert err < 1e-15


@pytest.mark.oracle
def test_attitude_matrix2quat(cots, oracle_record):
    q = Q.normalize(np.random.default_rng(8).normal(size=(2000, 4)))
    err = 0.0
    for qi in q:
        ql = cots.attitude_matrix2quat(Q.to_dcm(qi).T)
        qh = convert(ql, Convention.SHUSTER_SCALAR_LAST, Convention.HAMILTON_SCALAR_FIRST)
        err = max(err, float(np.degrees(Q.angle_between(qh, qi))))
    oracle_record("COTS-ST attitude_matrix2quat vs from_dcm (deg, 2k)", err, 2000)
    assert err < 1e-9
