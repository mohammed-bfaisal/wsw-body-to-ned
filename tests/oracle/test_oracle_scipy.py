"""Always-available oracle: scipy.spatial.transform.Rotation.
Convention: scipy quaternions are Hamilton, SCALAR LAST, active (Rotation.apply rotates vectors); ours are
scalar first. Every comparison converts explicitly."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from bodyned.core import quat as Q
from bodyned.core.conventions import Convention, convert

SEQS = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "XYX", "XZX", "YXY", "YZY", "ZXZ", "ZYZ"]


@pytest.fixture(scope="module")
def qs():
    return Q.normalize(np.random.default_rng(2026).normal(size=(10_000, 4)))


def _scipy(q):
    return Rotation.from_quat(convert(q, Convention.HAMILTON_SCALAR_FIRST, Convention.HAMILTON_SCALAR_LAST))


@pytest.mark.oracle
def test_dcm_and_rotation(qs, oracle_record):
    r = _scipy(qs)
    err = np.abs(r.as_matrix() - Q.to_dcm(qs)).max()
    v = np.random.default_rng(1).normal(size=(10_000, 3))
    err_v = np.abs(r.apply(v) - Q.rotate_active(qs, v)).max()
    oracle_record("scipy Rotation: as_matrix vs to_dcm (10k)", err, 10_000)
    oracle_record("scipy Rotation: apply vs rotate_active (10k)", err_v, 10_000)
    assert err < 1e-12 and err_v < 1e-12


@pytest.mark.oracle
def test_from_dcm(qs, oracle_record):
    m = _scipy(qs).as_matrix()
    ours = Q.from_dcm(m)
    ref = convert(Rotation.from_matrix(m).as_quat(), Convention.HAMILTON_SCALAR_LAST, Convention.HAMILTON_SCALAR_FIRST)
    err = np.abs(Q.canonical(ours) - Q.canonical(ref)).max()
    oracle_record("scipy Rotation: from_matrix vs from_dcm (10k)", err, 10_000)
    assert err < 1e-12


@pytest.mark.oracle
@pytest.mark.parametrize("seq", SEQS + [s.lower() for s in SEQS])
def test_euler_all_sequences(qs, seq, oracle_record):
    q = qs[:2000]
    ours = Q.to_euler(q, seq).angles
    ref = _scipy(q).as_euler(seq)
    d = (ours - ref + np.pi) % (2 * np.pi) - np.pi
    err = np.abs(d).max()
    err_back = np.abs(Q.canonical(Q.from_euler(ref, seq)) -
                      Q.canonical(convert(Rotation.from_euler(seq, ref).as_quat(), Convention.HAMILTON_SCALAR_LAST,
                                          Convention.HAMILTON_SCALAR_FIRST))).max()
    if seq == "ZYX":
        oracle_record("scipy Rotation: as_euler('ZYX') vs to_euler (2k)", err, 2000)
    assert err < 1e-9 and err_back < 1e-12


@pytest.mark.oracle
def test_slerp_and_rotvec(qs, oracle_record):
    a, b = qs[:200], qs[200:400]
    t = np.linspace(0, 1, 11)
    err = 0.0
    for i in range(200):
        rs = Rotation.from_quat(np.vstack([convert(a[i], Convention.HAMILTON_SCALAR_FIRST,
                                                   Convention.HAMILTON_SCALAR_LAST),
                                           convert(b[i], Convention.HAMILTON_SCALAR_FIRST,
                                                   Convention.HAMILTON_SCALAR_LAST)]))
        ref = Slerp([0, 1], rs)(t).as_quat()
        ours = convert(Q.slerp(a[i], b[i], t), Convention.HAMILTON_SCALAR_FIRST, Convention.HAMILTON_SCALAR_LAST)
        err = max(err, float(np.abs(Q.canonical(ours[:, [3, 0, 1, 2]]) - Q.canonical(ref[:, [3, 0, 1, 2]])).max()))
    rv = _scipy(qs).as_rotvec()
    err_rv = np.abs(Q.log_map(qs) - rv).max()
    oracle_record("scipy Slerp vs slerp (200 pairs x 11)", err, 2200)
    oracle_record("scipy as_rotvec vs log_map (10k)", err_rv, 10_000)
    assert err < 1e-12 and err_rv < 1e-10
