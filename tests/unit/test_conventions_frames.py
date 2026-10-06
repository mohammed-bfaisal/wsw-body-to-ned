"""Convention wrapper and frame utilities."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bodyned.core import frames as F
from bodyned.core import quat as Q
from bodyned.core.conventions import Convention, ConventionMismatchError, Quat, convert


def rq(n, seed=0):
    return Q.normalize(np.random.default_rng(seed).normal(size=(n, 4)))


def a_mat(qbar):
    """Markley & Crassidis 2014 eq. 2.125, scalar-last passive attitude matrix (written from the textbook)."""
    v, s = np.asarray(qbar[:3]), qbar[3]
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (s * s - v @ v) * np.eye(3) + 2 * np.outer(v, v) - 2 * s * vx


def test_scipy_scalar_last_is_reorder():
    q = rq(100)
    r = Rotation.from_quat(convert(q, Convention.HAMILTON_SCALAR_FIRST, Convention.HAMILTON_SCALAR_LAST))
    assert np.allclose(r.as_matrix(), Q.to_dcm(q))


def test_shuster_matrix_is_transpose_and_product_reversed():
    """Shuster/JPL scalar-last: A(q_bar) = R(q_H)^T with the same numbers; A(a (x) b) = A(a) A(b)."""
    q = rq(20, 4)
    for qh, ph in zip(q[:10], q[10:]):
        sa = Quat.of(convert(qh, Convention.HAMILTON_SCALAR_FIRST, Convention.SHUSTER_SCALAR_LAST),
                     Convention.SHUSTER_SCALAR_LAST)
        sb = Quat.of(convert(ph, Convention.HAMILTON_SCALAR_FIRST, Convention.SHUSTER_SCALAR_LAST),
                     Convention.SHUSTER_SCALAR_LAST)
        assert np.allclose(a_mat(sa.data), Q.to_dcm(qh).T)
        assert np.allclose(a_mat((sa * sb).data), a_mat(sa.data) @ a_mat(sb.data))


def test_left_handed_is_conjugate():
    q = rq(5)
    lh = Quat.of(q, Convention.HAMILTON_SCALAR_FIRST).to(Convention.LEFT_HANDED_SCALAR_FIRST)
    assert np.allclose(lh.data, Q.conjugate(q))
    assert np.allclose(lh.hamilton(), q)


def test_left_handed_product_composes_passively():
    q = rq(2, 5)
    a = Quat.of(q[0], Convention.HAMILTON_SCALAR_FIRST).to(Convention.LEFT_HANDED_SCALAR_FIRST)
    b = Quat.of(q[1], Convention.HAMILTON_SCALAR_FIRST).to(Convention.LEFT_HANDED_SCALAR_FIRST)
    assert np.allclose((a * b).to_dcm().T, a.to_dcm().T @ b.to_dcm().T)


def test_refuses_mixed_conventions():
    a = Quat(1, 0, 0, 0)
    b = a.to(Convention.SHUSTER_SCALAR_LAST)
    with pytest.raises(ConventionMismatchError):
        _ = a * b
    with pytest.raises(ConventionMismatchError):
        a.angle_to(b)


def test_quat_wrapper_ops_agree_with_functions():
    q = rq(2, 9)
    a, b = Quat(q[0]), Quat(q[1])
    assert np.allclose((a * b).data, Q.multiply(q[0], q[1]))
    assert np.allclose(a.rotate_active([1, 2, 3]), Q.rotate_active(q[0], [1, 2, 3]))
    assert np.allclose(a.rotate_passive([1, 2, 3]), Q.rotate_passive(q[0], [1, 2, 3]))
    assert np.allclose(a.to_dcm(), Q.to_dcm(q[0]))
    assert "hamilton_wxyz" in repr(a)
    for c in Convention:
        assert np.allclose(a.to(c).to(Convention.HAMILTON_SCALAR_FIRST).data, q[0])
        assert np.isclose(a.to(c).normalized().conjugate().hamilton()[0], q[0][0])


def test_frame_matrices_are_proper_and_involutive():
    for c in (F.C_ENU_TO_NED, F.C_FLU_TO_FRD):
        assert np.isclose(np.linalg.det(c), 1.0)
        assert np.allclose(c @ c, np.eye(3))


def test_enu_ned_vectors():
    assert np.allclose(F.enu_to_ned([1, 2, 3]), [2, 1, -3])
    assert np.allclose(F.ned_to_enu(F.enu_to_ned([1, 2, 3])), [1, 2, 3])
    assert np.allclose(F.frd_to_flu(F.flu_to_frd([1, 2, 3])), [1, 2, 3])


def test_quaternion_reexpression_matches_matrices():
    q = rq(50, 2)
    qn = F.q_flu_enu_to_frd_ned(q)
    lhs = Q.to_dcm(qn)
    rhs = F.C_ENU_TO_NED @ Q.to_dcm(q) @ F.C_FRD_TO_FLU
    assert np.allclose(lhs, rhs)
    assert np.max(Q.angle_between(F.q_frd_ned_to_flu_enu(qn), q)) < 1e-12


def test_level_north_gravity_points_down_in_frd():
    q_level = np.array([1.0, 0, 0, 0])        # FRD aligned with NED
    assert np.allclose(F.predict_gravity_body(q_level), [0, 0, 9.81])


def test_nose_up_pitch_gravity_has_negative_x():
    th = np.radians(30)
    q = Q.from_euler_zyx(0.0, th, 0.0)       # FRD->NED, pitch +30 deg = nose up
    g = F.predict_gravity_body(q)
    assert np.allclose(g, [-9.81 * np.sin(th), 0, 9.81 * np.cos(th)])


def test_vector_angle():
    assert np.isclose(F.vector_angle_deg([1, 0, 0], [0, 1, 0]), 90)
    assert np.isclose(F.vector_angle_deg([1, 0, 0], [1, 1e-9, 0]), np.degrees(1e-9))
