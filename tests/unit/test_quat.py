"""Unit tests of bodyned.core.quat (library convention: Hamilton, scalar first, active body -> reference)."""

import numpy as np
import pytest

from bodyned.core import quat as Q


def rq(n, seed=0):
    return Q.normalize(np.random.default_rng(seed).normal(size=(n, 4)))


def test_multiply_identity_and_basis():
    i, j, k = np.eye(4)[1], np.eye(4)[2], np.eye(4)[3]
    assert np.allclose(Q.multiply(i, j), k)          # Hamilton: i j = k
    assert np.allclose(Q.multiply(j, i), -k)
    assert np.allclose(Q.multiply(Q.IDENTITY, i), i)


def test_rotate_active_z90_moves_x_to_y():
    q = Q.from_axis_angle([0, 0, 1], np.pi / 2)
    assert np.allclose(Q.rotate_active(q, [1, 0, 0]), [0, 1, 0])
    assert np.allclose(Q.rotate_passive(q, [1, 0, 0]), [0, -1, 0])   # named distinctly: the inverse


def test_dcm_round_trip_and_matches_rotation():
    q = rq(500)
    v = np.random.default_rng(1).normal(size=(500, 3))
    r = Q.to_dcm(q)
    assert np.allclose(np.einsum("nij,nj->ni", r, v), Q.rotate_active(q, v))
    assert np.max(Q.angle_between(Q.from_dcm(r), q)) < 1e-12


def test_from_dcm_all_branches():
    for q in np.eye(4):     # identity, 180 deg about x, y, z -> each Shepperd branch
        assert Q.angle_between(Q.from_dcm(Q.to_dcm(q)), q) < 1e-12


def test_normalize_rejects_zero():
    with pytest.raises(ValueError):
        Q.normalize([0, 0, 0, 0])


def test_conjugate_inverse():
    q = rq(10)
    assert np.allclose(Q.multiply(q, Q.conjugate(q)), [1, 0, 0, 0])
    p = 3.0 * q
    assert np.allclose(Q.multiply(p, Q.inverse(p)), [1, 0, 0, 0])


def test_angle_between_sign_invariant():
    q = rq(50)
    assert np.allclose(Q.angle_between(q, -q), 0, atol=1e-7)
    q2 = Q.multiply(q, Q.from_axis_angle([1, 0, 0], 0.3))
    assert np.allclose(Q.angle_between(q, q2), 0.3)


def test_slerp_endpoints_and_midpoint():
    a = Q.IDENTITY
    b = Q.from_axis_angle([0, 0, 1], 1.0)
    assert np.allclose(Q.slerp(a, b, 0.0), a)
    assert Q.angle_between(Q.slerp(a, b, 1.0), b) < 1e-12
    assert np.isclose(Q.angle_between(a, Q.slerp(a, b, 0.5)), 0.5)


def test_exp_log_inverse_small_and_large():
    rv = np.array([[1e-12, 0, 0], [0.3, -0.2, 0.1], [0, 3.0, 0]])
    assert np.allclose(Q.log_map(Q.exp_map(rv)), rv, atol=1e-12)


def test_rate_integration_exact_vs_first_order():
    w = np.tile([0.0, 0.0, np.radians(30.0)], (1000, 1))
    exact = Q.integrate_series(Q.IDENTITY, w, 0.01, "exact")
    fo = Q.integrate_series(Q.IDENTITY, w, 0.01, "first_order")
    truth = Q.from_axis_angle([0, 0, 1], np.radians(300.0))
    assert Q.angle_between(exact[-1], truth) < 1e-10
    assert np.degrees(Q.angle_between(fo[-1], truth)) < 0.05      # first order: small but non-zero error
    assert np.allclose(Q.norm(fo), 1.0)


@pytest.mark.parametrize("seq", ["ZYX", "XYZ", "ZXZ", "YXY", "zyx", "xzy", "zxz", "xyx"])
def test_euler_round_trip(seq):
    q = rq(300, 3)
    e = Q.to_euler(q, seq)
    assert not e.singular.any()
    assert np.max(Q.angle_between(Q.from_euler(e.angles, seq), q)) < 1e-12


@pytest.mark.parametrize("pitch", [np.pi / 2 - 1e-9, -np.pi / 2 + 3e-7, np.pi / 2])
def test_zyx_singular_band_flags_and_rebuilds(pitch):
    q = Q.from_euler_zyx(0.4, pitch, 0.25)
    e = Q.euler_zyx(q)
    assert e.singular.all()
    assert e.angles[..., 2] == 0.0                     # GUNNS style: third angle forced to 0
    assert Q.angle_between(Q.from_euler(e.angles, "ZYX"), q) < 2e-6
    assert np.all(np.isfinite(e.angles))


def test_zyx_outside_band_not_singular():
    e = Q.euler_zyx(Q.from_euler_zyx(0.4, np.pi / 2 - 1e-5, 0.25))
    assert not e.singular.any()


def test_bad_sequences_rejected():
    for s in ("ZZX", "ZyX", "AB"):
        with pytest.raises((ValueError, KeyError)):
            Q.from_euler([0, 0, 0], s)
