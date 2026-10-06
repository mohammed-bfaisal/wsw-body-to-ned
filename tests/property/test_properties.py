"""Property tests (Hypothesis) of the vendorable core: library convention Hamilton, scalar first, active."""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from bodyned.core import frames as F
from bodyned.core import quat as Q
from bodyned.core.conventions import Convention, convert

finite = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)
quat_raw = arrays(np.float64, (4,), elements=st.floats(-1, 1, allow_nan=False)).filter(
    lambda a: np.linalg.norm(a) > 1e-3)
vec = arrays(np.float64, (3,), elements=finite)
SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
TAIT_BRYAN = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "xyz", "zyx"]
PROPER = ["XYX", "ZXZ", "ZYZ", "zxz", "yxy"]


def unit(a):
    return Q.normalize(a)


@SETTINGS
@given(quat_raw, vec)
def test_rotate_then_inverse_returns_input(q, v):
    q = unit(q)
    back = Q.rotate_passive(q, Q.rotate_active(q, v))
    assert np.allclose(back, v, atol=1e-9 * max(1.0, np.abs(v).max()))
    assert np.allclose(Q.rotate_active(Q.conjugate(q), Q.rotate_active(q, v)), v,
                       atol=1e-9 * max(1.0, np.abs(v).max()))


@SETTINGS
@given(quat_raw, vec)
def test_q_and_minus_q_same_rotation(q, v):
    q = unit(q)
    assert np.allclose(Q.rotate_active(q, v), Q.rotate_active(-q, v), atol=1e-9 * max(1.0, np.abs(v).max()))
    assert np.allclose(Q.to_dcm(q), Q.to_dcm(-q))
    assert Q.angle_between(q, -q) < 1e-7


@SETTINGS
@given(quat_raw)
def test_dcm_orthonormal_det_plus_one(q):
    r = Q.to_dcm(unit(q))
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0, atol=1e-12)


@SETTINGS
@given(quat_raw, st.sampled_from(TAIT_BRYAN))
def test_tait_bryan_round_trip_away_from_singularity(q, seq):
    q = unit(q)
    e = Q.to_euler(q, seq)
    if np.degrees(e.margin_rad) < 0.5:              # within 0.5 deg of gimbal lock: covered separately
        return
    assert not e.singular
    assert Q.angle_between(Q.from_euler(e.angles, seq), q) < 1e-9
    assert np.all(np.abs(e.angles) <= np.pi + 1e-12)


@SETTINGS
@given(quat_raw, st.sampled_from(PROPER))
def test_proper_euler_round_trip(q, seq):
    q = unit(q)
    e = Q.to_euler(q, seq)
    assert Q.angle_between(Q.from_euler(e.angles, seq), q) < (1e-9 if not e.singular else 2e-6)


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 2**31 - 1))
def test_1000_points_near_singularity(seed):
    """1000 random rotations within 1e-3 rad of +-90 deg pitch (ZYX): finite angles, correct rebuild, and the
    singular flag exactly when the margin is inside the 1e-6 rad band."""
    rng = np.random.default_rng(seed)
    yaw, roll = rng.uniform(-np.pi, np.pi, (2, 1000))
    off = 10 ** rng.uniform(-9, -3, 1000)
    pitch = np.where(rng.random(1000) < 0.5, np.pi / 2 - off, -np.pi / 2 + off)
    q = Q.from_euler_zyx(yaw, pitch, roll)
    e = Q.euler_zyx(q)
    assert np.isfinite(e.angles).all()
    assert Q.angle_between(Q.from_euler(e.angles, "ZYX"), q).max() < 2.1e-6
    clear = np.abs(off - 1e-6) > 1e-9
    assert np.array_equal(e.singular[clear], (off < 1e-6)[clear])


@SETTINGS
@given(quat_raw, st.sampled_from(list(Convention)))
def test_convention_round_trip(q, c):
    q = unit(q)
    assert np.allclose(convert(convert(q, Convention.HAMILTON_SCALAR_FIRST, c), c, Convention.HAMILTON_SCALAR_FIRST), q)


@SETTINGS
@given(quat_raw)
def test_predicted_gravity_has_magnitude_g_and_matches_dcm(q):
    q = unit(q)
    g = F.predict_gravity_body(q, 9.81)
    assert np.isclose(np.linalg.norm(g), 9.81)
    assert np.allclose(g, Q.to_dcm(q).T @ np.array([0, 0, 9.81]))


@SETTINGS
@given(quat_raw, quat_raw)
def test_from_dcm_inverts_to_dcm(a, b):
    for q in (unit(a), unit(b)):
        assert Q.angle_between(Q.from_dcm(Q.to_dcm(q)), q) < 1e-9


@pytest.mark.slow
@settings(max_examples=1, deadline=None)
@given(st.integers(0, 2**31 - 1))
def test_unit_norm_after_1e6_compositions(seed):
    """|q| = 1 is preserved over 1,000,000 compositions with renormalisation (single sequential chain)."""
    rng = np.random.default_rng(seed)
    steps = Q.exp_map(rng.normal(0.0, 0.05, (1000, 3)))     # small random rotations, reused cyclically
    q = Q.IDENTITY.copy()
    worst = 0.0
    for i in range(1_000_000):
        q = Q.normalize(Q.multiply(q, steps[i % 1000]))
        if i % 1000 == 999:
            worst = max(worst, abs(float(np.linalg.norm(q)) - 1.0))
    assert worst < 1e-14
    assert abs(np.linalg.norm(q) - 1.0) < 1e-14
