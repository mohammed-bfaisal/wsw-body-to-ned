"""The pure-Python generator (SIMULATED synthetic): physics sanity checks."""

import numpy as np

from bodyned.core import quat as Q
from bodyned.core.sim.trajectory import E07_SEGMENTS, SensorModel, generate, pitch_sweep_quats, static_pose


def test_shape_rate_and_segments():
    s = generate(seed=1)
    log = s.log
    assert len(log) == 100 * sum(seg["duration"] for seg in E07_SEGMENTS)
    assert np.allclose(np.diff(log.t), 0.01)
    assert set(log.segment) == {"hover", "forward", "yaw_sweep", "pitch_ramp"}
    assert log.source == "SYNTHETIC" and not log.missing_required()


def test_hover_accel_is_gravity_and_quaternion_unit():
    s = generate(seed=2)
    hov = s.log.segment == "hover"
    assert abs(np.linalg.norm(s.log.accel[hov], axis=1).mean() - 9.80665) < 0.01
    assert np.allclose(Q.norm(s.log.quat), 1, atol=1e-4)


def test_forward_segment_accelerates():
    s = generate(seed=2)
    fwd = (s.log.segment == "forward") & (s.log.t > 13) & (s.log.t < 17)
    # constant tilt of 10 deg: |f| = g / cos(10 deg)
    assert np.allclose(np.linalg.norm(s.truth["f_true"][fwd], axis=1), 9.80665 / np.cos(np.radians(10)), atol=1e-3)


def test_pitch_reaches_85():
    s = generate(seed=2)
    # truth is FLU->ENU; nose-up pitch in FLU/ENU ZYX is negative about +y (left), so look at |pitch|
    pitch = np.degrees(Q.euler_zyx(s.truth["q_true"]).angles[:, 1])
    assert np.abs(pitch).max() > 84.9


def test_noise_scale_scales_noise():
    a = generate(seed=5, model=SensorModel(noise_scale=0.5)).log
    b = generate(seed=5, model=SensorModel(noise_scale=4.0)).log
    hov = a.segment == "hover"
    assert np.std(b.accel[hov][:, 0] - a.accel[hov][:, 0]) > 0.02


def test_static_pose_gravity():
    q = Q.from_euler_zyx(0.3, 0.2, 0.1)
    s = static_pose(q, n=10)
    assert np.allclose(s.log.grav, Q.rotate_passive(q, [0, 0, 9.80665]), atol=0.006)


def test_pitch_sweep_quats():
    q = pitch_sweep_quats([-89.9, 0, 89.9])
    assert np.allclose(np.degrees(Q.euler_zyx(q).angles[:, 1]), [-89.9, 0, 89.9])
