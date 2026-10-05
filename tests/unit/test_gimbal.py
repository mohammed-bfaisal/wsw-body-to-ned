"""Gimbal-lock demonstration (task 7.5)."""

import numpy as np

from bodyned.core import quat as Q
from bodyned.e07 import gimbal as Gm


def test_sensitivity_grows_like_one_over_cos():
    c = Gm.conditioning([0.0, 60.0, 85.0, 89.0, 89.9])
    ratio = c["euler_sensitivity"] / c["analytic_1_over_cos"]
    assert np.all(ratio >= 0.99) and np.all(ratio <= 2.01)
    assert c["euler_sensitivity"][-1] > 500 and np.isclose(c["euler_sensitivity"][0], 1.0, atol=1e-3)
    assert np.all(np.diff(c["euler_condition"]) > 0)


def test_noise_amplification_euler_vs_quaternion():
    m = Gm.noise_amplification([0.0, 85.0, 89.9], 0.1, n=3000)
    assert np.allclose(m["quaternion_gain"], 1.0, atol=1e-9)          # the quaternion carries the injected error
    assert m["euler_extraction_gain"][0] < 1.1
    assert m["euler_extraction_gain"][1] > 5 and m["euler_extraction_gain"][2] > 100
    assert m["yaw_err_rms_deg"][2] > 30 * m["yaw_err_rms_deg"][0]
    assert np.allclose(m["euler_forward_gain"], 1.0, atol=0.1)        # forward (angles -> DCM) is not amplified


def test_singular_point_is_flagged_not_garbage():
    q = Q.from_euler_zyx(0.3, np.pi / 2 - 1e-8, 0.2)
    e = Q.euler_zyx(q)
    assert e.singular.all() and np.isfinite(e.angles).all()
    assert np.isclose(e.angles[0], 0.3 - 0.2, atol=1e-6)               # yaw - roll is what remains defined


def test_vertical_pass():
    vp = Gm.vertical_pass()
    assert vp.err_quaternion_deg.max() < 1e-9
    assert np.abs(np.diff(vp.euler_from_q_deg[:, 0])).max() > 45.0    # yaw jumps over the top
    assert vp.max_yaw_rate_dps > 1e4
    assert np.nanmax(vp.err_euler_integration_deg) > 1e5 * vp.err_quaternion_deg.max()
    fo = Gm.vertical_pass(integrator="euler")
    assert np.nanmax(fo.err_euler_integration_deg) > np.nanmax(vp.err_euler_integration_deg)


def test_table_and_figure(tmp_path):
    rows = Gm.summary_table([0.0, 89.9])
    md = Gm.table_markdown(rows)
    assert "SIMULATED" in md and md.count("\n|") >= 3
    p = Gm.plot_gimbal(tmp_path / "g.png")
    assert p.exists() and p.stat().st_size > 20_000
