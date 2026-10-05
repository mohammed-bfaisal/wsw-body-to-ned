"""Sample selection and the gravity validation on synthetic data (no satsim)."""

import numpy as np
import pytest

from bodyned.core.data.schema import ImuLog
from bodyned.core.sim.trajectory import SensorModel, generate
from bodyned.e07.selection import SelectionRule, rule_mask, select
from bodyned.e07.validation import plot_validation, validate


@pytest.fixture(scope="module")
def syn():
    return generate(seed=11)


def test_rule_rejects_rotation_and_acceleration():
    n = 300
    t = np.arange(n) / 100.0
    acc = np.tile([0.0, 0.0, 9.81], (n, 1))
    acc[100:110, 0] = 3.0                      # a 0.1 s shove -> norm 10.26
    gyr = np.zeros((n, 3))
    gyr[200:205, 2] = 80.0                     # a fast twitch
    cols = {"t": t, "ax": acc[:, 0], "ay": acc[:, 1], "az": acc[:, 2], "gx": gyr[:, 0], "gy": gyr[:, 1],
            "gz": gyr[:, 2]}
    m = rule_mask(ImuLog(cols, {"source": "SYNTHETIC"}), SelectionRule(window_s=0.5))
    assert not m["accel_ok"][105] and not m["gyro_ok"][202]
    qs = m["quasi_static"]
    assert not qs[100 - 20:110 + 20].any() or not qs[80:130].all()      # window widens the rejection
    assert not qs[76:134].any() and qs[:70].all() and qs[140:170].all()
    assert not qs[176:229].any()


def test_select_modes(syn):
    log = syn.log
    m_rule, info = select(log, mode="rule")
    m_lab, _ = select(log, mode="labels")
    m_both, _ = select(log, mode="both")
    assert info["n_selected"] == m_rule.sum()
    assert set(log.segment[m_lab]) == {"hover"}
    assert (m_both <= m_lab).all() and (m_both <= m_rule).all()
    with pytest.raises(ValueError):
        select(log, mode="psychic")


def test_constant_acceleration_blind_spot_documented(syn):
    """The rule alone accepts the accelerating forward segment (|f| = g / cos(10 deg) is inside the band): the
    equivalence-principle blind spot the selection docstring states. Labels remove it."""
    log = syn.log
    m_rule, _ = select(log, mode="rule")
    fwd = log.segment == "forward"
    assert m_rule[fwd].mean() > 0.9
    res_rule = validate(log, mode="rule")
    res_both = validate(log, mode="both")
    assert res_rule.by_segment["forward"]["physical_quasi_static"]["angle_deg"]["mean"] > 5.0
    assert res_both.by_segment["forward"]["n_quasi_static"] == 0
    assert res_both.physical["angle_deg"]["max"] < 1.0


def test_pipeline_residual_is_quantisation_level(syn):
    res = validate(syn.log)
    assert res.selection["mode"] == "both"           # labels present -> rule AND label by default
    p = res.pipeline
    assert p["n"] == len(syn.log)
    assert p["angle_deg"]["max"] < 0.1               # 2^-14 quaternion and 0.01 m/s^2 gravity quantisation
    assert abs(p["norm_mps2"]["mean"] - (9.81 - 9.80665)) < 0.01   # g_NED = 9.81 (challenge) vs 9.80665 (model)
    for seg, d in res.by_segment.items():
        assert d["pipeline"]["angle_deg"]["max"] < 0.1, seg


def test_physical_residual_reflects_fusion_error():
    small = validate(generate(seed=4, model=SensorModel(fusion_tilt_max_deg=0.1)).log).physical
    big = validate(generate(seed=4, model=SensorModel(fusion_tilt_max_deg=3.0, fusion_tilt_rw_deg=2.0)).log).physical
    assert big["angle_deg"]["rms"] > 3 * small["angle_deg"]["rms"]


def test_a_sign_error_is_caught():
    """Corrupt the pipeline the classic way (gravity register taken with the wrong sign): 180 deg residual."""
    log = generate(seed=2).log
    for c in ("gravx", "gravy", "gravz"):
        log.columns[c] = -log.columns[c]
    assert validate(log).pipeline["angle_deg"]["mean"] > 179.0


def test_quaternion_order_error_is_caught():
    log = generate(seed=2).log
    q = log.quat
    for i, c in enumerate(("qw", "qx", "qy", "qz")):     # scalar-last stored as if scalar-first
        log.columns[c] = q[:, (i + 1) % 4]
    assert validate(log).pipeline["angle_deg"]["mean"] > 20.0


def test_result_dict_and_plot(tmp_path, syn):
    res = validate(syn.log)
    d = res.to_dict()
    assert d["source"] == "SYNTHETIC" and "SIMULATED synthetic" in d["provenance"]
    assert set(d["by_segment"]) == {"hover", "forward", "yaw_sweep", "pitch_ramp"}
    for k in ("mean", "rms", "p95", "max"):
        assert k in d["physical_vs_accelerometer_quasi_static"]["angle_deg"]
    assert len(d["physical_vs_accelerometer_quasi_static"]["bias_xyz"]) == 3
    p = plot_validation(res, tmp_path / "v.png", "SIMULATED synthetic")
    assert p.exists() and p.stat().st_size > 10_000
