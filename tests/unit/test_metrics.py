import numpy as np

from bodyned.core import metrics as M


def test_summary_basic_and_empty():
    s = M.summary([3.0, -4.0])
    assert s["n"] == 2 and np.isclose(s["rms"], np.sqrt(12.5)) and s["max"] == 4.0
    assert M.summary([])["n"] == 0


def test_residual_report_axes():
    pred = np.array([[0, 0, 9.81]] * 4)
    meas = pred + [0.1, 0, 0]
    r = M.residual_report(pred, meas)
    assert np.allclose(r["bias_xyz"], [0.1, 0, 0])
    assert np.isclose(r["angle_deg"]["mean"], np.degrees(np.arctan2(0.1, 9.81)))


def test_worst_median_spread():
    w = M.worst_median_spread([1.0, 2.0, 4.0])
    assert w == {"median": 2.0, "worst": 4.0, "spread": 3.0, "n": 3}
