"""E7 gravity validation on the satsim e07 scenario (private in-process twin, SIMULATED via satsim)."""

from pathlib import Path

import numpy as np
import pytest

from bodyned.core.data.satsim_loader import satsim_available

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run():
    if not satsim_available():
        pytest.skip("satsim not installed")
    from bodyned.core.data.satsim_loader import record_scenario
    from bodyned.e07.scoring import score_attitude
    from bodyned.e07.validation import validate

    log, truth = record_scenario(REPO / "scenarios" / "e07_hover_forward_yaw.yaml")
    return log, validate(log), score_attitude(log, truth)


@pytest.mark.satsim
def test_pipeline_check_on_twin(run):
    _, res, _ = run
    assert res.source == "TWIN"
    assert res.pipeline["n"] > 5800
    assert res.pipeline["angle_deg"]["max"] < 0.1
    for seg in ("hover", "forward", "yaw_sweep", "pitch_ramp"):
        assert res.by_segment[seg]["pipeline"]["angle_deg"]["p95"] < 0.06, seg


@pytest.mark.satsim
def test_physical_check_uses_hover_only_and_matches_truth_tilt(run):
    log, res, score = run
    assert res.selection["mode"] == "both"
    assert res.by_segment["hover"]["n_quasi_static"] > 800
    assert res.by_segment["forward"]["n_quasi_static"] == 0
    phys = res.physical["angle_deg"]["mean"]
    hover_tilt = [v for k, v in score["by_segment"].items() if k.startswith("hover")][0]["tilt_error_deg"]["mean"]
    # the accelerometer residual is the chip's tilt error plus accelerometer error (< 1 deg vs true force)
    assert abs(phys - hover_tilt) < 1.0, (phys, hover_tilt)
    assert score["accel_vs_true_specific_force_deg"]["p95"] < 1.0


@pytest.mark.satsim
def test_excluded_samples_reported(run):
    _, res, _ = run
    assert res.physical_excluded["n"] > 4000
    assert np.isfinite(res.physical_excluded["angle_deg"]["mean"])
