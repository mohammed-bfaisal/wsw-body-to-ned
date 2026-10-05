"""The sign choice of docs/E7_FRAME_CONVENTIONS.md, justified on the satsim BNO055 (private in-process twin).
SIMULATED via satsim; skips with 'satsim not installed'."""

import pytest

from bodyned.core.data.satsim_loader import satsim_available


@pytest.fixture(scope="module")
def result():
    if not satsim_available():
        pytest.skip("satsim not installed")
    from bodyned.e07.frame_check import twin_static_poses

    return twin_static_poses()


@pytest.mark.satsim
def test_quaternion_is_active_chip_to_world(result):
    d = result["decision"]
    assert d["quaternion"].startswith("chip -> world, ACTIVE")
    assert d["passive_hypothesis_max_error_deg"] > 30


@pytest.mark.satsim
def test_world_frame_is_magnetic_enu(result):
    assert result["decision"]["world_frame"].startswith("ENU")


@pytest.mark.satsim
def test_gravity_register_points_up_like_the_accelerometer(result):
    assert result["decision"]["gravity_register_sign"].startswith("same sign")
    flat = result["poses"]["flat"]
    assert flat["grav_mean"][2] > 9.7                      # +9.81 on z when flat


@pytest.mark.satsim
def test_our_single_transform_validates_and_sign_trap_gives_180(result):
    d = result["decision"]
    assert d["our_transform_validated"] and d["max_residual_deg_our_transform"] < 0.1
    assert d["min_residual_deg_if_sign_ignored"] > 179.5
    assert result["source"] == "TWIN"
