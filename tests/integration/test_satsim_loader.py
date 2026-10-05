"""satsim register loader. Skips with 'satsim not installed' when satsim is absent; uses a PRIVATE in-process twin
(the shared twin is only peeked at read-only)."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bodyned.core import quat as Q
from bodyned.core.data import satsim_loader as S

REPO = Path(__file__).resolve().parents[2]
SCEN = REPO / "scenarios" / "e07_hover_forward_yaw.yaml"


def test_decode_block_scale_factors():
    """Synthetic register image -> physical values with the datasheet scale factors."""
    vals = [100, -200, 981, 16, 32, -48, 160, 0, -16, 16 * 90, 16 * 10, -16 * 5, 16384, 0, 0, 0, 5, 6, 7, 0, 0, 981]
    raw = struct.pack("<3h3h3h3h4h3h3h", *vals) + struct.pack("b", 25) + bytes([0b11_10_01_00])
    d = S.decode_block(raw)
    assert np.allclose(d["acc"], [1, -2, 9.81]) and np.allclose(d["mag"], [1, 2, -3])
    assert np.allclose(d["gyr"], [10, 0, -1]) and np.allclose(d["eul"], [90, 10, -5])
    assert np.allclose(d["qua"], [1, 0, 0, 0]) and np.allclose(d["grv"], [0, 0, 9.81])
    assert d["temp"] == 25 and d["calib"] == (3, 2, 1, 0)


def test_endpoint_from_file(tmp_path):
    f = tmp_path / "ep.json"
    f.write_text(json.dumps({"endpoints": [{"name": "bno055_i2c", "host": "127.0.0.1", "port": 17710}]}))
    assert S.endpoint("bno055_i2c", f) == ("127.0.0.1", 17710)
    with pytest.raises(KeyError):
        S.endpoint("nope", f)
    with pytest.raises(FileNotFoundError):
        S.endpoint("bno055_i2c", tmp_path / "missing.json")


def test_without_satsim_raises_clearly():
    code = ("import sys; sys.modules['satsim'] = None; sys.modules['satsim_client'] = None\n"
            "from bodyned.core.data import satsim_loader as S\n"
            "assert not S.satsim_available()\n"
            "try:\n    S.record_scenario('x.yaml')\nexcept S.SatsimUnavailable as e:\n    print('OK', e)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       env={"PYTHONPATH": str(REPO / "src"), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert r.returncode == 0, r.stderr
    assert "OK satsim not installed" in r.stdout


@pytest.fixture(scope="module")
def e07_twin():
    if not S.satsim_available():
        pytest.skip("satsim not installed")
    return S.record_scenario(SCEN, duration_s=24.0)


@pytest.mark.satsim
def test_record_scenario_register_level(e07_twin):
    log, truth = e07_twin
    assert log.source == "TWIN" and log.meta["provenance"]["source"] == "TWIN"
    assert "not been measured on hardware" in log.meta["provenance"]["sentence"]
    assert not log.missing_required()
    ok = np.isfinite(log.columns["qw"]) & (np.linalg.norm(log.quat, axis=1) > 0.5)
    assert ok.sum() > 2000                                   # 100 Hz after the 0.65 s boot
    assert np.allclose(np.linalg.norm(log.quat[ok], axis=1), 1, atol=2e-3)
    assert set(log.segment[ok]) >= {"hover", "forward", "yaw_sweep"}
    # gravity register magnitude = g within quantisation
    assert abs(np.median(np.linalg.norm(log.grav[ok], axis=1)) - 9.80665) < 0.02
    assert truth is not None and truth["schema"].startswith("satsim-truth")


@pytest.mark.satsim
def test_twin_quaternion_is_scalar_first_wxyz(e07_twin):
    """Known rotation: the yaw sweep at 30 dps must appear as rotation about the quaternion's z (index 3) with
    a scalar part first, i.e. BNO055 order (w, x, y, z) as the Adafruit driver reads it."""
    log, _ = e07_twin
    m = (log.segment == "yaw_sweep") & np.isfinite(log.columns["qw"])
    q = log.quat[m]
    d = Q.multiply(Q.conjugate(q[:-100]), q[100:])          # 1 s apart
    rv = Q.log_map(d)
    axis = np.mean(rv / np.linalg.norm(rv, axis=1, keepdims=True), axis=0)
    rate = np.degrees(np.median(np.linalg.norm(rv, axis=1)))
    assert abs(rate - 30.0) < 3.0, rate
    assert abs(abs(axis[2]) - 1) < 0.05, axis


@pytest.mark.satsim
def test_provenance_and_scenario_segments_not_from_truth(e07_twin):
    log, truth = e07_twin
    segs = log.meta["segments"]
    assert segs[0] == {"kind": "hover", "t_start": 0.0, "t_end": 10.0}
    # labels come from the scenario's motion plan (same numbers as truth's motion_segments, different source)
    assert [s["kind"] for s in segs] == [s["kind"] for s in truth["motion_segments"]]


@pytest.mark.satsim
def test_our_scenario_file_matches_satsim_and_runs(need_satsim):
    import yaml

    ours = yaml.safe_load(SCEN.read_text())
    theirs_p = REPO.parent / "wsw-satsim" / "scenarios" / "e07_hover_forward_yaw.yaml"
    if theirs_p.exists():
        theirs = yaml.safe_load(theirs_p.read_text())
        theirs.pop("probe", None)
        assert ours == theirs
    from satsim.scenario.runner import ScenarioRunner

    r = ScenarioRunner(ours, "e07_hover_forward_yaw")
    rep = r.run()
    assert rep.passed, [c.__dict__ for c in rep.checks]
