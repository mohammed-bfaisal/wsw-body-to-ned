"""bodyned-01 DONE (satsim 96954a7, 706bd8a, 33e8db8): satsim's own dataset format and the REPLAY driver carry the
BNO055 gravity register, so the golden set and a replay-driver run are validated against it (shim removed)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from bodyned.core.data.satsim_loader import satsim_available
from bodyned.e07.validation import validate
from bodyned.satsim_dataset import load_dataset

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "data" / "golden_e07"


def _hover_norm(log):
    return np.linalg.norm(log.grav[log.segment == "hover"], axis=1)


def test_golden_is_satsim_format_with_gravity():
    with open(GOLDEN / "imu.csv", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert {"seq", "source", "gx_dps", "gravx", "gravy", "gravz", "linx"} <= set(header)
    log, truth = load_dataset(GOLDEN)
    assert log.source == "REPLAY" and truth is not None
    n = _hover_norm(log)
    assert len(n) > 400 and np.all(np.abs(n - 9.81) < 0.02)
    res = validate(log)
    assert res.pipeline["angle_deg"]["max"] < 0.1


@pytest.mark.skipif(not satsim_available(), reason="satsim not installed")
def test_replay_driver_carries_gravity(tmp_path):
    from bodyned.satsim_dataset import record_dataset, replay_log

    meta = record_dataset(tmp_path, duration_s=8)
    assert meta["scenario"]["name"] == "e07_hover_forward_yaw"
    csv_log, truth = load_dataset(tmp_path)
    rep = replay_log(tmp_path / "trace.satsim", truth["motion_segments"])
    assert rep.source == "REPLAY" and len(rep) == len(csv_log) > 500
    n = _hover_norm(rep)
    assert not np.isnan(rep.grav).any() and np.all(np.abs(n - 9.81) < 0.02)
    assert np.max(np.abs(rep.grav - csv_log.grav)) <= 0.005 + 1e-9      # CSV keeps 2 decimals
    assert validate(rep).pipeline["angle_deg"]["max"] < 0.1
