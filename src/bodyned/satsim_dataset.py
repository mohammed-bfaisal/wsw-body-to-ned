"""satsim's own dataset format for E7 (request bodyned-01, DONE in satsim 96954a7, 706bd8a, 33e8db8).

satsim now carries the BNO055 fused GRAVITY (GRV_DATA 0x2E-0x33) and LINEAR ACCELERATION (LIA_DATA 0x28-0x2D)
registers in ``ImuSample.gravity_mps2`` / ``linear_mps2`` (contract row 5, optional, hash-neutral), in the replay
trace and in ``satsim dataset record`` ``imu.csv`` (columns ``gravx..linz``). This module uses that directly:

* :func:`record_dataset` runs ``satsim.dataset.record`` on the e07 scenario (private in-process twin, event clock);
* :func:`load_dataset` reads a satsim dataset directory (``imu.csv`` + ``truth.json`` + ``dataset.json``) with the
  core CSV loader (satsim's header names are already aliases), labels segments from the flight plan
  (``truth.json`` ``motion_segments``, which is the scenario's motion plan) and keeps satsim's provenance;
* :func:`replay_log` plays a ``trace.satsim`` through the REPLAY HAL driver (``ReplayImu``) and takes gravity from
  the sample itself, so a replay-driver run is validated against the chip's gravity register.

Lives outside ``core/`` on purpose: the vendored bundle (dist/core_vendor) is unchanged by this follow-up.
satsim is optional: it is imported only inside the functions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .core.data.loaders import load_any
from .core.data.satsim_loader import _need_satsim, rows_to_log
from .core.data.schema import ImuLog, label_segments

REPO = Path(__file__).resolve().parents[2]
SCENARIO = REPO / "scenarios" / "e07_hover_forward_yaw.yaml"


def record_dataset(out: str | Path, duration_s: float | None = None, seed: int | None = None,
                   profile: str | None = None, scenario: str | Path = SCENARIO) -> dict[str, Any]:
    """``satsim dataset record`` of the e07 scenario into ``out``; returns satsim's dataset.json."""
    _need_satsim()
    from satsim import dataset

    return dataset.record(Path(scenario), Path(out), profile=profile, seed=seed, duration_s=duration_s)


def load_dataset(path: str | Path, source: str = "REPLAY") -> tuple[ImuLog, dict[str, Any] | None]:
    """(log, truth-or-None) from a satsim dataset directory (or its imu.csv). Truth is for scoring only."""
    p = Path(path)
    d = p if p.is_dir() else p.parent
    log = load_any(d / "imu.csv" if p.is_dir() else p, source=source)
    truth = json.loads((d / "truth.json").read_text(encoding="utf-8")) if (d / "truth.json").exists() else None
    meta_p = d / "dataset.json"
    if meta_p.exists():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        prov = m.get("provenance") or {k: m.get(k) for k in ("satsim_version", "satsim_commit", "seed", "profile",
                                                             "output_hash")}
        if "provenance" not in m and isinstance(m.get("scenario"), dict):
            prov["scenario"] = m["scenario"].get("name")
        log.meta["provenance"] = {**log.meta.get("provenance", {}), **prov, "source": source}
    if log.segment is None and truth and truth.get("motion_segments"):
        log.columns["segment"] = label_segments(log.t, truth["motion_segments"])
    return log, truth


def replay_log(trace_path: str | Path, segments: list[dict[str, Any]] | None = None) -> ImuLog:
    """Every IMU sample of a satsim trace through the REPLAY HAL driver; gravity/linear from the sample
    (``gravity_mps2`` / ``linear_mps2``; NaN when the recording did not carry them)."""
    _need_satsim()
    from satsim.hal.base import HalTimeout
    from satsim.hal.imu import ReplayImu

    dev = ReplayImu(str(trace_path))
    dev.open()
    dev.start()
    rows: list[list[float]] = []
    nan3 = (np.nan,) * 3
    try:
        while True:
            try:
                s = dev.read()
            except HalTimeout:
                break
            cal = s.calib if s.calib is not None else (np.nan,) * 4
            rows.append([float(s.prov.t_sensor), *s.accel_mps2, *s.gyro_dps, *s.mag_ut,
                         *(s.quat_wxyz or (np.nan,) * 4), *(s.gravity_mps2 or nan3), *(s.euler_deg or nan3),
                         *(s.linear_mps2 or nan3), s.temp_c if s.temp_c is not None else np.nan, *cal])
    finally:
        dev.close()
    log = rows_to_log(rows, {"source": "REPLAY",
                             "provenance": {"source": "REPLAY", "trace": Path(trace_path).as_posix()}})
    if segments:
        log.columns["segment"] = label_segments(log.t, segments)
    return log
