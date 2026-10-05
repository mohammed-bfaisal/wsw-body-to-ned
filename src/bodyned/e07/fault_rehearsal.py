"""Fault rehearsal (PLAN_00 Appendix T8) on the satsim fault catalogue for E7 (satsim docs/FAULTS_BY_EXPERIMENT.md:
``imu_drop``, ``imu_stuck``, ``imu_saturation``, ``bus_nack``, ``imu_gyro_stuck_axis``, ``imu_mag_disturbance``).

Each fault is injected for 2 s at t = 5 s into a 12 s private e07 run (hover, then forward flight). Graceful means:
no crash, the fault is DETECTED by :mod:`bodyned.e07.quality` (or, for the magnetic disturbance, shown to be harmless
to the gravity check), bad samples are excluded, and the remaining residuals stay honest. TWIN data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .quality import flags
from .validation import validate

FAULTS: list[tuple[str, dict[str, Any], str]] = [
    ("imu_drop", {}, "gap_before"),
    ("imu_stuck", {}, "gap_before"),          # the event stream publishes nothing while stuck -> a 2 s gap
    ("imu_saturation", {}, "saturated"),
    ("bus_nack", {}, "nan"),
    ("imu_gyro_stuck_axis", {}, "gyro_axis_stuck"),
    ("imu_mag_disturbance", {}, "mag_jump"),
]
T0, DUR, RUN_S = 5.0, 2.0, 12.0


def rehearse(kinds: list[str] | None = None) -> list[dict[str, Any]]:
    from ..core.data.satsim_loader import record_scenario
    from .pipeline import E07_SCENARIO

    base_log, _ = record_scenario(E07_SCENARIO, duration_s=RUN_S, name="e07_hover_forward_yaw")
    base = validate(base_log)
    rows = []
    for kind, params, flag in FAULTS:
        if kinds and kind not in kinds:
            continue
        row: dict[str, Any] = {"fault": kind, "expected_flag": flag}
        try:
            log, _ = record_scenario(E07_SCENARIO, duration_s=RUN_S, name="e07_hover_forward_yaw",
                                     faults=[{"kind": kind, "at": T0, "duration": DUR, "params": params}])
            q = flags(log)
            win = (log.t >= T0 - 0.05) & (log.t <= T0 + DUR + 0.2)
            res = validate(log)
            row.update({
                "crashed": False, "samples": len(log), "flag_count": int(q[flag].sum()),
                "flag_in_window": int((q[flag] & win).sum()), "flag_outside_window": int((q[flag] & ~win).sum()),
                "max_gap_s": q["counts"]["max_gap_s"], "excluded_bad": int(q["bad"].sum()),
                "pipeline_max_deg": res.pipeline.get("angle_deg", {}).get("max", float("nan")),
                "physical_hover_mean_deg": res.physical.get("angle_deg", {}).get("mean", float("nan")),
                "baseline_physical_hover_mean_deg": base.physical["angle_deg"]["mean"],
            })
            row["detected"] = row["flag_in_window"] > 0
        except Exception as e:  # noqa: BLE001 - a crash is a finding, recorded not raised
            row.update({"crashed": True, "error": f"{type(e).__name__}: {e}", "detected": False})
        rows.append(row)
    return rows


def table_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["| fault (2 s at t=5 s) | crashed | detected by | flagged samples in / outside window | max gap (s) | "
             "pipeline max (deg) | hover physical mean (deg), baseline |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("crashed"):
            lines.append(f"| {r['fault']} | YES: {r['error']} | | | | | |")
            continue
        lines.append(f"| {r['fault']} | no | {r['expected_flag'] if r['detected'] else 'NOT DETECTED'} | "
                     f"{r['flag_in_window']} / {r['flag_outside_window']} | {r['max_gap_s']:.2f} | "
                     f"{r['pipeline_max_deg']:.3f} | {r['physical_hover_mean_deg']:.2f}, "
                     f"{r['baseline_physical_hover_mean_deg']:.2f} |")
    return "\n".join(lines) + "\n\nTWIN data: This result is from the digital twin; it has not been measured on hardware.\n"


def _nan_safe(x) -> float:
    return float(x) if x is not None and np.isfinite(x) else float("nan")
