"""Hook for satsim's all-repos integration check (``satsim scenario run scenarios/all_repos.yaml``):
``bodyned.satsim_seam.probe(twin) -> {"ok": bool, "detail": str}``. satsim imports it only when present.

What it runs (this repo's real code, nothing mocked):

1. Against the twin it is given, READ-ONLY: ``satsim_client.kit.connect("imu", twin=twin).open()`` (open only
   reads the chip id and revision; no mode or unit writes, the twin is not advanced), then one register-block read
   through the HAL's own bus, decoded by ``bodyned.core.data.satsim_loader.decode_block`` and pushed through the
   E7 transformation. In a free-falling LEO twin the gravity register is zero (the fusion sees no gravity), which
   is reported, not failed.
2. A private in-process run of the e07 scenario (12 s, event clock) through ``bodyned.e07.validation.validate``:
   the pipeline residual must be at quantisation level (< 0.1 deg) and the hover physical residual < 5 deg.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _given_twin(twin) -> str:
    from satsim_client import kit

    from .core import frames as F
    from .core.data.satsim_loader import CHIP_ID, decode_block, read_block

    dev = kit.connect("imu", twin=twin)
    dev.open()
    try:
        d = decode_block(read_block(dev.bus, dev.addr))
    finally:
        dev.close()
    qn = float(np.linalg.norm(d["qua"]))
    if abs(qn - 1.0) > 0.02:
        raise AssertionError(f"BNO055 at 0x{dev.addr:02x}: |q| = {qn:.3f} (fusion not running?)")
    gn = float(np.linalg.norm(d["grv"]))
    if gn > 5.0:
        q_ned = F.q_flu_enu_to_frd_ned(d["qua"] / qn)
        res = float(F.vector_angle_deg(F.predict_gravity_body(q_ned), -F.flu_to_frd(d["grv"])))
        if res > 0.2:
            raise AssertionError(f"given twin: gravity residual {res:.3f} deg")
        tail = f"gravity residual {res:.3f} deg"
    else:
        tail = f"|gravity register| {gn:.2f} m/s^2 (free fall: no gravity check on this twin)"
    return f"given twin: chip 0x{CHIP_ID:02X} at 0x{dev.addr:02x}, |q| {qn:.4f}, {tail}"


def _private_e07() -> str:
    from .core.data.satsim_loader import record_scenario
    from .e07.pipeline import E07_SCENARIO
    from .e07.validation import validate

    log, _ = record_scenario(E07_SCENARIO, duration_s=12.0, name="e07_hover_forward_yaw")
    res = validate(log)
    pmax = res.pipeline["angle_deg"]["max"]
    phys = res.physical["angle_deg"]["mean"]
    if not (pmax < 0.1 and phys < 5.0):
        raise AssertionError(f"e07 run: pipeline max {pmax:.3f} deg, hover physical {phys:.2f} deg")
    return f"e07 12 s TWIN: pipeline max {pmax:.3f} deg (n={res.pipeline['n']}), hover physical {phys:.2f} deg"


def probe(twin) -> dict[str, Any]:
    try:
        a = _given_twin(twin)
        b = _private_e07()
    except Exception as e:  # noqa: BLE001 - the hook reports, satsim decides the row
        return {"ok": False, "detail": f"{type(e).__name__}: {e}"[:300]}
    return {"ok": True, "detail": f"{a}; {b}"}
