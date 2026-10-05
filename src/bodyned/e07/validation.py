"""Gravity-vector validation of the quaternion pipeline (task 7.4). The algorithm never reads truth.

Two comparisons, both in the FRD body frame with gravity pointing DOWN (see docs/E7_FRAME_CONVENTIONS.md):

* PIPELINE check: predicted g_body (from the BNO055 quaternion and g_NED) vs the chip's gravity register, on every
  sample with a fused quaternion. The chip derives that register from its own quaternion, so this tests the frame
  conventions, scaling and the transformation code end to end (expect quantisation-level residuals).
* PHYSICAL check: predicted g_body vs the raw accelerometer, on quasi-static samples only
  (:mod:`bodyned.e07.selection`). This includes the chip's attitude error and accelerometer noise and bias.

Statistics per comparison and per segment (hover / forward / yaw_sweep / pitch_ramp ...): residual vector
(per-axis bias and RMS), residual norm (m/s^2) and angular error (deg) with mean, RMS, p95, max.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import frames as F
from ..core import metrics as M
from ..core.data.schema import ImuLog
from .selection import SelectionRule, select


@dataclass
class ValidationResult:
    source: str
    provenance_line: str
    g_ned: float
    selection: dict[str, Any]
    pipeline: dict[str, Any]
    physical: dict[str, Any]
    physical_excluded: dict[str, Any]
    by_segment: dict[str, dict[str, Any]]
    arrays: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    quality: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "provenance": self.provenance_line, "g_ned_mps2": self.g_ned,
                "selection": self.selection, "pipeline_vs_gravity_register": self.pipeline,
                "physical_vs_accelerometer_quasi_static": self.physical,
                "physical_vs_accelerometer_excluded_samples": self.physical_excluded,
                "by_segment": self.by_segment, "quality_flags": self.quality}


def predicted_and_measured(log: ImuLog, g: float = F.G_CHALLENGE) -> dict[str, np.ndarray]:
    """g_pred (from q), g_reg (gravity register) and g_acc (accelerometer), all FRD, gravity down."""
    q = log.quat
    nq = np.linalg.norm(q, axis=1)
    valid = np.isfinite(nq) & (nq > 0.5)                 # 0 before the chip's fusion starts
    qn = np.where(valid[:, None], q, np.array([1.0, 0, 0, 0]))
    q_ned = F.q_flu_enu_to_frd_ned(qn / np.linalg.norm(qn, axis=1, keepdims=True))
    g_pred = F.predict_gravity_body(q_ned, g)
    g_reg = -F.flu_to_frd(log.grav) if log.has("gravx", "gravy", "gravz") else np.full_like(g_pred, np.nan)
    g_acc = -F.flu_to_frd(log.accel)
    reg_ok = valid & np.all(np.isfinite(g_reg), axis=1) & (np.linalg.norm(np.nan_to_num(g_reg), axis=1) > 1.0)
    return {"valid": valid, "reg_ok": reg_ok, "g_pred": g_pred, "g_reg": g_reg, "g_acc": g_acc, "q_ned": q_ned}


def _report(pred: np.ndarray, meas: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    if not mask.any():
        return {"n": 0, "status": "NOT AVAILABLE (no samples)"}
    r = M.residual_report(pred[mask], meas[mask])
    r["n"] = int(mask.sum())
    return r


def validate(log: ImuLog, rule: SelectionRule = SelectionRule(), mode: str | None = None,
             g: float = F.G_CHALLENGE, qc: bool = True) -> ValidationResult:
    """``mode`` None = ``both`` (rule AND flight-plan label) when the log has segment labels, else ``rule``.
    ``qc``: exclude samples flagged bad by :mod:`bodyned.e07.quality` (NACK rows, stuck images, saturation, a stuck
    gyro axis) from every statistic; the flag counts are reported."""
    if mode is None:
        mode = "both" if log.segment is not None and any(str(s) for s in log.segment) else "rule"
    pm = predicted_and_measured(log, g)
    valid, reg_ok = pm["valid"], pm["reg_ok"]
    quality: dict[str, Any] = {}
    if qc and log.has("ax", "ay", "az", "gx", "gy", "gz"):
        from .quality import flags

        fq = flags(log)
        quality = fq["counts"]
        valid = valid & ~fq["bad"]
        reg_ok = reg_ok & ~fq["bad"]
    sel, info = select(log, rule, mode)
    phys = sel & valid
    excl = (~sel) & valid
    seg = log.segment if log.segment is not None else np.full(len(log), "", dtype=object)
    by_seg: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(str(s) for s in seg):
        m = np.array([str(s) == name for s in seg])
        by_seg[name or "(unlabelled)"] = {
            "n_samples": int(m.sum()), "n_quasi_static": int((m & phys).sum()),
            "pipeline": _report(pm["g_pred"], pm["g_reg"], m & reg_ok),
            "physical_quasi_static": _report(pm["g_pred"], pm["g_acc"], m & phys),
            "physical_excluded": _report(pm["g_pred"], pm["g_acc"], m & excl),
        }
    v_reg = M.vector_residuals(pm["g_pred"], pm["g_reg"])
    v_acc = M.vector_residuals(pm["g_pred"], pm["g_acc"])
    arrays = {"t": log.t, "valid": valid, "reg_ok": reg_ok, "selected": sel, "angle_reg_deg": v_reg["angle_deg"],
              "angle_acc_deg": v_acc["angle_deg"], "res_acc": v_acc["residual"], "res_reg": v_reg["residual"],
              "segment": seg}
    info["n_valid_quaternion"] = int(valid.sum())
    return ValidationResult(source=log.source, provenance_line=log.provenance_line(), g_ned=g, selection=info,
                            pipeline=_report(pm["g_pred"], pm["g_reg"], reg_ok),
                            physical=_report(pm["g_pred"], pm["g_acc"], phys),
                            physical_excluded=_report(pm["g_pred"], pm["g_acc"], excl),
                            by_segment=by_seg, arrays=arrays, quality=quality)


def plot_validation(res: ValidationResult, path, label: str | None = None):
    """Angular error vs time for both checks, excluded samples shaded, plus per-axis accelerometer residual."""
    from ..core import plotting as P

    a = res.arrays
    fig, (ax1, ax2) = P.figure(2, 1, size=(9.0, 6.0), sharex=True)
    t = a["t"]
    P.shade_mask(ax1, t, a["valid"] & ~a["selected"], label="excluded (not quasi-static)")
    ax1.semilogy(t[a["reg_ok"]], np.maximum(a["angle_reg_deg"][a["reg_ok"]], 1e-4), ".", ms=1.5,
                 label="pipeline: predicted vs gravity register")
    m = a["valid"] & a["selected"]
    ax1.semilogy(t[m], np.maximum(a["angle_acc_deg"][m], 1e-4), ".", ms=1.5,
                 label="physical: predicted vs accelerometer (quasi-static)")
    mx = a["valid"] & ~a["selected"]
    ax1.semilogy(t[mx], np.maximum(a["angle_acc_deg"][mx], 1e-4), ".", ms=1, color="0.6",
                 label="accelerometer, excluded samples")
    ax1.set_ylabel("angular error (deg)")
    ax1.legend(fontsize=7, loc="upper left")
    seg = a["segment"]
    edges = [i for i in range(1, len(seg)) if seg[i] != seg[i - 1]]
    for i in edges:
        ax1.axvline(t[i], color="k", lw=0.5, alpha=0.4)
        ax1.text(t[i], ax1.get_ylim()[1], str(seg[i]), fontsize=6, rotation=90, va="top")
    for k, name in enumerate("xyz"):
        ax2.plot(t[m], a["res_acc"][m, k], ".", ms=1.2, label=f"residual {name} (FRD)")
    ax2.set_ylabel("accel residual (m/s^2)")
    ax2.set_xlabel("t (s)")
    ax2.legend(fontsize=7, loc="upper left")
    return P.save(fig, path, label)
