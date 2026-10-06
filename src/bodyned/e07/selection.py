"""Which samples may be compared with gravity (task 7.4).

An accelerometer reads pure gravity only when the board does not accelerate. The rule (explicit and documented):

    a sample is QUASI-STATIC when, for every sample in the window of ``window_s`` centred on it,
      (1) |gyro| < gyro_max_dps, and
      (2) | |accel| - g | < accel_tol_mps2.

Defaults and why:
* ``accel_tol_mps2 = 0.3`` and ``g = 9.81``: the challenge's numbers.
* ``gyro_max_dps = 50``: rotation about a point away from the sensor adds centripetal w^2 r and tangential
  acceleration; for a lever arm r <= 0.1 m, w^2 r <= 0.1 m/s^2 needs w <= 1 rad/s (57 dps). The rule also keeps
  the chip's fusion out of fast manoeuvres.
* ``window_s = 0.5``: half a second of agreement at 100 Hz (50 samples) rejects single-sample coincidences.
The T5 twin-sensitivity sweep (``bodyned.e07.sensitivity``) checks these against the worst case across profiles.

Known blind spot, stated rather than hidden: a CONSTANT horizontal acceleration at constant tilt is
indistinguishable from tilt for an accelerometer (equivalence principle). At 10 deg of pitch a multirotor
accelerating at g*tan(10 deg) = 1.7 m/s^2 has |f| = g/cos(10 deg) = 9.96 m/s^2, inside the 0.3 m/s^2 band, so
rule (2) cannot reject it. Externally supplied segment labels (the flight plan) are therefore accepted too:
``mode="labels"`` uses only labels, ``mode="both"`` requires rule AND label.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np

from ..core.data.schema import ImuLog

QUASI_STATIC_LABELS = ("hover", "hold", "static", "constant_velocity", "cruise")


@dataclass(frozen=True)
class SelectionRule:
    gyro_max_dps: float = 50.0
    accel_tol_mps2: float = 0.3
    window_s: float = 0.5
    g: float = 9.81

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _window_all(ok: np.ndarray, half: int) -> np.ndarray:
    """True where every sample within +-half samples is True (edges use the available part)."""
    bad = (~ok).astype(np.int64)
    c = np.concatenate([[0], np.cumsum(bad)])
    n = ok.size
    idx = np.arange(n)
    lo = np.clip(idx - half, 0, n)
    hi = np.clip(idx + half + 1, 0, n)
    return (c[hi] - c[lo]) == 0


def rule_mask(log: ImuLog, rule: SelectionRule = SelectionRule()) -> dict[str, np.ndarray]:
    """Per-sample booleans: ``gyro_ok``, ``accel_ok``, ``instant_ok`` and the windowed ``quasi_static``."""
    t = log.t
    gyro = np.linalg.norm(log.gyro_dps, axis=1)
    acc = np.linalg.norm(log.accel, axis=1)
    gyro_ok = np.isfinite(gyro) & (gyro < rule.gyro_max_dps)
    accel_ok = np.isfinite(acc) & (np.abs(acc - rule.g) < rule.accel_tol_mps2)
    inst = gyro_ok & accel_ok
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.01
    half = max(0, int(round(0.5 * rule.window_s / max(dt, 1e-9))))
    return {"gyro_ok": gyro_ok, "accel_ok": accel_ok, "instant_ok": inst, "quasi_static": _window_all(inst, half)}


def label_mask(log: ImuLog, accept: Iterable[str] = QUASI_STATIC_LABELS) -> np.ndarray | None:
    seg = log.segment
    if seg is None:
        return None
    acc = {a.lower() for a in accept}
    return np.array([str(s).lower() in acc for s in seg], dtype=bool)


def select(log: ImuLog, rule: SelectionRule = SelectionRule(), mode: str = "rule",
           accept_labels: Iterable[str] = QUASI_STATIC_LABELS) -> tuple[np.ndarray, dict[str, Any]]:
    """Final mask and an explanation. ``mode``: ``rule`` | ``labels`` | ``both``."""
    rm = rule_mask(log, rule)
    lm = label_mask(log, accept_labels)
    if mode == "rule":
        mask = rm["quasi_static"]
    elif mode == "labels":
        if lm is None:
            raise ValueError("mode='labels' needs a 'segment' column (externally supplied labels)")
        mask = lm
    elif mode == "both":
        mask = rm["quasi_static"] & (lm if lm is not None else True)
    else:
        raise ValueError(f"unknown selection mode {mode!r}")
    info = {"mode": mode, "rule": rule.as_dict(), "accept_labels": list(accept_labels),
            "n_total": int(mask.size), "n_selected": int(mask.sum()),
            "n_rejected_gyro": int((~rm["gyro_ok"]).sum()), "n_rejected_accel": int((~rm["accel_ok"]).sum()),
            "labels_available": lm is not None}
    return mask, info
