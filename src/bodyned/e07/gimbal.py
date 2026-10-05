"""Gimbal-lock demonstration (task 7.5): ZYX Euler angles become ill-conditioned near +-90 deg pitch; the
quaternion form of the same transformation does not. SIMULATED (analytic attitudes, seeded noise).

Three views, all in FRD -> NED with yaw-pitch-roll = intrinsic Z-Y'-X'':

1. Conditioning of Euler EXTRACTION: the Jacobian J = d(yaw, pitch, roll) / d(small body rotation), found by finite
   differences through our own ``to_euler``. Its largest singular value (deg of Euler change per deg of rotation)
   grows like 1/cos(pitch); its condition number is infinite at 90 deg.
2. Noise: 0.1 deg (per axis, 1 sigma) of attitude noise. Extracted yaw/roll errors are amplified by ~1/cos(pitch);
   the quaternion's error is the injected 0.1 deg at every pitch. Injecting 0.1 deg into the Euler angles
   themselves and building the DCM forward is NOT amplified: the ill-conditioning is in the inverse map and in the
   Euler-rate kinematics, which view 3 shows.
3. A simulated vertical nose-up pass: a constant body rate pitches the vehicle over (within 0.04 deg of) the
   vertical. The quaternion (exact exponential-map integration) is smooth to 1e-13 deg; the extracted yaw and roll
   jump by ~79 deg between consecutive 50 Hz samples; integrating the Euler-rate equations (with their 1/cos(pitch)
   terms) demands yaw rates of 1.8e4 deg/s (RK4) to 4.6e4 deg/s (first order) and leaves 0.18 deg / 0.76 deg of
   attitude error from a single pass (numbers for the defaults; see the report table).

NASA-INSPIRATION:
  source:   nasa/gunns@b633c7617d26eb41f6e0ab85f0dfb055761d4a47  aspects/dynamics/GunnsDynEulerBase.cpp::update (TOLSING)
  licence:  NOSA-1.3
  role:     DESIGN-REFERENCE
  what we took:   the idea of reporting a singularity flag instead of garbage angles near +-90 deg (via to_euler).
  what we changed and why: the demonstration quantifies conditioning and noise amplification; no GUNNS code used.
  verified by:    tests/unit/test_gimbal.py::test_singular_point_is_flagged_not_garbage
NASA-INSPIRATION:
  source:   nasa/muscat@d8a0739426a23b3e25dc66e0fa4b7152972c11df  Supporting_Functions/attitude_math/func_quat2euler.m
  licence:  Apache-2.0
  role:     ORACLE
  what we took:   nothing copied; its pitch clamp at +-90 deg is contrasted with our flagged extraction.
  what we changed and why: we flag the singularity rather than clamp silently.
  verified by:    tests/oracle/test_oracle_muscat.py::test_func_quat2euler_and_clamp
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import quat as Q

SEQ = "ZYX"
DEFAULT_PITCHES = np.array([0.0, 30.0, 45.0, 60.0, 75.0, 80.0, 85.0, 88.0, 89.0, 89.5, 89.9, 89.99])


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def euler_jacobian(q: np.ndarray, h: float = 1e-7) -> np.ndarray:
    """3x3 Jacobian of (yaw, pitch, roll) w.r.t. a small rotation vector applied in the body frame (central
    differences; the singular band is disabled so the regular branch is differentiated)."""
    J = np.empty((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        ap = Q.to_euler(Q.multiply(q, Q.exp_map(e)), SEQ, singular_tol_rad=0.0).angles
        am = Q.to_euler(Q.multiply(q, Q.exp_map(-e)), SEQ, singular_tol_rad=0.0).angles
        J[:, k] = _wrap(ap - am) / (2 * h)
    return J


def conditioning(pitch_deg, yaw_deg: float = 30.0, roll_deg: float = 20.0) -> dict[str, np.ndarray]:
    """Sensitivity (largest singular value) and condition number of the extraction Jacobian vs pitch, plus the
    analytic 1/cos(pitch) for comparison. The quaternion map has sensitivity 1 and condition number 1."""
    p = np.atleast_1d(np.asarray(pitch_deg, float))
    sens, cond = np.empty_like(p), np.empty_like(p)
    for i, pi in enumerate(p):
        q = Q.from_euler_zyx(np.radians(yaw_deg), np.radians(pi), np.radians(roll_deg))
        s = np.linalg.svd(euler_jacobian(q), compute_uv=False)
        sens[i], cond[i] = s[0], s[0] / max(s[-1], 1e-300)
    return {"pitch_deg": p, "euler_sensitivity": sens, "euler_condition": cond,
            "analytic_1_over_cos": 1.0 / np.abs(np.cos(np.radians(p))), "quaternion_sensitivity": np.ones_like(p)}


def noise_amplification(pitch_deg, noise_deg: float = 0.1, n: int = 4000, seed: int = 1,
                        yaw_deg: float = 30.0, roll_deg: float = 20.0) -> dict[str, np.ndarray]:
    """Monte-Carlo with ``noise_deg`` (per axis, 1 sigma) attitude noise.

    Returns per pitch: rms total Euler-angle error / rms total injected rotation (``euler_extraction_gain``), the
    same for yaw alone and roll alone, the quaternion attitude-error gain (1 by construction of the metric: it is
    the angle actually injected), the fraction of samples flagged singular, and the forward check
    (``euler_forward_gain``: noise in the angles -> DCM rotation error / injected angle norm)."""
    p = np.atleast_1d(np.asarray(pitch_deg, float))
    rng = np.random.default_rng(seed)
    sig = np.radians(noise_deg)
    out = {k: np.empty_like(p) for k in ("euler_extraction_gain", "yaw_err_rms_deg", "roll_err_rms_deg",
                                         "pitch_err_rms_deg", "quaternion_gain", "quaternion_err_rms_deg",
                                         "singular_fraction", "euler_forward_gain")}
    for i, pi in enumerate(p):
        ang = np.radians([yaw_deg, pi, roll_deg])
        q = Q.from_euler(ang, SEQ)
        eps = rng.normal(0.0, sig, (n, 3))
        qn = Q.multiply(q, Q.exp_map(eps))
        e = Q.to_euler(qn, SEQ)
        d = _wrap(e.angles - ang)
        inj = np.sqrt(np.mean(np.sum(eps * eps, axis=1)))
        out["euler_extraction_gain"][i] = np.sqrt(np.mean(np.sum(d * d, axis=1))) / inj
        out["yaw_err_rms_deg"][i] = np.degrees(np.sqrt(np.mean(d[:, 0] ** 2)))
        out["pitch_err_rms_deg"][i] = np.degrees(np.sqrt(np.mean(d[:, 1] ** 2)))
        out["roll_err_rms_deg"][i] = np.degrees(np.sqrt(np.mean(d[:, 2] ** 2)))
        qe = Q.angle_between(qn, q)
        out["quaternion_err_rms_deg"][i] = np.degrees(np.sqrt(np.mean(qe * qe)))
        out["quaternion_gain"][i] = np.sqrt(np.mean(qe * qe)) / inj
        out["singular_fraction"][i] = float(np.mean(e.singular))
        en = ang + rng.normal(0.0, sig, (n, 3))
        fe = Q.angle_between(Q.from_euler(en, SEQ), q)
        out["euler_forward_gain"][i] = np.sqrt(np.mean(fe * fe)) / sig / np.sqrt(3.0)
    out["pitch_deg"] = p
    return out


def euler_rates(euler: np.ndarray, w_body: np.ndarray) -> np.ndarray:
    """ZYX Euler-angle rates from body rates (p, q, r): the classical kinematics with 1/cos(pitch)."""
    _, th, ph = euler
    p, q, r = w_body
    c = np.cos(th)
    return np.array([(q * np.sin(ph) + r * np.cos(ph)) / c,
                     q * np.cos(ph) - r * np.sin(ph),
                     p + (q * np.sin(ph) + r * np.cos(ph)) * np.tan(th)])


@dataclass
class VerticalPass:
    t: np.ndarray
    q_exact: np.ndarray
    euler_from_q_deg: np.ndarray
    singular: np.ndarray
    euler_integrated_deg: np.ndarray
    err_quaternion_deg: np.ndarray
    err_euler_integration_deg: np.ndarray
    max_yaw_rate_dps: float


def vertical_pass(pitch0_deg: float = 70.0, pitch_rate_dps: float = 10.0, yaw_rate_dps: float = 0.02,
                  duration_s: float = 4.0, dt: float = 0.02, integrator: str = "rk4") -> VerticalPass:
    """Constant body rate (0, pitch_rate, yaw_rate) from pitch0: passes over (within ~0.04 deg of) the vertical when
    pitch0 + rate * duration > 90. Reference = exact exponential-map propagation (constant rate).

    Defaults: a 50 Hz log rate (dt = 0.02 s) and a small yaw rate so the path passes close to the vertical; the
    Euler-rate ODE is integrated with RK4 (``integrator="rk4"``) or first-order Euler (``"euler"``), the quaternion
    with the exact exponential map."""
    w = np.radians([0.0, pitch_rate_dps, yaw_rate_dps])
    n = int(round(duration_s / dt))
    t = np.arange(n + 1) * dt
    q0 = Q.from_euler_zyx(0.0, np.radians(pitch0_deg), 0.0)
    q_ref = Q.normalize(Q.multiply(q0, Q.exp_map(np.outer(t, w))))         # exact for a constant rate
    q_num = Q.integrate_series(q0, np.tile(w, (n, 1)), dt, "exact")
    e = Q.to_euler(q_ref, SEQ)
    eul = np.empty((n + 1, 3))
    eul[0] = np.radians([0.0, pitch0_deg, 0.0])
    max_rate = 0.0
    for i in range(n):                                                     # the Euler-rate ODE
        k1 = euler_rates(eul[i], w)
        if integrator == "euler":
            eul[i + 1] = eul[i] + dt * k1
        else:
            k2 = euler_rates(eul[i] + 0.5 * dt * k1, w)
            k3 = euler_rates(eul[i] + 0.5 * dt * k2, w)
            k4 = euler_rates(eul[i] + dt * k3, w)
            eul[i + 1] = eul[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        max_rate = max(max_rate, float(np.abs(k1[0])))
    with np.errstate(invalid="ignore", over="ignore"):
        q_eul = Q.from_euler(np.where(np.isfinite(eul), eul, 0.0), SEQ)
    err_e = np.degrees(Q.angle_between(q_eul, q_ref))
    err_e[~np.all(np.isfinite(eul), axis=1)] = np.nan
    return VerticalPass(t=t, q_exact=q_ref, euler_from_q_deg=np.degrees(e.angles), singular=e.singular,
                        euler_integrated_deg=np.degrees(eul),
                        err_quaternion_deg=np.degrees(Q.angle_between(q_num, q_ref)),
                        err_euler_integration_deg=err_e, max_yaw_rate_dps=float(np.degrees(max_rate)))


def summary_table(pitches=DEFAULT_PITCHES, noise_deg: float = 0.1, seed: int = 1) -> list[dict[str, Any]]:
    c = conditioning(pitches)
    m = noise_amplification(pitches, noise_deg, seed=seed)
    rows = []
    for i, p in enumerate(c["pitch_deg"]):
        rows.append({"pitch_deg": float(p), "euler_sensitivity": float(c["euler_sensitivity"][i]),
                     "analytic_1_over_cos": float(c["analytic_1_over_cos"][i]),
                     "euler_condition": float(c["euler_condition"][i]),
                     "yaw_err_rms_deg": float(m["yaw_err_rms_deg"][i]),
                     "roll_err_rms_deg": float(m["roll_err_rms_deg"][i]),
                     "euler_extraction_gain": float(m["euler_extraction_gain"][i]),
                     "quaternion_err_rms_deg": float(m["quaternion_err_rms_deg"][i]),
                     "quaternion_gain": float(m["quaternion_gain"][i]),
                     "euler_forward_gain": float(m["euler_forward_gain"][i]),
                     "singular_fraction": float(m["singular_fraction"][i])})
    return rows


def table_markdown(rows: list[dict[str, Any]], noise_deg: float = 0.1) -> str:
    head = (f"| pitch (deg) | Euler sensitivity (deg/deg) | 1/cos(pitch) | condition number | yaw err rms (deg) | "
            f"roll err rms (deg) | Euler gain | quaternion err rms (deg) | quaternion gain | singular flagged |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n")
    body = "".join(
        f"| {r['pitch_deg']:g} | {r['euler_sensitivity']:.3g} | {r['analytic_1_over_cos']:.3g} | "
        f"{r['euler_condition']:.3g} | {r['yaw_err_rms_deg']:.3g} | {r['roll_err_rms_deg']:.3g} | "
        f"{r['euler_extraction_gain']:.3g} | {r['quaternion_err_rms_deg']:.3g} | {r['quaternion_gain']:.3g} | "
        f"{100 * r['singular_fraction']:.0f}% |\n" for r in rows)
    return head + body + (f"\nNoise: {noise_deg} deg per axis (1 sigma) on the attitude, 4000 samples per row, seed 1. "
                          "Gain = rms output angle error / rms injected rotation. SIMULATED.\n")


def plot_gimbal(path, label: str | None = "SIMULATED (analytic attitudes, seeded noise)", noise_deg: float = 0.1):
    from ..core import plotting as P

    sweep = np.concatenate([np.linspace(-89.9, 89.9, 361), [-89.99, 89.99]])
    sweep.sort()
    c = conditioning(sweep)
    m = noise_amplification(sweep, noise_deg, n=1500)
    vp = vertical_pass()
    fig, axes = P.figure(1, 3, size=(13.0, 4.2))
    ax = axes[0]
    ax.semilogy(c["pitch_deg"], c["euler_sensitivity"], label="Euler ZYX extraction (numeric)")
    ax.semilogy(c["pitch_deg"], c["analytic_1_over_cos"], "--", lw=0.8, label="1/cos(pitch)")
    ax.semilogy(c["pitch_deg"], c["quaternion_sensitivity"], label="quaternion")
    ax.set_xlabel("pitch (deg)")
    ax.set_ylabel("sensitivity (deg per deg)")
    ax.set_title("conditioning")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.semilogy(m["pitch_deg"], m["yaw_err_rms_deg"], label="yaw error (Euler)")
    ax.semilogy(m["pitch_deg"], m["roll_err_rms_deg"], label="roll error (Euler)")
    ax.semilogy(m["pitch_deg"], m["pitch_err_rms_deg"], label="pitch error (Euler)")
    ax.semilogy(m["pitch_deg"], m["quaternion_err_rms_deg"], label="quaternion attitude error")
    ax.set_xlabel("pitch (deg)")
    ax.set_ylabel(f"rms error (deg), {noise_deg} deg noise")
    ax.set_title("noise amplification")
    ax.legend(fontsize=7)
    ax = axes[2]
    ax.plot(vp.t, vp.euler_from_q_deg[:, 0], lw=2.5, label="yaw from q")
    ax.plot(vp.t, vp.euler_from_q_deg[:, 1], label="pitch from q")
    ax.plot(vp.t, vp.euler_from_q_deg[:, 2], "--", label="roll from q (overlaps yaw)")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("Euler angle (deg)")
    ax.set_title("vertical nose-up pass")
    ax2 = ax.twinx()
    ax2.semilogy(vp.t, np.maximum(vp.err_euler_integration_deg, 1e-15), "k:", lw=1.2,
                 label="error: Euler-rate integration (RK4)")
    ax2.semilogy(vp.t, np.maximum(vp.err_quaternion_deg, 1e-15), "m:", lw=1.2, label="error: quaternion integration")
    ax2.set_ylabel("attitude error (deg, log)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6, loc="center left")
    return P.save(fig, path, label)
