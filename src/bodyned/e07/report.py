"""E7 report (task 7.8): a two-page Markdown + PDF report with the frame-convention table, residual statistics,
the gimbal-lock figure and table, and an explicit data-provenance line. One report = one data source (TWIN,
REPLAY, REAL or SYNTHETIC); sources are never mixed in a headline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..core.data.schema import TWIN_SENTENCE
from . import gimbal as Gm
from .validation import ValidationResult, plot_validation

CONVENTION_ROWS = [
    ("BNO055 quaternion (0x20-0x27)", "(w,x,y,z), Hamilton, chip -> world, ACTIVE"),
    ("BNO055 world frame", "ENU w.r.t. magnetic north (x E, y N_mag, z up); NOT NED"),
    ("gravity register (0x2E-0x33)", "same sign as accelerometer: +9.81 on z when flat (points UP)"),
    ("body frame", "chip FLU (x fwd, y left, z up); report frame FRD"),
    ("attitude used", "q_FRD->NED = q(C_ENU->NED) x q_BNO x q(C_FRD->FLU)"),
    ("prediction", "g_pred = q* (0,0,+g_NED) q (challenge formula, q_NED->Body = q*)"),
    ("measurement", "g_meas = -C_FLU->FRD @ register (sign flip = reaction to gravity)"),
]
NOT_MEASURED = "NOT MEASURED"


def _fmt(s: dict[str, Any] | None, unit: str = "deg") -> str:
    """One line from a metrics.summary dict."""
    if not s or s.get("n", 0) == 0:
        return "n=0 (no samples)"
    return f"n={s['n']}: mean {s['mean']:.3g}, RMS {s['rms']:.3g}, p95 {s['p95']:.3g}, max {s['max']:.3g} {unit}"


def stats_table(res: ValidationResult) -> str:
    lines = ["| comparison | segment | n | angle mean / RMS / p95 / max (deg) | norm RMS (m/s^2) | bias x, y, z FRD (m/s^2) |",
             "|---|---|---|---|---|---|"]

    def row(name: str, seg: str, r: dict[str, Any]) -> None:
        if not r or r.get("n", 0) == 0:
            lines.append(f"| {name} | {seg} | 0 | (no samples) | | |")
            return
        a = r["angle_deg"]
        b = ", ".join(f"{x:+.3f}" for x in r["bias_xyz"])
        lines.append(f"| {name} | {seg} | {r['n']} | {a['mean']:.3g} / {a['rms']:.3g} / {a['p95']:.3g} / "
                     f"{a['max']:.3g} | {r['norm_mps2']['rms']:.3g} | {b} |")

    row("pipeline: predicted vs gravity register", "all", res.pipeline)
    for seg, d in res.by_segment.items():
        row("pipeline: predicted vs gravity register", seg, d["pipeline"])
    row("physical: predicted vs accelerometer", "selected (quasi-static)", res.physical)
    for seg, d in res.by_segment.items():
        if d["physical_quasi_static"].get("n", 0):
            row("physical: predicted vs accelerometer", seg, d["physical_quasi_static"])
    row("physical, EXCLUDED samples (for contrast)", "not quasi-static", res.physical_excluded)
    return "\n".join(lines)


def provenance_block(res: ValidationResult) -> str:
    src = res.source
    lines = [f"**Data provenance:** {res.provenance_line}"]
    if src == "TWIN" and TWIN_SENTENCE not in res.provenance_line:
        lines.append(f"**{TWIN_SENTENCE}**")
    if src != "REAL":
        lines.append(f"Real BNO055 logs: {NOT_MEASURED} (none supplied yet; run `bodyned run --source csv:<log.csv>` "
                     "on a real log, the pipeline is unchanged).")
    return "  \n".join(lines)


def build_markdown(res: ValidationResult, gimbal_rows: list[dict[str, Any]], figs: dict[str, str],
                   score: dict[str, Any] | None, frame_evidence: dict[str, Any] | None,
                   extra: dict[str, Any] | None = None) -> str:
    sel = res.selection
    rule = sel["rule"]
    vp = (extra or {}).get("vertical_pass", {})
    md = [f"# WSW 2026 Experiment 7 - body-to-NED transform with the BNO055 quaternion ({res.source})", "",
          provenance_block(res), "",
          "## 1. Frame conventions (docs/E7_FRAME_CONVENTIONS.md)", "",
          "| quantity | value |", "|---|---|"]
    md += [f"| {a} | {b} |" for a, b in CONVENTION_ROWS]
    if frame_evidence:
        d = frame_evidence["decision"]
        md += ["", f"Decided by static poses on the {frame_evidence.get('source', 'TWIN')} data: residual with this "
               f"transform <= {d['max_residual_deg_our_transform']:.3f} deg; with the gravity sign ignored "
               f">= {d['min_residual_deg_if_sign_ignored']:.1f} deg; passive-quaternion hypothesis off by up to "
               f"{d['passive_hypothesis_max_error_deg']:.1f} deg."]
    md += ["", "## 2. Gravity-vector residuals", "",
           f"g_NED = (0, 0, +{res.g_ned:g}) m/s^2. Sample selection: mode `{sel['mode']}`; rule |gyro| < "
           f"{rule['gyro_max_dps']:g} dps and | |a| - {rule['g']:g} | < {rule['accel_tol_mps2']:g} m/s^2 over "
           f"{rule['window_s']:g} s; labels accepted: {', '.join(sel['accept_labels'])}. Selected "
           f"{sel['n_selected']} of {sel['n_total']} samples ({sel['n_valid_quaternion']} with a fused quaternion).",
           "", stats_table(res), "",
           "Reading: the PIPELINE row validates the whole quaternion chain (conventions, scaling, transformation): the "
           "chip computes its gravity register from its own quaternion, so agreement is limited only by register "
           "quantisation. The PHYSICAL rows compare with the raw accelerometer on quasi-static samples and therefore "
           "include the chip's attitude error and accelerometer error.", ""]
    if score:
        md += ["Scoring against the twin's truth sidecar (TWIN only; the algorithm never reads it): chip fused tilt "
               f"error {_fmt(score['tilt_error_deg'])}; accelerometer vs true specific force "
               f"{_fmt(score['accel_vs_true_specific_force_deg'])}.", ""]
    md += [f"![residuals]({figs['validation']})", "",
           "## 3. Gimbal lock: Euler ZYX vs quaternion", "", Gm.table_markdown(gimbal_rows), ""]
    if vp:
        md += [f"Vertical nose-up pass (constant body rate over the vertical, 50 Hz): quaternion integration error "
               f"{vp['quat_err_max_deg']:.2g} deg; Euler-rate integration error {vp['euler_rk4_err_max_deg']:.3g} deg "
               f"(RK4) / {vp['euler_fo_err_max_deg']:.3g} deg (first order) with yaw rates up to "
               f"{vp['max_yaw_rate_dps']:.3g} deg/s; extracted yaw jumps {vp['max_yaw_jump_deg']:.3g} deg between "
               "samples.", ""]
    worst = max(gimbal_rows, key=lambda r: r["pitch_deg"] if r["pitch_deg"] < 89.95 else -1)
    md += [f"![gimbal]({figs['gimbal']})", "",
           "Conclusion: the quaternion transform carries the injected 0.1 deg unchanged at every pitch (gain "
           f"{min(r['quaternion_gain'] for r in gimbal_rows):.3f}-{max(r['quaternion_gain'] for r in gimbal_rows):.3f}),"
           " while ZYX Euler extraction amplifies it by about 1/cos(pitch) (x"
           f"{worst['euler_extraction_gain']:.0f} at {worst['pitch_deg']:g} deg) and is undefined at 90 deg, where "
           "this library returns finite angles and a singular flag.", ""]
    return "\n".join(md)


def write_pdf(path: Path, md_text: str, figs: dict[str, Path], label: str) -> Path:
    """Two pages: (1) provenance, conventions, residual table, residual figure; (2) gimbal table and figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    sec = md_text.split("## 3.")
    page1 = sec[0].split("![residuals]")[0]
    page2 = "## 3." + sec[1].split("![gimbal]")[0] if len(sec) > 1 else ""
    with PdfPages(path) as pdf:
        for text, fig_path in ((page1, figs["validation"]), (page2, figs["gimbal"])):
            fig = plt.figure(figsize=(8.27, 11.69))
            clean = "\n".join(_wrap(line.replace("**", "").replace("`", ""), 135) for line in text.splitlines())
            fig.text(0.04, 0.985, clean, family="monospace", fontsize=5.0, va="top", ha="left")
            img = mpimg.imread(str(fig_path))
            ax = fig.add_axes((0.04, 0.03, 0.92, 0.40))
            ax.imshow(img)
            ax.axis("off")
            fig.text(0.04, 0.008, label, fontsize=6, color="0.35")
            pdf.savefig(fig, dpi=300)
            plt.close(fig)
    return path


def _wrap(line: str, width: int) -> str:
    if len(line) <= width:
        return line
    out, cur = [], ""
    for word in line.split(" "):
        if len(cur) + len(word) + 1 > width:
            out.append(cur)
            cur = "    " + word
        else:
            cur = f"{cur} {word}" if cur else word
    out.append(cur)
    return "\n".join(out)


def write_report(res: ValidationResult, out_dir: str | Path, score: dict[str, Any] | None = None,
                 frame_evidence: dict[str, Any] | None = None, gimbal_seed: int = 1) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    label = {"TWIN": "SIMULATED via satsim (TWIN)", "SYNTHETIC": "SIMULATED synthetic",
             "REPLAY": "REPLAY of a recorded dataset", "REAL": "REAL log"}[res.source]
    figs = {"validation": plot_validation(res, out / "e07_residuals.png", label),
            "gimbal": Gm.plot_gimbal(out / "e07_gimbal.png")}
    rows = Gm.summary_table(seed=gimbal_seed)
    vp = Gm.vertical_pass()
    vpf = Gm.vertical_pass(integrator="euler")
    extra = {"vertical_pass": {"quat_err_max_deg": float(vp.err_quaternion_deg.max()),
                               "euler_rk4_err_max_deg": float(np.nanmax(vp.err_euler_integration_deg)),
                               "euler_fo_err_max_deg": float(np.nanmax(vpf.err_euler_integration_deg)),
                               "max_yaw_rate_dps": vp.max_yaw_rate_dps,
                               "max_yaw_jump_deg": float(np.abs(np.diff(vp.euler_from_q_deg[:, 0])).max())}}
    md = build_markdown(res, rows, {k: v.name for k, v in figs.items()}, score, frame_evidence, extra)
    md_path = out / "e07_report.md"
    md_path.write_text(md, encoding="utf-8")
    pdf_path = write_pdf(out / "e07_report.pdf", md, figs, label)
    results = {"schema": "bodyned-e07-results-v1", "label": label, "validation": res.to_dict(),
               "gimbal_table": rows, "score_vs_truth": score, "frame_conventions": frame_evidence, **extra}
    if res.source == "TWIN":
        results["sentence"] = TWIN_SENTENCE
    json_path = out / "e07_results.json"
    json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return {"markdown": md_path, "pdf": pdf_path, "json": json_path, **figs}
