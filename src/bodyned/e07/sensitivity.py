"""Twin-sensitivity analysis (PLAN_00 Appendix T5) for Experiment 7. Every number here is TWIN (or SYNTHETIC with
``synthetic=True``); truth is used for scoring only.

1. Headline metrics on every profile (nominal, quiet x0.5, harsh x2, worst x4) and several seeds: median, worst,
   spread of (a) the pipeline residual (max, deg), (b) the physical hover residual (mean, deg), (c) the chip's
   fused tilt error vs truth (mean, deg).
2. Hyperparameter choice by the WORST case across profiles: the quasi-static rule (no labels) is chosen from a
   grid to minimise the worst-case p95 "contamination" of the selected samples (the angle between the true specific
   force and the true vertical: how far a selected sample is from pure gravity) subject to a minimum coverage.
3. Profile mismatch: the rule tuned on ``nominal`` only, evaluated on every profile, against the worst-case choice.
4. Knob sensitivity: one BNO055 knob at x4 (others nominal), seed 1: change of the physical hover residual.
   Profiles for this are written to ``<out>/profiles`` (never into satsim).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..core import frames as F
from ..core import metrics as M
from ..core import quat as Q
from ..core.data.schema import ImuLog
from .selection import SelectionRule, select
from .validation import validate

SHIPPED = ("nominal", "quiet", "harsh", "worst")
LOCAL_SCALE = {"nominal": 1.0, "quiet": 0.5, "harsh": 2.0, "worst": 4.0}
GRID = {"accel_tol_mps2": (0.05, 0.1, 0.2, 0.3, 0.5), "window_s": (0.25, 0.5, 1.0), "gyro_max_dps": (20.0, 50.0)}
MIN_COVERAGE = 0.10           # a rule must keep at least 10 % of the samples in every run
KNOBS = ("gyro_bias", "gyro_noise", "accel_noise", "accel_bias", "mag_hard_iron")
SENTENCE = "This result is from the digital twin; it has not been measured on hardware."


def _truth_like_from_sidecar(truth: dict[str, Any]) -> dict[str, np.ndarray]:
    from .scoring import truth_columns

    tc = truth_columns(truth)
    return {"t": tc["t"], "q": np.stack([tc["qw"], tc["qx"], tc["qy"], tc["qz"]], axis=1),
            "f": np.stack([tc["fx"], tc["fy"], tc["fz"]], axis=1)}


def _get_run(profile: str, seed: int, duration_s: float | None, synthetic: bool) -> tuple[ImuLog, dict]:
    if synthetic:
        from ..core.sim.trajectory import SensorModel, generate

        k = LOCAL_SCALE.get(Path(profile).name, 1.0)
        syn = generate(seed=seed, model=SensorModel(noise_scale=k))
        return syn.log, {"t": syn.truth["t"], "q": syn.truth["q_true"], "f": syn.truth["f_true"]}
    from ..core.data.satsim_loader import record_scenario
    from .pipeline import E07_SCENARIO

    log, truth = record_scenario(E07_SCENARIO, duration_s=duration_s, profile=profile, seed=seed,
                                 name="e07_hover_forward_yaw")
    return log, _truth_like_from_sidecar(truth)


def _at_truth(log: ImuLog, tl: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    idx = np.clip(np.searchsorted(log.t, tl["t"]), 0, len(log) - 1)
    ok = np.abs(log.t[idx] - tl["t"]) < 0.011
    return idx, ok


def contamination_deg(tl: dict[str, np.ndarray]) -> np.ndarray:
    """Angle between the true specific force and the true body 'up': 0 for pure gravity."""
    up = Q.rotate_passive(tl["q"], np.array([0.0, 0.0, 1.0]))
    return F.vector_angle_deg(tl["f"], up)


def tilt_error_deg(log: ImuLog, tl: dict[str, np.ndarray]) -> float:
    idx, ok = _at_truth(log, tl)
    qf = log.quat[idx]
    ok &= np.isfinite(qf).all(axis=1) & (np.linalg.norm(np.nan_to_num(qf), axis=1) > 0.5)
    if not ok.any():
        return float("nan")
    up = np.array([0.0, 0.0, 1.0])
    e = F.vector_angle_deg(Q.rotate_passive(Q.normalize(qf[ok]), up), Q.rotate_passive(tl["q"][ok], up))
    return float(np.mean(e))


def rule_scores(log: ImuLog, tl: dict[str, np.ndarray], rules: list[SelectionRule]) -> list[dict[str, float]]:
    idx, ok = _at_truth(log, tl)
    cont = contamination_deg(tl)
    out = []
    for r in rules:
        m, _ = select(log, r, "rule")
        sel = ok & m[idx]
        cov = float(sel.sum()) / max(int(ok.sum()), 1)
        c = cont[sel]
        out.append({"coverage": cov, "contam_p95_deg": float(np.percentile(c, 95)) if c.size else float("inf")})
    return out


def _rules() -> list[SelectionRule]:
    return [SelectionRule(gyro_max_dps=g, accel_tol_mps2=a, window_s=w)
            for a, w, g in itertools.product(GRID["accel_tol_mps2"], GRID["window_s"], GRID["gyro_max_dps"])]


def rule_summary(scores: dict[str, list[list[dict[str, float]]]], profiles: list[str], i: int) -> dict[str, float]:
    runs = [s[i] for p in profiles for s in scores[p]]
    c = [r["contam_p95_deg"] for r in runs]
    return {"worst_contam_p95_deg": max(c), "median_contam_p95_deg": float(np.median(c)),
            "worst_coverage": min(r["coverage"] for r in runs)}


def _choose(scores: dict[str, list[list[dict[str, float]]]], profiles: list[str]) -> int:
    """Index of the rule with the smallest worst-case p95 contamination over the given profiles (all seeds), among
    rules whose worst-case coverage is >= MIN_COVERAGE; ties (the constant-acceleration blind spot makes many rules
    share the same worst case) broken by the smaller MEDIAN contamination, then by larger coverage."""
    n_rules = len(next(iter(scores.values()))[0])
    best, key = 0, (float("inf"), float("inf"), 0.0)
    for i in range(n_rules):
        s = rule_summary(scores, profiles, i)
        if s["worst_coverage"] < MIN_COVERAGE:
            continue
        k = (round(s["worst_contam_p95_deg"], 3), round(s["median_contam_p95_deg"], 4), -s["worst_coverage"])
        if k < key:
            best, key = i, k
    return best


def run_sweep(out_dir: str | Path, profiles=SHIPPED, seeds=(1, 2, 3), duration_s: float | None = None,
              synthetic: bool = False, knobs: bool = True) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    profiles = list(profiles)
    rules = _rules()
    rows, scores = [], {p: [] for p in profiles}
    for p in profiles:
        for s in seeds:
            log, tl = _get_run(p, int(s), duration_s, synthetic)
            res = validate(log)
            rows.append({"profile": Path(p).name, "seed": int(s), "source": log.source,
                         "pipeline_max_deg": res.pipeline.get("angle_deg", {}).get("max", float("nan")),
                         "physical_hover_mean_deg": res.physical.get("angle_deg", {}).get("mean", float("nan")),
                         "tilt_error_mean_deg": tilt_error_deg(log, tl)})
            scores[p].append(rule_scores(log, tl, rules))
    metrics = ("pipeline_max_deg", "physical_hover_mean_deg", "tilt_error_mean_deg")
    by_profile = {Path(p).name: {m: M.worst_median_spread([r[m] for r in rows if r["profile"] == Path(p).name])
                                 for m in metrics} for p in profiles}
    i_worst = _choose(scores, profiles)
    i_nom = _choose(scores, [profiles[0]])
    mismatch = []
    default = SelectionRule()
    i_def = next(i for i, r in enumerate(rules) if r.as_dict() == default.as_dict())
    grid_rows = [{**rules[i].as_dict(), **rule_summary(scores, profiles, i)} for i in range(len(rules))]
    for p in profiles:
        for label, i in (("worst-case choice", i_worst), (f"tuned on {Path(profiles[0]).name}", i_nom),
                         ("default (50 dps, 0.3 m/s^2, 0.5 s)", i_def)):
            runs = [s[i] for s in scores[p]]
            mismatch.append({"rule": label, "profile": Path(p).name,
                             "contam_p95_worst_deg": max(r["contam_p95_deg"] for r in runs),
                             "coverage_worst": min(r["coverage"] for r in runs)})
    knob_rows = []
    if knobs and not synthetic:
        from satsim import profiles as SP

        base_log, _ = _get_run("nominal", 1, duration_s, False)
        base = validate(base_log).physical.get("angle_deg", {}).get("mean", float("nan"))
        for k in KNOBS:
            SP.make(f"e07_{k}_x4", {k: 4.0}, out_dir=out / "profiles")
            log, tl = _get_run(str(out / "profiles" / f"e07_{k}_x4"), 1, duration_s, False)
            v = validate(log).physical.get("angle_deg", {}).get("mean", float("nan"))
            knob_rows.append({"knob": k, "scale": 4.0, "physical_hover_mean_deg": v, "nominal_deg": base,
                              "change_deg": v - base, "tilt_error_mean_deg": tilt_error_deg(log, tl)})
    result = {"source": "SYNTHETIC" if synthetic else "TWIN", "sentence": None if synthetic else SENTENCE,
              "profiles": [Path(p).name for p in profiles], "seeds": list(seeds), "duration_s": duration_s,
              "rows": rows, "by_profile": by_profile, "grid": {k: list(v) for k, v in GRID.items()},
              "min_coverage": MIN_COVERAGE, "chosen_rule_worst_case": rules[i_worst].as_dict(),
              "chosen_rule_nominal_only": rules[i_nom].as_dict(), "default_rule": default.as_dict(),
              "rule_grid": grid_rows, "profile_mismatch": mismatch, "knobs": knob_rows}
    result["table_markdown"] = table_markdown(result)
    (out / "e07_sweep.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    (out / "e07_sweep.md").write_text(result["table_markdown"], encoding="utf-8")
    fig = plot_sweep(result, out / "e07_sweep.png")
    result["paths"] = {"json": str(out / "e07_sweep.json"), "md": str(out / "e07_sweep.md"), "png": str(fig)}
    return result


def table_markdown(r: dict[str, Any]) -> str:
    lines = [f"Source: {r['source']}" + (f". {r['sentence']}" if r.get("sentence") else ""), "",
             "| profile | pipeline max (deg) median / worst / spread | physical hover mean (deg) median / worst / "
             "spread | chip tilt error vs truth (deg) median / worst / spread |", "|---|---|---|---|"]
    for p, d in r["by_profile"].items():
        cells = [f"{d[m]['median']:.3g} / {d[m]['worst']:.3g} / {d[m]['spread']:.3g}"
                 for m in ("pipeline_max_deg", "physical_hover_mean_deg", "tilt_error_mean_deg")]
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    lines += ["", f"Quasi-static rule chosen by the WORST case over all profiles and seeds (min coverage "
              f"{r['min_coverage']:.0%}): {r['chosen_rule_worst_case']}; tuned on {r['profiles'][0]} only: "
              f"{r['chosen_rule_nominal_only']}.", "",
              "| rule | profile | worst p95 contamination of selected samples (deg) | worst coverage |",
              "|---|---|---|---|"]
    lines += [f"| {m['rule']} | {m['profile']} | {m['contam_p95_worst_deg']:.3g} | {m['coverage_worst']:.2f} |"
              for m in r["profile_mismatch"]]
    if r.get("rule_grid"):
        g = sorted(r["rule_grid"], key=lambda x: (round(x["worst_contam_p95_deg"], 3), x["median_contam_p95_deg"]))
        lines += ["", "Rule grid (best 6 of " + str(len(g)) + ", and the default):", "",
                  "| gyro max (dps) | accel tol (m/s^2) | window (s) | worst p95 contamination (deg) | median (deg) | "
                  "worst coverage |", "|---|---|---|---|---|---|"]
        d = r["default_rule"]
        shown = g[:6] + [x for x in g if all(x[k] == d[k] for k in d)][:1]
        lines += [f"| {x['gyro_max_dps']:g} | {x['accel_tol_mps2']:g} | {x['window_s']:g} | "
                  f"{x['worst_contam_p95_deg']:.3g} | {x['median_contam_p95_deg']:.3g} | {x['worst_coverage']:.2f} |"
                  for x in shown]
    if r.get("knobs"):
        lines += ["", "| knob (x4, others nominal, seed 1) | physical hover mean (deg) | change vs nominal (deg) | "
                  "chip tilt error (deg) |", "|---|---|---|---|"]
        lines += [f"| {k['knob']} | {k['physical_hover_mean_deg']:.3g} | {k['change_deg']:+.3g} | "
                  f"{k['tilt_error_mean_deg']:.3g} |" for k in r["knobs"]]
    return "\n".join(lines) + "\n"


def plot_sweep(r: dict[str, Any], path):
    from ..core import plotting as P

    fig, axes = P.figure(1, 3, size=(12.0, 3.6))
    names = r["profiles"]
    for ax, m, title in zip(axes, ("pipeline_max_deg", "physical_hover_mean_deg", "tilt_error_mean_deg"),
                            ("pipeline residual max", "physical hover residual mean", "chip tilt error vs truth")):
        for i, p in enumerate(names):
            v = [row[m] for row in r["rows"] if row["profile"] == p]
            ax.plot([i] * len(v), v, "o", ms=4)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("deg")
    return P.save(fig, path, f"{r['source']}: profiles x seeds (each dot one run)")
