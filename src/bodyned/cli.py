"""Command line for Experiment 7.

    bodyned run --source {satsim,synthetic,csv:<path>,jsonl:<path>,replay:<dir>} --out reports/e07
    bodyned frames [--csv log.csv --windows flat=2:4,...]     # frame-sign truth table (twin or a real log)
    bodyned gimbal --out reports/e07                          # gimbal-lock table and figure only
    bodyned peek                                              # read-only look at the shared satsim twin
    bodyned sweep --out reports/e07_sweep                     # twin-sensitivity sweep (Appendix T5)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bodyned", description="WSW 2026 Experiment 7: BNO055 quaternion body-to-NED "
                                "transform, gravity validation and gimbal-lock demonstration")
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="validate a log and write the report (Markdown + PDF + JSON + figures)")
    r.add_argument("--source", default="synthetic",
                   help="synthetic | satsim | csv:<path> | jsonl:<path> | replay:<dir> (default synthetic)")
    r.add_argument("--out", default="reports/e07", help="output folder (default reports/e07)")
    r.add_argument("--seed", type=int, default=None, help="seed (synthetic generator / satsim scenario)")
    r.add_argument("--profile", default=None, help="satsim device profile: nominal | quiet | harsh | worst | <dir>")
    r.add_argument("--mapping", default=None, help="column-mapping YAML for a log (config/column_map.example.yaml)")
    r.add_argument("--mapping-profile", default=None, help="profile inside the mapping YAML")
    r.add_argument("--mode", choices=["rule", "labels", "both"], default=None,
                   help="sample selection: rule, flight-plan labels, or both (default: both if labels exist)")
    r.add_argument("--g", type=float, default=9.81, help="g_NED magnitude, m/s^2 (default 9.81, the challenge's)")
    r.add_argument("--gyro-max", type=float, default=50.0, help="quasi-static rule: max |gyro| in dps")
    r.add_argument("--accel-tol", type=float, default=0.3, help="quasi-static rule: | |a| - g | tolerance, m/s^2")
    r.add_argument("--window", type=float, default=0.5, help="quasi-static rule: window length, s")
    r.add_argument("--no-frame-check", action="store_true", help="skip the twin static-pose check (satsim only)")

    f = sub.add_parser("frames", help="frame-sign truth table from static poses (twin, or --csv for a real log)")
    f.add_argument("--csv", default=None)
    f.add_argument("--windows", default=None, help="name=t0:t1,... (for --csv)")
    f.add_argument("--out", default="reports/e07_frames.json")

    g = sub.add_parser("gimbal", help="gimbal-lock table and figure")
    g.add_argument("--out", default="reports/e07")
    g.add_argument("--noise-deg", type=float, default=0.1)

    sub.add_parser("peek", help="read-only look at the shared twin's BNO055 (port from config/satsim_endpoints.json)")

    s = sub.add_parser("sweep", help="twin-sensitivity sweep over satsim profiles (Appendix T5)")
    s.add_argument("--out", default="reports/e07_sweep")
    s.add_argument("--seeds", default="1,2,3")
    s.add_argument("--profiles", default="nominal,quiet,harsh,worst")
    s.add_argument("--duration", type=float, default=None, help="shorten each run (s)")
    s.add_argument("--synthetic", action="store_true", help="use the pure-Python generator with local noise scaling")
    return p


def _cmd_run(a) -> int:
    from .e07.pipeline import run
    from .e07.selection import SelectionRule

    rule = SelectionRule(gyro_max_dps=a.gyro_max, accel_tol_mps2=a.accel_tol, window_s=a.window, g=a.g)
    out = run(a.source, a.out, seed=a.seed, profile=a.profile, mapping=a.mapping, mapping_profile=a.mapping_profile,
              mode=a.mode, rule=rule, g=a.g, frame_check=not a.no_frame_check)
    p, ph = out["pipeline"], out["physical"]
    print(f"source: {out['source']}")
    if p.get("n"):
        print(f"pipeline (predicted vs gravity register): n={p['n']} angle mean {p['angle_deg']['mean']:.4f} "
              f"RMS {p['angle_deg']['rms']:.4f} p95 {p['angle_deg']['p95']:.4f} max {p['angle_deg']['max']:.4f} deg")
    else:
        print("pipeline (predicted vs gravity register): NOT AVAILABLE (no gravity columns)")
    if ph.get("n"):
        print(f"physical (predicted vs accelerometer, quasi-static): n={ph['n']} angle mean "
              f"{ph['angle_deg']['mean']:.3f} RMS {ph['angle_deg']['rms']:.3f} p95 {ph['angle_deg']['p95']:.3f} "
              f"max {ph['angle_deg']['max']:.3f} deg")
    else:
        print("physical: no quasi-static samples")
    for k, v in out["paths"].items():
        print(f"{k:10s} {v}")
    return 0


def _cmd_frames(a) -> int:
    from .e07 import frame_check as fc

    if a.csv:
        from .core.data.loaders import load_any

        wins = None
        if a.windows:
            wins = {k: tuple(float(x) for x in v.split(":")) for k, v in (q.split("=") for q in a.windows.split(","))}
        res = fc.run_static_poses(load_any(a.csv), wins)
    else:
        res = fc.twin_static_poses()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"source: {res['source']}")
    for k, v in res["decision"].items():
        print(f"{k:36s} {v}")
    return 0


def _cmd_gimbal(a) -> int:
    from .e07 import gimbal as Gm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = Gm.summary_table(noise_deg=a.noise_deg)
    md = Gm.table_markdown(rows, a.noise_deg)
    (out / "e07_gimbal_table.md").write_text(md, encoding="utf-8")
    fig = Gm.plot_gimbal(out / "e07_gimbal.png", noise_deg=a.noise_deg)
    print(md)
    print(f"figure {fig}")
    return 0


def _cmd_peek(_a) -> int:
    from .core.data.satsim_loader import SatsimUnavailable, peek_shared_twin

    try:
        r = peek_shared_twin()
    except SatsimUnavailable as e:
        print(f"satsim not installed: {e}")
        return 2
    except (OSError, ConnectionError) as e:
        print(f"twin not running: {e} (python ..\\wsw-satsim\\scripts\\twin_ctl.py ensure)")
        return 3
    print(json.dumps(r, indent=2))
    return 0


def _cmd_sweep(a) -> int:
    from .e07.sensitivity import run_sweep

    res = run_sweep(a.out, profiles=a.profiles.split(","), seeds=[int(s) for s in a.seeds.split(",")],
                    duration_s=a.duration, synthetic=a.synthetic)
    print(res["table_markdown"])
    print(f"wrote {res['paths']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if not a.cmd:
        parser.print_help()
        return 0
    return {"run": _cmd_run, "frames": _cmd_frames, "gimbal": _cmd_gimbal, "peek": _cmd_peek,
            "sweep": _cmd_sweep}[a.cmd](a)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
