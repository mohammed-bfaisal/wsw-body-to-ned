"""Compare a twin dataset with a real one (Appendix T6, this repo's minimal version).

    python scripts/twin_vs_real.py <twin dir or csv> <real dir or csv> [--out table.md]

Each side is a canonical CSV (or a folder holding imu.csv), e.g. tests/data/golden_e07 for the twin and a
`bodyned` CSV recorded on the real board with the same flight plan. Prints

    | quantity | twin | real | ratio | verdict |

with NOT MEASURED in any cell a side cannot provide. Verdict: OK if the ratio is within 0.5-2, DIFFERS otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
NM = "NOT MEASURED"


def _load(p: str):
    from bodyned.core.data.loaders import load_any

    q = Path(p)
    return load_any(q / "imu.csv" if q.is_dir() else q)


def quantities(log) -> dict[str, float | None]:
    from bodyned.e07.selection import SelectionRule, rule_mask
    from bodyned.e07.validation import validate

    out: dict[str, float | None] = {}
    m = rule_mask(log, SelectionRule())["quasi_static"]
    if log.segment is not None and any(str(s) for s in log.segment):
        m &= np.array([str(s) == "hover" for s in log.segment])
    if m.sum() > 20:
        out["accel noise std, quasi-static (m/s^2)"] = float(np.nanmean(np.nanstd(log.accel[m], axis=0)))
        out["gyro noise std, quasi-static (dps)"] = float(np.nanmean(np.nanstd(log.gyro_dps[m], axis=0)))
        out["gyro mean |bias|, quasi-static (dps)"] = float(np.linalg.norm(np.nanmean(log.gyro_dps[m], axis=0)))
        out["|accel| mean, quasi-static (m/s^2)"] = float(np.nanmean(np.linalg.norm(log.accel[m], axis=1)))
    else:
        for k in ("accel noise std, quasi-static (m/s^2)", "gyro noise std, quasi-static (dps)",
                  "gyro mean |bias|, quasi-static (dps)", "|accel| mean, quasi-static (m/s^2)"):
            out[k] = None
    out["|mag| median (uT)"] = float(np.nanmedian(np.linalg.norm(log.mag, axis=1))) if log.has("mx", "my", "mz") else None
    dt = np.diff(log.t)
    out["sample period median (s)"] = float(np.median(dt)) if dt.size else None
    if not log.missing_required():
        r = validate(log)
        out["pipeline residual max (deg)"] = r.pipeline.get("angle_deg", {}).get("max")
        out["physical residual mean, quasi-static (deg)"] = r.physical.get("angle_deg", {}).get("mean")
    else:
        out["pipeline residual max (deg)"] = None
        out["physical residual mean, quasi-static (deg)"] = None
    return out


def table(twin: dict, real: dict) -> str:
    lines = ["| quantity | twin | real | ratio | verdict |", "|---|---|---|---|---|"]
    for k in twin:
        a, b = twin.get(k), real.get(k)
        sa = NM if a is None else f"{a:.4g}"
        sb = NM if b is None else f"{b:.4g}"
        if a is None or b is None or a == 0:
            ratio, verdict = NM, NM
        else:
            rv = b / a
            ratio, verdict = f"{rv:.3g}", ("OK" if 0.5 <= rv <= 2.0 else "DIFFERS")
        lines.append(f"| {k} | {sa} | {sb} | {ratio} | {verdict} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("twin")
    ap.add_argument("real", nargs="?", default=None, help="omit to print the twin column with real = NOT MEASURED")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    tq = quantities(_load(a.twin))
    rq = quantities(_load(a.real)) if a.real else {k: None for k in tq}
    t = table(tq, rq)
    print(t)
    if a.out:
        Path(a.out).write_text(t, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
