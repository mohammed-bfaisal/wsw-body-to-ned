"""Re-run the BNO055 frame-sign truth table (task 7.3) and write docs/evidence/e07_frame_conventions.json.

    python scripts/frame_conventions.py                    # private in-process twin (SIMULATED via satsim)
    python scripts/frame_conventions.py --csv real.csv --windows flat=2:4,pitched_30deg=10:12,rolled_90deg=20:22
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", help="a real or replayed log with the three static poses")
    ap.add_argument("--windows", help="name=t0:t1,... evaluation windows for --csv")
    ap.add_argument("--out", default=str(REPO / "docs" / "evidence" / "e07_frame_conventions.json"))
    a = ap.parse_args(argv)
    from bodyned.e07 import frame_check as fc

    if a.csv:
        from bodyned.core.data.loaders import load_any

        wins = None
        if a.windows:
            wins = {k: tuple(float(x) for x in v.split(":")) for k, v in (p.split("=") for p in a.windows.split(","))}
        res = fc.run_static_poses(load_any(a.csv), wins)
    else:
        res = fc.twin_static_poses()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"source: {res['source']}")
    for k, v in res["decision"].items():
        print(f"{k:36s} {v}")
    print("| pose | n | angle(q acc q*, up) deg | angle(q* acc q, up) deg | mag azimuth from +y deg | "
          "angle(grav, acc) deg | residual ours deg | residual if sign ignored deg |")
    for name, f in res["poses"].items():
        print(f"| {name} | {f['n']} | {f['angle_up_active_deg']:.3f} | {f['angle_up_passive_deg']:.3f} | "
              f"{f['mag_world_azimuth_from_y_deg']:.2f} | {f['angle_grav_acc_deg']:.3f} | "
              f"{f['residual_deg_our_transform']:.3f} | {f['residual_deg_if_sign_ignored']:.2f} |")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
