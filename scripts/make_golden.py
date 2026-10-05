"""Record the committed golden replay dataset (Appendix T7): tests/data/golden_e07/.

    python scripts/make_golden.py            # needs satsim (private in-process twin); writes < 1 MB

Content: the e07 scenario (nominal profile, seed 71) read at BNO055 register level, decimated to 50 Hz (inside the
challenge's 50-100 Hz band) in the canonical CSV with its units sidecar (gravity register included: satsim's own
`dataset record` CSV does not carry it yet, request bodyned-01), the truth sidecar's attitude table at 10 Hz plus
motion segments (scoring only), and dataset.json with provenance and the sha256 of every file. Label: TWIN data;
replayed it is REPLAY.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "tests" / "data" / "golden_e07"


def main() -> int:
    from bodyned.core.data.loaders import save_csv
    from bodyned.core.data.satsim_loader import record_scenario

    log, truth = record_scenario(REPO / "scenarios" / "e07_hover_forward_yaw.yaml")
    keep = slice(0, None, 2)                                     # 100 Hz -> 50 Hz
    golden = log.select(keep)
    golden.meta["provenance"] = dict(log.meta["provenance"], decimation="every 2nd sample (50 Hz)",
                                     shim="bodyned-01: gravity read from registers 0x2E-0x33 by bodyned")
    OUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUT / "imu.csv", golden, float_fmt="%.6g")
    att = truth["attitude"]
    rows = att["rows"][::2]                                     # 20 Hz -> 10 Hz
    small = {k: truth[k] for k in ("schema", "source", "satsim_version", "scenario", "seed", "platform",
                                   "output_hash", "conventions", "motion_segments") if k in truth}
    small["attitude"] = {"columns": att["columns"], "rate_hz": att["rate_hz"] / 2, "rows": rows}
    small["note"] = "decimated copy of the satsim truth sidecar (scoring only; the algorithm never reads it)"
    (OUT / "truth.json").write_text(json.dumps(small, separators=(",", ":")), encoding="utf-8")
    files = {}
    for f in sorted(OUT.iterdir()):
        if f.name == "dataset.json":
            continue
        data = f.read_bytes().replace(b"\r\n", b"\n")
        files[f.name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    meta = {"schema": "bodyned-golden-v1", "source": "TWIN", "replay_label": "REPLAY",
            "label": "TWIN - from the digital twin; not measured on hardware",
            "provenance": golden.meta["provenance"], "rate_hz": 50, "samples": len(golden), "files": files}
    (OUT / "dataset.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    total = sum(f.stat().st_size for f in OUT.iterdir())
    print(f"wrote {OUT} ({len(golden)} samples, {total / 1024:.0f} KiB)")
    return 0 if total < 1_000_000 else 1


if __name__ == "__main__":
    sys.exit(main())
