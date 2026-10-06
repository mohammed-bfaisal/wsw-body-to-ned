"""Record the committed golden replay dataset (Appendix T7): tests/data/golden_e07/.

    python scripts/make_golden.py            # needs satsim (private in-process twin); writes < 1 MB

Format: satsim's OWN dataset format (request bodyned-01 DONE, satsim 96954a7 / 706bd8a / 33e8db8): the e07 scenario
(nominal profile, seed 71) recorded with `satsim.dataset.record`, whose imu.csv now carries the chip's gravity and
linear-acceleration registers (gravx..linz). Committed: satsim's imu.csv with every 2nd row (100 Hz -> 50 Hz,
inside the challenge's 50-100 Hz band; header and rows verbatim), the truth sidecar's attitude table at 10 Hz plus
motion segments (scoring only), and dataset.json with satsim's provenance and the sha256 of every file. The 4.4 MB
trace.satsim is not committed (tests that need the REPLAY driver record a short dataset themselves). Label: TWIN
data; replayed it is REPLAY.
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
    import tempfile

    from bodyned.satsim_dataset import record_dataset

    with tempfile.TemporaryDirectory() as tmp:
        sm = record_dataset(tmp)
        lines = (Path(tmp) / "imu.csv").read_text(encoding="utf-8").splitlines()
        truth = json.loads((Path(tmp) / "truth.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():                                   # previous (bodyned-01 shim) format files
        old.unlink()
    body = lines[1::2]                                          # 100 Hz -> 50 Hz
    (OUT / "imu.csv").write_text("\n".join([lines[0], *body]) + "\n", encoding="utf-8")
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
    prov = {"source": "TWIN", "satsim_version": sm["satsim_version"], "satsim_commit": sm["satsim_commit"],
            "scenario": sm["scenario"]["name"], "scenario_sha256": sm["scenario"]["sha256"], "seed": sm["seed"],
            "profile": sm["profile"], "output_hash": sm["output_hash"], "format": "satsim dataset imu.csv",
            "decimation": "every 2nd sample (50 Hz)"}
    meta = {"schema": "bodyned-golden-v2", "source": "TWIN", "replay_label": "REPLAY",
            "label": "TWIN - from the digital twin; not measured on hardware",
            "provenance": prov, "rate_hz": 50, "samples": len(body), "files": files}
    (OUT / "dataset.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    total = sum(f.stat().st_size for f in OUT.iterdir())
    print(f"wrote {OUT} ({len(body)} samples, {total / 1024:.0f} KiB)")
    return 0 if total < 1_000_000 else 1


if __name__ == "__main__":
    sys.exit(main())
