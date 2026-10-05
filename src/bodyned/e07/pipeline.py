"""End-to-end Experiment 7 run: load data from one source, validate, demonstrate gimbal lock, write the report.

Sources: ``synthetic`` (pure-Python generator, SIMULATED), ``satsim`` (private in-process twin running the e07
scenario, SIMULATED via satsim), ``csv:<path>`` / ``jsonl:<path>`` (a log file; REAL unless its units sidecar says
otherwise) and ``replay:<dir>`` (a recorded golden dataset, REPLAY).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.data.loaders import load_any
from ..core.data.schema import ImuLog
from ..core.sim.trajectory import E07_SEGMENTS, SensorModel, generate
from .report import write_report
from .selection import SelectionRule
from .validation import validate

REPO = Path(__file__).resolve().parents[3]
EVIDENCE = REPO / "docs" / "evidence" / "e07_frame_conventions.json"

#: the e07 scenario as a dict (identical to scenarios/e07_hover_forward_yaw.yaml; a test keeps them equal)
E07_SCENARIO: dict[str, Any] = {
    "twin": {"name": "e07_hover_forward_yaw", "seed": 71, "platform": "drone", "devices": ["bno055"]},
    "motion": {"heading_deg": 0, "segments": [dict(s) for s in E07_SEGMENTS]},
    "bno055": {"mode": "NDOF"},
    "truth": {"rate_hz": 20},
    "duration_s": 60,
    "checks": [
        {"type": "samples_at_least", "topic": "imu", "count": 5900, "name": "BNO055 at 100 Hz"},
        {"type": "truth_rows_at_least", "count": 1150, "name": "truth at 20 Hz (after the 0.65 s chip boot)"},
        {"type": "max_pitch_deg_at_least", "value": 84, "name": "pitch reached gimbal-lock proximity"},
    ],
}


def load_source(source: str, seed: int | None = None, profile: str | None = None,
                mapping: str | None = None, mapping_profile: str | None = None,
                noise_scale: float = 1.0) -> tuple[ImuLog, dict[str, Any] | None]:
    """(log, truth-or-None) for a source spec. Truth is returned only for scoring."""
    if source == "synthetic":
        syn = generate(seed=7 if seed is None else seed, model=SensorModel(noise_scale=noise_scale))
        return syn.log, None
    if source == "satsim":
        from ..core.data.satsim_loader import record_scenario

        scen = REPO / "scenarios" / "e07_hover_forward_yaw.yaml"
        return record_scenario(scen if scen.exists() else E07_SCENARIO, profile=profile, seed=seed,
                               name="e07_hover_forward_yaw")
    kind, _, path = source.partition(":")
    if kind in ("csv", "jsonl") and path:
        return load_any(path, mapping=mapping, mapping_profile=mapping_profile), None
    if kind == "replay" and path:
        p = Path(path)
        f = p / "imu.csv" if p.is_dir() else p
        log = load_any(f, source="REPLAY")
        truth = None
        tp = (p if p.is_dir() else p.parent) / "truth.json"
        if tp.exists():
            truth = json.loads(tp.read_text(encoding="utf-8"))
        return log, truth
    raise ValueError(f"unknown source {source!r}: use synthetic, satsim, csv:<path>, jsonl:<path> or replay:<dir>")


def run(source: str, out_dir: str | Path, seed: int | None = None, profile: str | None = None,
        mapping: str | None = None, mapping_profile: str | None = None, mode: str | None = None,
        rule: SelectionRule | None = None, g: float = 9.81, frame_check: bool = True) -> dict[str, Any]:
    log, truth = load_source(source, seed, profile, mapping, mapping_profile)
    missing = log.missing_required()
    if any(m in missing for m in ("qw", "qx", "qy", "qz")):
        raise ValueError(f"the log has no quaternion columns: {missing}")
    res = validate(log, rule or SelectionRule(), mode, g)
    score = None
    if truth is not None and log.source in ("TWIN", "REPLAY") and "attitude" in truth:
        from .scoring import score_attitude

        score = score_attitude(log, truth)
    frame_evidence = None
    if source == "satsim" and frame_check:
        from .frame_check import twin_static_poses

        frame_evidence = twin_static_poses()
    elif EVIDENCE.exists():
        frame_evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        frame_evidence["source"] = f"{frame_evidence.get('source', 'TWIN')} (committed evidence; real chip NOT MEASURED)"
    paths = write_report(res, out_dir, score=score, frame_evidence=frame_evidence)
    return {"paths": {k: str(v) for k, v in paths.items()}, "source": log.source,
            "pipeline": res.pipeline, "physical": res.physical, "selection": res.selection, "score": score}
