"""Appendix T rules that do not need satsim: clock-free algorithm (T2), quality flags (T8 logic), local-noise
sensitivity sweep (T5 fallback with the synthetic generator)."""

import ast
from pathlib import Path

import numpy as np

from bodyned.core.data.schema import ImuLog
from bodyned.core.sim.trajectory import generate
from bodyned.e07.quality import flags

SRC = Path(__file__).resolve().parents[2] / "src" / "bodyned"
ALGO = ["e07/selection.py", "e07/validation.py", "e07/gimbal.py", "e07/quality.py", "core/quat.py",
        "core/frames.py", "core/metrics.py"]


def test_algorithm_is_clock_free():
    for rel in ALGO:
        tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert "time" not in names and "datetime" not in names, f"{rel} imports a wall clock"


def _faulty_log():
    log = generate(seed=3).log.select(slice(0, 1000))
    c = {k: np.array(v, copy=True) for k, v in log.columns.items()}
    for k in ("ax", "ay", "az", "qw", "qx", "qy", "qz"):
        c[k][100:110] = np.nan                                      # NACK rows
    for k in ("ax", "ay", "az", "gx", "gy", "gz", "qw", "qx", "qy", "qz"):
        c[k][200:205] = c[k][199]                                    # stuck image
    c["ax"][300:302] = 327.67                                        # saturation
    c["gz"][400:450] = c["gz"][399]                                  # stuck gyro axis
    for k in ("mx", "my", "mz"):
        c[k][600:650] = c[k][600:650] + 20.0                         # magnetic step
    keep = np.ones(1000, bool)
    keep[700:720] = False                                            # drop
    return ImuLog({k: v[keep] for k, v in c.items()}, {"source": "SYNTHETIC"})


def test_quality_flags_detect_each_fault():
    f = flags(_faulty_log())
    assert f["nan"][100:110].all() and f["nan"].sum() == 10
    assert f["repeat_image"][200:205].all()
    assert f["saturated"][300:302].all()
    assert f["gyro_axis_stuck"][400:450].sum() >= 45
    assert f["mag_jump"][595:660].any() and not f["mag_jump"][:590].any()
    assert f["gap_before"].sum() == 1 and f["counts"]["max_gap_s"] > 0.2
    assert f["bad"].sum() >= 10 + 5 + 2 + 45


def test_clean_synthetic_has_no_flags():
    c = flags(generate(seed=4).log)["counts"]
    assert c["bad"] == 0 and c["gap_before"] == 0 and c["mag_jump"] == 0


def test_validation_excludes_bad_samples():
    from bodyned.e07.validation import validate

    res = validate(_faulty_log())
    assert res.quality["nan"] == 10 and res.pipeline["angle_deg"]["max"] < 0.1


def test_synthetic_sensitivity_sweep(tmp_path):
    from bodyned.e07.sensitivity import run_sweep

    r = run_sweep(tmp_path, profiles=["nominal", "worst"], seeds=[1], synthetic=True, knobs=False)
    assert r["source"] == "SYNTHETIC" and set(r["by_profile"]) == {"nominal", "worst"}
    assert r["by_profile"]["worst"]["physical_hover_mean_deg"]["worst"] > \
        r["by_profile"]["nominal"]["physical_hover_mean_deg"]["worst"]
    assert all(row["pipeline_max_deg"] < 0.1 for row in r["rows"])
    assert Path(r["paths"]["png"]).exists() and "Rule grid" in r["table_markdown"]
