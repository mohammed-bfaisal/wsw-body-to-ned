"""Task 7.12: satsim seam hook, golden replay (offline), source tagging, twin-vs-real table, fault rehearsal,
reduced twin sweep. satsim tests skip with 'satsim not installed'."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from bodyned.core.data.satsim_loader import satsim_available
from bodyned.e07.pipeline import run

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "data" / "golden_e07"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def need_satsim():
    if not satsim_available():
        pytest.skip("satsim not installed")


def test_golden_dataset_integrity_and_size():
    meta = json.loads((GOLDEN / "dataset.json").read_text(encoding="utf-8"))
    assert meta["source"] == "TWIN" and meta["provenance"]["scenario"] == "e07_hover_forward_yaw"
    total = 0
    for name, info in meta["files"].items():
        data = (GOLDEN / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == info["sha256"], name
        total += len(data)
    assert total < 1_000_000


def test_golden_replay_offline(tmp_path):
    """Runs without satsim (subprocess with satsim blocked) on the committed golden set: REPLAY label."""
    code = ("import sys; sys.modules['satsim'] = None; sys.modules['satsim_client'] = None\n"
            "from bodyned.cli import main\n"
            f"sys.exit(main(['run', '--source', 'replay:{GOLDEN.as_posix()}', '--out', 'rep']))\n")
    env = {**__import__("os").environ, "PYTHONPATH": str(REPO / "src"), "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                       env=env, creationflags=NO_WINDOW)
    assert r.returncode == 0, r.stderr
    assert "source: REPLAY" in r.stdout
    md = (tmp_path / "rep" / "e07_report.md").read_text(encoding="utf-8")
    assert "REPLAY of a recorded dataset" in md and "Scoring against the twin's truth sidecar" in md


def test_sources_tagged(tmp_path):
    """Each dataset's source lands in the report: REPLAY (golden), REAL (csv), SYNTHETIC; TWIN in the satsim test."""
    from bodyned.core.data.loaders import save_csv
    from bodyned.core.data.schema import ImuLog
    from bodyned.core.sim.trajectory import generate

    out = {}
    out["REPLAY"] = run(f"replay:{GOLDEN}", tmp_path / "a", frame_check=False)
    log = generate(seed=2).log
    f = save_csv(tmp_path / "real.csv", ImuLog(dict(log.columns), {"source": "REAL"}))
    out["REAL"] = run(f"csv:{f}", tmp_path / "b")
    out["SYNTHETIC"] = run("synthetic", tmp_path / "c")
    for label, r in out.items():
        res = json.loads(Path(r["paths"]["json"]).read_text(encoding="utf-8"))
        assert r["source"] == label and res["validation"]["source"] == label


def test_twin_vs_real_table():
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "twin_vs_real.py"), str(GOLDEN), str(GOLDEN)],
                       capture_output=True, text=True, timeout=300, creationflags=NO_WINDOW,
                       env={**__import__("os").environ, "PYTHONUTF8": "1"})
    assert r.returncode == 0, r.stderr
    assert "| quantity | twin | real | ratio | verdict |" in r.stdout and "| 1 | OK |" in r.stdout
    r1 = subprocess.run([sys.executable, str(REPO / "scripts" / "twin_vs_real.py"), str(GOLDEN)],
                        capture_output=True, text=True, timeout=300, creationflags=NO_WINDOW,
                        env={**__import__("os").environ, "PYTHONUTF8": "1"})
    assert "NOT MEASURED" in r1.stdout


@pytest.mark.satsim
def test_seam_probe_passes_on_leo_and_drone_twins():
    need_satsim()
    from satsim.assembly import build_twin
    from satsim.core.config import TwinConfig

    from bodyned.satsim_seam import probe

    for plat in ("leo", "drone"):
        twin = build_twin(TwinConfig(clock="event", platform=plat, devices=["bno055"]))
        twin.run_for(2.0)
        res = probe(twin)
        assert res["ok"], (plat, res)
        assert "pipeline max" in res["detail"]


@pytest.mark.satsim
def test_satsim_all_repos_row_e7_passes():
    need_satsim()
    from satsim.assembly import build_twin
    from satsim.core.config import TwinConfig
    from satsim.scenario.all_repos import probe_all

    twin = build_twin(TwinConfig(clock="event", platform="leo", devices=["bno055"]))
    twin.run_for(2.0)
    rows = probe_all(twin, REPO.parent, only=[7])
    assert rows[0]["status"] == "PASS", rows


@pytest.mark.satsim
def test_fault_rehearsal():
    need_satsim()
    from bodyned.e07.fault_rehearsal import rehearse

    rows = rehearse()
    assert len(rows) == 6
    for r in rows:
        assert not r["crashed"], r
        assert r["detected"], r
        assert r["flag_outside_window"] == 0, r
        assert r["pipeline_max_deg"] < 0.1, r


@pytest.mark.satsim
def test_reduced_twin_sweep(tmp_path):
    need_satsim()
    from bodyned.e07.sensitivity import run_sweep

    r = run_sweep(tmp_path, profiles=["nominal", "worst"], seeds=[1], duration_s=20.0, knobs=False)
    assert r["source"] == "TWIN" and "not been measured on hardware" in r["table_markdown"]
    assert all(row["pipeline_max_deg"] < 0.1 for row in r["rows"])
    satsim_profiles = REPO.parent / "wsw-satsim" / "profiles"
    assert not any(p.name.startswith("e07_") for p in satsim_profiles.iterdir())   # never written into satsim
