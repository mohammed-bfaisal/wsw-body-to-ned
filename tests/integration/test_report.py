"""Report generator (task 7.8) and the end-to-end pipeline."""

import json
from pathlib import Path

import pytest
import yaml

from bodyned.core.data.loaders import save_csv
from bodyned.core.data.satsim_loader import satsim_available
from bodyned.core.data.schema import ImuLog
from bodyned.core.sim.trajectory import generate
from bodyned.e07.pipeline import E07_SCENARIO, run

REPO = Path(__file__).resolve().parents[2]


def _pages(pdf: Path) -> int:
    d = pdf.read_bytes()
    return d.count(b"/Type /Page") - d.count(b"/Type /Pages")


def test_synthetic_report(tmp_path):
    r = run("synthetic", tmp_path / "syn")
    p = {k: Path(v) for k, v in r["paths"].items()}
    md = p["markdown"].read_text(encoding="utf-8")
    assert "SIMULATED synthetic" in md and "NOT MEASURED" in md
    assert "| BNO055 world frame |" in md and "## 3. Gimbal lock" in md
    assert "pipeline: predicted vs gravity register" in md and "physical: predicted vs accelerometer" in md
    assert "committed evidence; real chip NOT MEASURED" in json.loads(p["json"].read_text())["frame_conventions"]["source"]
    assert _pages(p["pdf"]) == 2
    assert p["validation"].stat().st_size > 10_000 and p["gimbal"].stat().st_size > 20_000
    res = json.loads(p["json"].read_text())
    assert res["label"] == "SIMULATED synthetic" and res["validation"]["source"] == "SYNTHETIC"
    assert r["pipeline"]["angle_deg"]["max"] < 0.1


def test_real_csv_report_names_file_and_hash(tmp_path):
    log = generate(seed=9).log
    real = ImuLog({k: v for k, v in log.columns.items() if k != "segment"}, {"source": "REAL"})
    f = save_csv(tmp_path / "flight_01.csv", real)
    r = run(f"csv:{f}", tmp_path / "real")
    md = Path(r["paths"]["markdown"]).read_text(encoding="utf-8")
    assert r["source"] == "REAL"
    assert "REAL log; file flight_01.csv sha256 " in md
    assert "Real BNO055 logs: NOT MEASURED" not in md          # a real log is not labelled not-measured
    assert r["selection"]["mode"] == "rule"                     # no labels in the file -> rule only


def test_unknown_source_rejected(tmp_path):
    with pytest.raises(ValueError):
        run("ouija", tmp_path)


def test_e07_scenario_dict_equals_yaml():
    doc = yaml.safe_load((REPO / "scenarios" / "e07_hover_forward_yaw.yaml").read_text())
    assert doc == E07_SCENARIO


@pytest.mark.satsim
def test_twin_report(tmp_path):
    if not satsim_available():
        pytest.skip("satsim not installed")
    r = run("satsim", tmp_path / "twin")
    md = Path(r["paths"]["markdown"]).read_text(encoding="utf-8")
    assert r["source"] == "TWIN"
    assert "This result is from the digital twin; it has not been measured on hardware." in md
    assert md.count("This result is from the digital twin") == 1
    assert "satsim_commit" in md and "Scoring against the twin's truth sidecar" in md
    assert "Decided by static poses on the TWIN data" in md
    assert _pages(Path(r["paths"]["pdf"])) == 2
