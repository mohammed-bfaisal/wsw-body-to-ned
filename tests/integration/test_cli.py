"""CLI end to end (task 7.9), run as a subprocess from a temporary directory (catches path assumptions)."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(args, cwd, extra_env=None, timeout=300):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    env["PYTHONUTF8"] = "1"
    env.update(extra_env or {})
    return subprocess.run([sys.executable, "-m", "bodyned", *args], cwd=cwd, capture_output=True, text=True,
                          timeout=timeout, env=env, creationflags=NO_WINDOW)


def test_help(tmp_path):
    r = _run(["--help"], tmp_path)
    assert r.returncode == 0 and "run" in r.stdout and "gimbal" in r.stdout
    r = _run(["run", "--help"], tmp_path)
    assert r.returncode == 0 and "--source" in r.stdout and "csv:<path>" in r.stdout


def test_run_synthetic_end_to_end_from_temp_dir(tmp_path):
    r = _run(["run", "--source", "synthetic", "--out", "out/e07", "--seed", "3"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "source: SYNTHETIC" in r.stdout and "pipeline (predicted vs gravity register): n=6000" in r.stdout
    out = tmp_path / "out" / "e07"
    for f in ("e07_report.md", "e07_report.pdf", "e07_results.json", "e07_residuals.png", "e07_gimbal.png"):
        assert (out / f).exists(), f


def test_run_csv_end_to_end(tmp_path):
    from bodyned.core.data.loaders import save_csv
    from bodyned.core.sim.trajectory import generate

    f = save_csv(tmp_path / "log.csv", generate(seed=5).log)
    r = _run(["run", "--source", f"csv:{f}", "--out", "rep", "--mode", "rule", "--accel-tol", "0.2"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "source: SYNTHETIC" in r.stdout                      # the sidecar says where the file came from
    assert (tmp_path / "rep" / "e07_report.md").exists()


def test_gimbal_subcommand(tmp_path):
    r = _run(["gimbal", "--out", "g"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "| 89.9 |" in r.stdout and (tmp_path / "g" / "e07_gimbal.png").exists()


def test_peek_without_satsim_reports_clearly(tmp_path):
    code = ("import sys; sys.modules['satsim'] = None; sys.modules['satsim_client'] = None; "
            "from bodyned.cli import main; sys.exit(main(['peek']))")
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUTF8="1")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=60,
                       env=env, creationflags=NO_WINDOW)
    assert r.returncode == 2 and "satsim not installed" in r.stdout
