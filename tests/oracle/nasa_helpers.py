"""Helpers for the NASA oracle cross-checks (imported by the oracle tests and tests/oracle/conftest.py). NASA sources are READ ONLY: Python modules are executed from source
without writing bytecode next to them, and C/C++ is compiled into pytest's temporary directory.

Each test records its agreement number with ``oracle_record(name, max_abs_err, n, note)``; the table is printed
at the end of the run and written to reports/oracle_agreement.json (reports/ is not committed).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
NASA = ROOT / "nasa_repos"
TOOLS = ROOT / "tools" / "nasa_oracles"
_RESULTS: list[dict] = []
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def load_nasa_module(path: Path, name: str) -> types.ModuleType:
    """Execute a NASA Python file as a module without importing its package and without writing __pycache__."""
    if not path.exists():
        pytest.skip(f"unavailable-locally: {path.relative_to(ROOT)}")
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, mod.__dict__)
    return mod


def run_exe(exe: Path, stdin: str, timeout: float = 120.0) -> str:
    r = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True, timeout=timeout,
                       creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"{exe.name} exit {r.returncode}: {r.stderr[:400]}")
    return r.stdout


def build_c(out_dir: Path, name: str, sources: list[Path], includes: list[Path], cxx: bool = False,
            timeout: float = 600.0) -> Path:
    """Compile NASA sources IN PLACE (read-only) with our harness into ``out_dir``; skip if the tool is missing."""
    tool = shutil.which("g++" if cxx else "gcc")
    if tool is None:
        pytest.skip(f"tool missing: {'g++' if cxx else 'gcc'}")
    for s in sources:
        if not s.exists():
            pytest.skip(f"unavailable-locally: {s}")
    exe = out_dir / (name + ".exe")
    cmd = [tool, "-O1", "-o", str(exe), *map(str, sources), *[f"-I{i}" for i in includes]]
    if not cxx:
        cmd.append("-lm")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
    if r.returncode != 0:
        pytest.fail(f"compile of {name} failed: {r.stderr[-1500:]}")
    return exe
