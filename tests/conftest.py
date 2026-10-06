"""Shared fixtures. Satsim is optional: helpers here skip with a reason when it is absent."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
SATSIM_SRC = ROOT / "wsw-satsim" / "src"
NASA = ROOT / "nasa_repos"
ORACLE_TOOLS = ROOT / "tools" / "nasa_oracles"

if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
# satsim is an optional sibling checkout; make it importable when present (never required).
# BODYNED_NO_SATSIM=1 simulates a machine without satsim.
if SATSIM_SRC.is_dir() and os.environ.get("BODYNED_NO_SATSIM") != "1" and str(SATSIM_SRC) not in sys.path:
    sys.path.append(str(SATSIM_SRC))
if os.environ.get("BODYNED_NO_SATSIM") == "1":
    # satsim is an editable install on the dev machine; block it so the suite proves it passes without satsim
    for _m in ("satsim", "satsim_client"):
        sys.modules[_m] = None  # type: ignore[assignment]


def satsim_available() -> bool:
    if os.environ.get("BODYNED_NO_SATSIM") == "1":
        return False
    try:
        import satsim  # noqa: F401
        import satsim_client  # noqa: F401
    except Exception:
        return False
    return True


@pytest.fixture
def need_satsim():
    if not satsim_available():
        pytest.skip("satsim not installed")
