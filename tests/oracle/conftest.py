"""Fixture and summary hook for the NASA oracle tests (helpers live in nasa_helpers.py)."""

from __future__ import annotations

import json

import pytest
from nasa_helpers import _RESULTS, REPO


@pytest.fixture
def oracle_record():
    def rec(name: str, max_abs_err: float, n: int, note: str = "") -> None:
        _RESULTS.append({"oracle": name, "max_abs_err": float(max_abs_err), "n": int(n), "note": note})

    return rec


def pytest_terminal_summary(terminalreporter):
    if not _RESULTS:
        return
    tr = terminalreporter
    tr.section("NASA oracle agreement (max abs error)")
    for r in _RESULTS:
        tr.write_line(f"{r['oracle']:<62} n={r['n']:<6} max_abs_err={r['max_abs_err']:.3e}  {r['note']}")
    out = REPO / "reports"
    out.mkdir(exist_ok=True)
    (out / "oracle_agreement.json").write_text(json.dumps(_RESULTS, indent=2), encoding="utf-8")
