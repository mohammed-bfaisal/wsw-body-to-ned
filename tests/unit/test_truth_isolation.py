"""PLAN_00 Appendix T10: the algorithm never sees truth. Fails if an algorithm module imports the scoring module,
satsim's truth helpers, or mentions a truth file."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "bodyned"
ALGORITHM_MODULES = ["e07/selection.py", "e07/validation.py", "e07/gimbal.py", "e07/quality.py", "core/quat.py",
                     "core/frames.py", "core/metrics.py", "core/conventions.py"]
FORBIDDEN_IMPORTS = {"bodyned.e07.scoring", "scoring", ".scoring", "satsim_client.kit"}
FORBIDDEN_WORDS = ("truth.json", "load_truth", "truth_attitude", ".truth")


@pytest.mark.parametrize("rel", ALGORITHM_MODULES)
def test_algorithm_module_does_not_touch_truth(rel):
    p = SRC / rel
    if not p.exists():
        pytest.skip(f"{rel} not written yet")
    text = p.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            assert mod not in FORBIDDEN_IMPORTS, f"{rel} imports {mod}"
            assert not any(a.name == "scoring" for a in node.names), f"{rel} imports scoring"
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name not in FORBIDDEN_IMPORTS, f"{rel} imports {a.name}"
    code_only = "\n".join(line.split("#")[0] for line in text.splitlines())
    for w in FORBIDDEN_WORDS:
        assert w not in code_only.replace('"""', ""), f"{rel} mentions {w!r}"
