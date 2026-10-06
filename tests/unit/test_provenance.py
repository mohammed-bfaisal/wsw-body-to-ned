"""docs/NASA_PROVENANCE.yaml validates against the PLAN_00 schema, and source headers agree with it."""

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ROLES = {"ORACLE", "DESIGN-REFERENCE", "PORTED-IDEA", "COPIED-WITH-NOTICE", "CITED-ONLY"}
STATUS = {"used", "unavailable-locally", "rejected"}
KEYS = {"id", "experiment", "nasa_source", "licence", "role", "our_files", "summary", "adaptation", "verification",
        "status", "notes"}


def _entries():
    return yaml.safe_load((REPO / "docs" / "NASA_PROVENANCE.yaml").read_text(encoding="utf-8"))


def test_schema():
    ids = set()
    for e in _entries():
        assert set(e) == KEYS, e["id"]
        assert re.fullmatch(r"P-bodyned-\d\d", e["id"]) and e["id"] not in ids
        ids.add(e["id"])
        assert e["experiment"] == "E7"
        assert set(e["nasa_source"]) == {"repo", "commit", "path", "symbol"}
        assert e["role"] in ROLES and e["status"] in STATUS
        if e["status"] == "used":
            assert e["our_files"] and e["verification"]


def test_files_and_tests_exist():
    for e in _entries():
        for f in e["our_files"]:
            assert (REPO / f).exists(), f"{e['id']}: {f}"
        for v in e["verification"]:
            path, _, name = v.partition("::")
            text = (REPO / path).read_text(encoding="utf-8")
            assert f"def {name}(" in text, f"{e['id']}: {v}"


def test_source_headers_listed():
    """Every src module with a NASA-INSPIRATION header is in some entry's our_files; header fields complete."""
    listed = {f for e in _entries() for f in e["our_files"]}
    for p in (REPO / "src").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if "NASA-INSPIRATION:" not in text:
            continue
        rel = p.relative_to(REPO).as_posix()
        assert rel in listed, rel
        for block in text.split("NASA-INSPIRATION:")[1:]:
            for field in ("source:", "licence:", "role:", "what we took:", "what we changed and why:", "verified by:"):
                assert field in block[:1200], (rel, field)


def test_no_copied_role():
    """Nothing is copied from NASA in this repo; a COPIED-WITH-NOTICE entry would need a notice file."""
    assert all(e["role"] != "COPIED-WITH-NOTICE" for e in _entries())
