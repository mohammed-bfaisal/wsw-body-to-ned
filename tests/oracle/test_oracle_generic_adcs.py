"""ORACLE (numeric comparison only): nasa-itc/generic_adcs fsw/shared/generic_adcs_utilities.c (QxV, QTxV, Q2C,
SimpRot). LICENCE: none / all rights reserved -> READ AND CITE ONLY. Nothing is copied; the NASA file is compiled
in place (read-only) with OUR harness tests/oracle/c/generic_adcs_harness.c into pytest's temp dir (PLAN_07 task
7.6(d) allows this when a C compiler exists).

Conventions found (by this test, stated in our terms): generic_adcs quaternions are SCALAR LAST (the 42
heritage); Q2C(q) is the PASSIVE matrix C (ours: to_dcm^T, Shuster convention); QxV(QAB, Vb) = C Vb, i.e. our
rotate_passive; QTxV(QAB, Va) = C^T Va, i.e. our rotate_active (first assumed the other way round; the minimal
reproducer in docs/ATTEMPT_LOG.md task 7.6 settled it); SimpRot(axis, theta) is the PASSIVE elementary rotation
about an arbitrary axis (ours: to_dcm(from_axis_angle(axis, theta))^T).
"""

from pathlib import Path

import numpy as np
import pytest

from bodyned.core import quat as Q
from bodyned.core.conventions import Convention, convert

from nasa_helpers import NASA, build_c, run_exe

GA = NASA / "nasa-itc/generic_adcs/fsw/shared"
HARNESS = Path(__file__).resolve().parent / "c" / "generic_adcs_harness.c"


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return build_c(tmp_path_factory.mktemp("generic_adcs"), "generic_adcs_harness",
                   [HARNESS, GA / "generic_adcs_utilities.c"], [GA])


def _f(*v):
    return " ".join(repr(float(x)) for x in v)


@pytest.mark.oracle
def test_qxv_qtxv_q2c(exe, oracle_record):
    rng = np.random.default_rng(99)
    q = Q.normalize(rng.normal(size=(2000, 4)))
    v = rng.normal(size=(2000, 3))
    ql = convert(q, Convention.HAMILTON_SCALAR_FIRST, Convention.SHUSTER_SCALAR_LAST)
    out = run_exe(exe, "".join("Q " + _f(*a, *b) + "\n" for a, b in zip(ql, v))).strip().splitlines()
    e_qxv = e_qtxv = e_c = 0.0
    for qi, vi, line in zip(q, v, out):
        p1, p2, p3 = line.split("|")
        a = np.array([float(x) for x in p1.split()[1:]])
        b = np.array([float(x) for x in p2.split()[1:]])
        C = np.array([float(x) for x in p3.split()[1:]]).reshape(3, 3)
        e_qxv = max(e_qxv, float(np.abs(a - Q.rotate_passive(qi, vi)).max()), float(np.abs(a - C @ vi).max()))
        e_qtxv = max(e_qtxv, float(np.abs(b - Q.rotate_active(qi, vi)).max()), float(np.abs(b - C.T @ vi).max()))
        e_c = max(e_c, float(np.abs(C - Q.to_dcm(qi).T).max()))
    oracle_record("generic_adcs QxV vs rotate_passive (2000, CITED-ONLY)", e_qxv, len(q))
    oracle_record("generic_adcs QTxV vs rotate_active (2000, CITED-ONLY)", e_qtxv, len(q))
    oracle_record("generic_adcs Q2C vs to_dcm^T (2000, CITED-ONLY)", e_c, len(q))
    assert e_qxv < 1e-12 and e_qtxv < 1e-12 and e_c < 1e-12


@pytest.mark.oracle
def test_simprot(exe, oracle_record):
    rng = np.random.default_rng(5)
    ax = rng.normal(size=(500, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    th = rng.uniform(-np.pi, np.pi, 500)
    out = run_exe(exe, "".join("S " + _f(*a, t) + "\n" for a, t in zip(ax, th))).strip().splitlines()
    err = 0.0
    for a, t, line in zip(ax, th, out):
        C = np.array([float(x) for x in line.split()[1:]]).reshape(3, 3)
        err = max(err, float(np.abs(C - Q.to_dcm(Q.from_axis_angle(a, t)).T).max()))
    oracle_record("generic_adcs SimpRot vs to_dcm(axis-angle)^T (500, CITED-ONLY)", err, 500)
    assert err < 1e-12
