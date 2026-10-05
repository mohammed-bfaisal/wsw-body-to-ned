"""ORACLE: nasa-itc/42 (NOSA-1.3) Kit/Source/dcmkit.c (Q2C, C2Q, A2C, C2A) and mathkit.c (QxQ), compiled read-only
(fetched by PLAN 15 as a sparse clone; nothing copied).

Conventions in the oracle (proved by PLAN 15 oracle E7-42-DCMKIT): 42 quaternions are SCALAR LAST; Q2C gives the
PASSIVE attitude matrix C_BN (Markley-Crassidis eq. 2.125) -> ours: to_dcm(q)^T with the numbers reordered
(Shuster convention); A2C(ijk, th1, th2, th3) = R_k(th3) R_j(th2) R_i(th1) with PASSIVE elementary rotations ->
ours: intrinsic sequence 'IJK' of the transposed (active) matrix; QxQ(A, B) composes as Q2C(A) Q2C(B) -> ours: the
Shuster product of conventions.Quat.

Executable: ROOT/tools/nasa_oracles/build/dcmkit_harness.exe (PLAN 15 harness), rebuilt into a temp dir if absent.
"""

import numpy as np
import pytest

from bodyned.core import quat as Q
from bodyned.core.conventions import Convention, Quat, convert

from nasa_helpers import NASA, TOOLS, build_c, run_exe

K = NASA / "nasa-itc/42/Kit"
AX = {"1": "X", "2": "Y", "3": "Z"}


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    pre = TOOLS / "build" / "dcmkit_harness.exe"
    if pre.exists():
        return pre
    return build_c(tmp_path_factory.mktemp("dcmkit"), "dcmkit_harness",
                   [TOOLS / "c_harness/dcmkit_harness.c", K / "Source/dcmkit.c", K / "Source/mathkit.c"],
                   [K / "Include"])


def _fmt(*vals):
    return " ".join(repr(float(v)) for v in vals)


@pytest.mark.oracle
def test_q2c_and_c2q(exe, oracle_record):
    q = Q.normalize(np.random.default_rng(42).normal(size=(2000, 4)))
    q[:4] = np.eye(4)
    ql = convert(q, Convention.HAMILTON_SCALAR_FIRST, Convention.SHUSTER_SCALAR_LAST)
    out = run_exe(exe, "".join("Q " + _fmt(*x) + "\n" for x in ql)).strip().splitlines()
    err_c = err_q = 0.0
    for qi, line in zip(q, out):
        left, right = line.split("|")
        C = np.array([float(x) for x in left.split()[1:]]).reshape(3, 3)
        q2 = convert(np.array([float(x) for x in right.split()[1:]]), Convention.SHUSTER_SCALAR_LAST,
                     Convention.HAMILTON_SCALAR_FIRST)
        err_c = max(err_c, float(np.abs(C - Q.to_dcm(qi).T).max()))
        err_q = max(err_q, float(np.abs(Q.canonical(q2) - Q.canonical(Q.from_dcm(Q.to_dcm(qi)))).max()))
    oracle_record("42 dcmkit Q2C vs to_dcm^T (2000)", err_c, len(q))
    oracle_record("42 dcmkit C2Q vs from_dcm (2000, all branches)", err_q, len(q))
    assert err_c < 1e-12 and err_q < 1e-12


@pytest.mark.oracle
def test_a2c_and_c2a_all_12_sequences(exe, oracle_record):
    rng = np.random.default_rng(4242)
    cmds, meta = [], []
    for seq in (123, 132, 213, 231, 312, 321, 121, 131, 212, 232, 313, 323):
        s = str(seq)
        for _ in range(60):
            t = rng.uniform(-np.pi, np.pi, 3)
            t[1] = rng.uniform(0.05, np.pi - 0.05) if s[0] == s[2] else rng.uniform(-1.5, 1.5)
            cmds.append(f"A {seq} " + _fmt(*t))
            meta.append((s, t))
    out = run_exe(exe, "\n".join(cmds) + "\n").strip().splitlines()
    err_a2c = err_c2a = 0.0
    for (s, t), line in zip(meta, out):
        left, right = line.split("|")
        C = np.array([float(x) for x in left.split()[1:]]).reshape(3, 3)
        a42 = np.array([float(x) for x in right.split()[1:]])
        ours_seq = "".join(AX[c] for c in s)
        err_a2c = max(err_a2c, float(np.abs(C - Q.to_dcm(Q.from_euler(t, ours_seq)).T).max()))
        ours = Q.to_euler(Q.from_dcm(C.T), ours_seq).angles
        err_c2a = max(err_c2a, float(np.abs((ours - a42 + np.pi) % (2 * np.pi) - np.pi).max()))
    oracle_record("42 dcmkit A2C vs from_euler (12 sequences x 60)", err_a2c, len(meta))
    oracle_record("42 dcmkit C2A vs to_euler (12 sequences x 60)", err_c2a, len(meta))
    assert err_a2c < 1e-12 and err_c2a < 1e-9


@pytest.mark.oracle
def test_qxq_is_shuster_product(exe, oracle_record):
    pairs = Q.normalize(np.random.default_rng(7).normal(size=(500, 2, 4)))
    pl = convert(pairs, Convention.HAMILTON_SCALAR_FIRST, Convention.SHUSTER_SCALAR_LAST)
    out = run_exe(exe, "".join("X " + _fmt(*a, *b) + "\n" for a, b in pl)).strip().splitlines()
    err = 0.0
    for (a, b), line in zip(pl, out):
        q42 = np.array([float(x) for x in line.split()[1:]])
        ours = (Quat.of(a, Convention.SHUSTER_SCALAR_LAST) * Quat.of(b, Convention.SHUSTER_SCALAR_LAST)).data
        err = max(err, float(min(np.abs(q42 - ours).max(), np.abs(q42 + ours).max())))
    oracle_record("42 mathkit QxQ vs Quat(SHUSTER) * Quat(SHUSTER) (500)", err, len(pl))
    assert err < 1e-12
