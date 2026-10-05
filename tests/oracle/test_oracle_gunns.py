"""ORACLE: nasa/gunns (NOSA-1.3) aspects/dynamics/GunnsDynEuler{123,132,213,231,312,321}.cpp and
GunnsDynEulerBase.cpp (TOLSING = sin(pi/2 - 1e-6); singularity codes 0-5), compiled read-only.

Conventions in the oracle (proved by PLAN 15 oracle E7-GUNNS-EULER): GUNNS quaternions are SCALAR FIRST and
LEFT-HANDED = the conjugate of our Hamilton quaternion; for sequence ijk the angles satisfy
QtoM(q) = R_k(a2) R_j(a1) R_i(a0) with PASSIVE elementary rotations. Transposing gives our ACTIVE matrix
R_i(a0) R_j(a1) R_k(a2), i.e. our INTRINSIC sequence with the same axis order (321 -> 'ZYX' yaw, pitch, roll).
GUNNS forces the third angle to 0 inside its singular band, as ours does.

Executable: ROOT/tools/nasa_oracles/build/gunns_euler_harness.exe (PLAN 15 harness, our code, NASA sources
compiled in place); if it is absent it is rebuilt into pytest's temp dir from the same harness sources.
"""

import numpy as np
import pytest

from bodyned.core import quat as Q

from nasa_helpers import NASA, TOOLS, build_c, run_exe

G = NASA / "nasa/gunns"
SEQ_MAP = {123: "XYZ", 132: "XZY", 213: "YXZ", 231: "YZX", 312: "ZXY", 321: "ZYX"}


@pytest.fixture(scope="module")
def gunns_exe(tmp_path_factory):
    pre = TOOLS / "build" / "gunns_euler_harness.exe"
    if pre.exists():
        return pre
    D, MS, H = G / "aspects/dynamics", G / "ms-utils", TOOLS / "c_harness"
    srcs = [H / "gunns_euler_harness.cpp", H / "gunns_shim.cpp"]
    srcs += [D / f"GunnsDynEuler{s}.cpp" for s in ("123", "132", "213", "231", "312", "321", "Base")]
    srcs += [D / "GunnsDynUtils.cpp", MS / "math/UnitConversion.cpp"]
    srcs += [MS / f"software/exceptions/Ts{n}Exception.cpp" for n in ("Base", "Numerical", "OutOfBounds",
                                                                         "Initialization")]
    return build_c(tmp_path_factory.mktemp("gunns"), "gunns_euler_harness", srcs, [G, MS], cxx=True)


def test_tolsing_definition_in_source():
    p = G / "aspects/dynamics/GunnsDynEulerBase.cpp"
    if not p.exists():
        pytest.skip("unavailable-locally: nasa/gunns")
    text = p.read_text(encoding="utf-8", errors="replace")
    assert "TOLSING = std::sin(UnitConversion::PI_OVER_2 - 1.0e-6)" in text
    assert Q.SINGULAR_TOL_RAD == 1e-6               # our band has the same half-width


def _cases(seq, n, rng):
    """Random angles, a quarter inside the GUNNS band, some just outside it (kept 1e-9 rad away from the band
    edge so float rounding cannot put the two implementations on different sides)."""
    out = []
    for k in range(n):
        a = rng.uniform(-np.pi, np.pi, 3)
        r = k % 4
        if r == 1:
            a[1] = np.pi / 2 - 10 ** rng.uniform(-9, -6.2)
        elif r == 2:
            a[1] = -np.pi / 2 + 10 ** rng.uniform(-9, -6.2)
        elif r == 3:
            a[1] = np.sign(rng.uniform(-1, 1)) * (np.pi / 2 - 10 ** rng.uniform(-5.8, -3))
        else:
            a[1] = rng.uniform(-1.5, 1.5)
        out.append(a)
    return np.array(out)


@pytest.mark.oracle
@pytest.mark.parametrize("seq", sorted(SEQ_MAP))
def test_euler_extraction_matches_gunns(gunns_exe, seq, oracle_record):
    rng = np.random.default_rng(seq)
    angles = _cases(seq, 400, rng)
    ours_seq = SEQ_MAP[seq]
    q = Q.from_euler(angles, ours_seq)                            # our active Hamilton quaternion
    q_gunns = Q.conjugate(q)                                      # GUNNS left-handed = conjugate
    lines = "".join(f"{seq} " + " ".join(repr(float(x)) for x in qq) + "\n" for qq in q_gunns)
    out = run_exe(gunns_exe, lines).strip().splitlines()
    assert len(out) == len(q)
    g_ang = np.array([[float(x) for x in ln.split("|")[0].split()[1:]] for ln in out])
    g_sing = np.array([int(ln.split()[0]) for ln in out])
    e = Q.to_euler(q, ours_seq)
    d = (e.angles - g_ang + np.pi) % (2 * np.pi) - np.pi
    far = g_sing == 0
    err_far = np.abs(d[far]).max()
    err_band = np.abs(d[~far]).max()
    # both rebuild the same attitude
    rebuild = np.degrees(Q.angle_between(Q.from_euler(g_ang, ours_seq), q)).max()
    oracle_record(f"GUNNS GunnsDynEuler{seq} angles vs to_euler('{ours_seq}'), non-singular", err_far, int(far.sum()))
    oracle_record(f"GUNNS GunnsDynEuler{seq} angles vs ours, singular band", err_band, int((~far).sum()),
                  "3rd angle forced to 0 by both")
    assert (~far).sum() > 150
    assert np.array_equal(e.singular, ~far), "singular flags differ from GUNNS codes 1/2"
    assert set(np.unique(g_sing)) <= {0, 1, 2, 3, 4}
    assert err_far < 1e-9
    assert err_band < 1e-6                                       # info lost inside a 1e-6 rad band
    assert rebuild < 1e-4
