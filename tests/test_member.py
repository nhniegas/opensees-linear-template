"""Hand-checked members: the numpy member against beam theory and against OpenSees."""
import numpy as np
import pytest

from osd.analysis.engine import Engine, ops
from osd.model.building import Building
from osd.model.member import Element, axes
from osd.model.mesh import build_mesh

E, NU = 25000.0, 0.2


def element(ri=0.0, rj=0.0, rel_i="", rel_j="", i=(0, 0, 0), j=(6000, 0, 0)):
    L = float(np.linalg.norm(np.subtract(j, i)))
    b, h = 300.0, 600.0
    return Element("x", 0, 1, L, axes(i, j), E, E / 2.4, b * h, 3e9, b * h**3 / 12, h * b**3 / 12,
                   b * h * 5 / 6, b * h * 5 / 6, ri, rj, rel_i, rel_j, 0.0, np.linspace(ri, L - rj, 5))


def test_uniform_load_fixed_ends():
    e, w = element(), -10.0
    m = e.loaded(([], [(0, 6000, w, w)], []))
    assert m[0, 5] == pytest.approx(-10 * 6000**2 / 12, rel=1e-9)
    assert m[2, 5] == pytest.approx(10 * 6000**2 / 24, rel=1e-9)
    assert m[0, 1] == pytest.approx(-30000, rel=1e-9)          # ETABS sign: V2 = -dM3/dx


def test_triangle_simple_span():
    e = element(rel_i="M2 M3", rel_j="M2 M3")
    m = e.loaded(([], [(0, 3000, 0, -10.0), (3000, 6000, -10.0, 0)], []))
    assert m[2, 5] == pytest.approx(10 * 6000**2 / 12, rel=1e-9)     # w L2 / 12
    assert m[0, 5] == pytest.approx(0, abs=1e-3)


def test_rigid_zones_keep_equilibrium():
    e = element(ri=300, rj=200)
    f = e.joint_forces(([], [(0, 6000, -10, -10)], []))
    assert f[2] + f[8] == pytest.approx(-60000)
    assert -f[4] - f[10] + 6000 * f[8] == pytest.approx(-10 * 6000**2 / 2)   # moment about joint I


@pytest.mark.parametrize("options", [{}, {"ri": 300, "rj": 250}, {"rel_i": "M3 M2"}, {"rel_j": "M3 M2"},
                                     {"rel_i": "M3 M2", "rel_j": "M3 M2"},
                                     {"ri": 300, "rj": 250, "rel_j": "M3 M2"},
                                     {"ri": 300, "rj": 250, "rel_i": "M3 M2", "rel_j": "M3 M2"}])
def test_member_matches_opensees(options):
    """The recovery uses the same stiffness as the element OpenSees assembles."""
    e = element(**options, j=(3600, 0, 4800))
    engine = Engine.__new__(Engine)
    engine.transf = 0
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 0.0), ops.node(2, 3600.0, 0.0, 4800.0)
    engine._member(1, e)
    rng = np.random.default_rng(1)
    u = rng.uniform(-1, 1, 12) * np.tile([1, 1, 1, 1e-3, 1e-3, 1e-3], 2)
    for n in (0, 1):
        for d in range(6):
            ops.setNodeDisp(n + 1, d + 1, float(u[6 * n + d]), "-commit")
    ops.constraints("Plain"), ops.numberer("Plain"), ops.system("BandGeneral"), ops.algorithm("Linear")
    ops.integrator("LoadControl", 0.0), ops.analysis("Static", "-noWarnings")
    ops.reactions()
    got = np.array(ops.eleForce(1))
    k, _ = e.stiffness()
    T = e.rigid() @ e.turn()
    want = T.T @ k @ T @ u
    np.testing.assert_allclose(got, want, atol=1e-6 * np.abs(want).max())


def test_beam_splits_where_beams_meet():
    b = Building()
    b.set_stories(0, [("2F", 3000)])
    b.concrete("C", 28)
    b.section("S", "C", 300, 500)
    for x in (0, 6000):
        b.column(f"C{x}", (x, 0), "2F", "S")
    b.beam("G", (0, 0), (6000, 0), "2F", "S")
    b.beam("B", (2000, 0), (2000, 4000), "2F", "S", pinned=True)
    mesh = build_mesh(b)
    assert [mesh.elements[k].L for k in mesh.pieces["G"]] == [2000, 4000]
    assert mesh.offsets["G"] == (250, 250)             # the column depth (local 2) lies along X
