"""A cantilever wall against beam theory, in its plane and out of it."""
import numpy as np
import pytest

from osd.analysis.engine import Engine
from osd.model.building import Building
from osd.model.mesh import build_mesh

MODS = {"f11": 0.7, "f22": 0.7, "f12": 1.0, "m11": 0.25, "m22": 0.25, "m12": 0.25}


def tip(direction, mods):
    b = Building()
    b.set_stories(0, [(f"L{k}", 3500) for k in range(1, 5)])
    b.concrete("C", 28.0)
    b.wall_mesh = 600
    for k in range(1, 5):
        b.wall(f"W{k}", (0, 0), (6000, 0), f"L{k}", 250, "C", pier="P", mods=mods)
    for x in (0, 6000):
        b.support((x, 0), fixed="UX UY UZ RX RY RZ")
    mesh = build_mesh(b)
    engine = Engine(mesh, np.zeros(len(mesh.xyz)))
    top = [n for n, p in enumerate(mesh.xyz) if abs(p[2] - 14000) < 1]
    load = np.zeros((len(mesh.xyz), 6))
    load[top, direction] = 1e5 / len(top)
    return engine.solve(load)[top, direction].mean(), b.materials["C"].E


@pytest.mark.parametrize("mods", [dict.fromkeys(MODS, 1.0), MODS])
def test_cantilever_wall(mods):
    H, F, t, L = 14000.0, 1e5, 250.0, 6000.0
    u, E = tip(0, mods)
    want = F * H**3 / (3 * E * mods["f22"] * t * L**3 / 12) + F * H / (E / 2.4 * mods["f12"] * t * L * 5 / 6)
    assert u == pytest.approx(want, rel=0.02)
    v, E = tip(1, mods)                    # out of plane; the wide strip is a little stiffer (Poisson)
    assert v == pytest.approx(F * H**3 / (3 * E * mods["m22"] * L * t**3 / 12), rel=0.03)
