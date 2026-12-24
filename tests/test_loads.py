"""Sideways line loads, beams joined at their ends only, slabs over each other."""
import numpy as np
import pytest
from osd.analysis.run import Settings, analyze
from osd.model.building import Building
from osd.model.check import check_model
from osd.model.mesh import build_mesh


def frame() -> Building:
    b = Building("side")
    b.set_stories(0, [("2F", 4000)])
    b.concrete("C28", 28.0)
    b.section("COL", "C28", 500, 500)
    b.section("BM", "C28", 300, 600)
    for name, at in {"C1": (0, 0), "C2": (6000, 0), "C3": (0, 5000), "C4": (6000, 5000)}.items():
        b.column(name, at, "2F", "COL")
        b.support(at, fixed="UX UY UZ RX RY RZ")
    b.beam("G1", (0, 0), (6000, 0), "2F", "BM")
    b.beam("G2", (0, 5000), (6000, 5000), "2F", "BM")
    b.pattern("SIDL", "Super Dead")
    return b


@pytest.mark.parametrize("direction, expected", [("X", (-60e3, 0, 0)), ("Y", (0, -60e3, 0)), ("down", (0, 0, 60e3))])
def test_reactions_oppose_the_load(direction, expected):
    b = frame()
    b.line_load("G1", "SIDL", 10.0, direction=direction)
    assert analyze(b, Settings()).case("SIDL").R[:, :3].sum(axis=0) == pytest.approx(expected, abs=1.0)


def test_a_local_load_bends_the_beam_about_its_weak_axis_and_is_no_mass():
    b = frame()
    b.mass_source = {"SIDL": 1.0}
    b.line_load("G1", "SIDL", 10.0, direction="3")
    a = analyze(b, Settings())
    k = [n for n, e in enumerate(a.station_index) if a.mesh.elements[e].frame == "G1"]
    F, x = a.case("SIDL").F[k], a.station_x[k]
    ends, middle = F[[0, -1], 4].mean(), F[np.argmin(abs(x - 3000)), 4]
    clear = x[-1] - x[0]
    assert abs(middle - ends) == pytest.approx(10.0 * clear**2 / 8, rel=0.01)
    assert a.engine.node_mass.sum() == pytest.approx(0.0, abs=1e-9)


def test_a_wrong_direction_is_refused():
    with pytest.raises(ValueError, match="direction"):
        frame().line_load("G1", "SIDL", 1.0, direction="Z")


def test_a_beam_not_joined_passes_the_beams_that_cross_it():
    b = frame()
    b.beam("B1", (3000, 0), (3000, 5000), "2F", "BM")
    assert len(build_mesh(b).pieces["G1"]) == 2
    b.frames["G1"].joined = False
    mesh = build_mesh(b)
    assert len(mesh.pieces["G1"]) == 1 and len(mesh.pieces["G2"]) == 2


def test_slabs_over_each_other_are_reported_and_a_hole_ends_it():
    b = frame()
    outline = [(0, 0), (6000, 0), (6000, 5000), (0, 5000)]
    inner = [(0, 0), (3000, 0), (3000, 5000), (0, 5000)]
    b.slab("S1", outline, "2F", 125, "C28", loads={"SIDL": 0.001})
    b.slab("S2", inner, "2F", 125, "C28", loads={"SIDL": 0.012})
    assert any("S1 and S2 overlap" in t and "15.0 m2" in t for _, t in check_model(b))
    both = analyze(b, Settings()).case("SIDL").R[:, 2].sum()
    b.slabs["S1"].holes.append(inner)
    assert not any("overlap" in t for _, t in check_model(b))
    assert both - analyze(b, Settings()).case("SIDL").R[:, 2].sum() == pytest.approx(15e6 * 0.001, rel=1e-3)


def test_an_edge_without_a_beam():
    """Three sides held, two-way: all of the load on the beams here, as ETABS a part to the two corners."""
    b = frame()
    b.beam("G3", (0, 0), (0, 5000), "2F", "BM")
    b.slab("S1", [(0, 0), (6000, 0), (6000, 5000), (0, 5000)], "2F", 125, "C28", loads={"SIDL": 0.002})
    warning = [t for state, t in check_model(b) if state == "WARN" and "no beam" in t]
    assert len(warning) == 1 and "6 m2" in warning[0]                 # the triangle 5 m x 2.5 m / 2
    a = analyze(b, Settings())
    assert a.case("SIDL").R[:, 2].sum() == pytest.approx(60e3)
    assert "SIDL" not in a.loads.direct
    b.bare_edges_carry = True
    c = analyze(b, Settings())
    assert c.case("SIDL").R[:, 2].sum() == pytest.approx(60e3)
    corner = c.loads.direct["SIDL"][:, 2]
    assert sorted(corner[corner < 0]) == pytest.approx([-6250.0, -6250.0], rel=1e-3)


def test_a_bare_edge_that_ends_on_a_beam_loads_the_beam_there():
    b = frame()
    b.beam("G3", (0, 0), (0, 5000), "2F", "BM")
    b.slab("S1", [(0, 0), (3000, 0), (3000, 5000), (0, 5000)], "2F", 125, "C28", loads={"SIDL": 0.002})
    b.bare_edges_carry = True
    a = analyze(b, Settings())
    direct = a.loads.direct["SIDL"][:, 2]
    at = {tuple(round(v) for v in a.mesh.xyz[n]) for n in np.flatnonzero(direct)}
    assert at == {(3000, 0, 4000), (3000, 5000, 4000)} and len(a.mesh.pieces["G1"]) == 2
    assert not any("no joint" in w for w in a.loads.warnings)


def test_a_bare_corner_in_the_air_is_reported():
    b = frame()
    b.slab("S1", [(0, 0), (6000, 0), (6000, -2000), (0, -2000)], "2F", 125, "C28", loads={"SIDL": 0.002})
    b.bare_edges_carry = True
    assert any("no joint at the corner" in t for _, t in check_model(b))


def test_an_upward_local_load_is_mass():
    b = frame()
    b.mass_source = {"SIDL": 1.0}
    b.line_load("G1", "SIDL", -10.0, direction="2")
    a = analyze(b, Settings())
    assert a.case("SIDL").R[:, 2].sum() == pytest.approx(60e3)
    assert a.engine.node_mass.sum() == pytest.approx(60e3 / 9806.65, rel=1e-3)


@pytest.mark.parametrize("direction", ["X", "Y", "2"])
def test_sideways_loads_balance_in_the_check_and_the_report(direction):
    from osd.model.check import check_results
    from osd.report.facts import equilibrium

    b = frame()
    b.line_load("G1", "SIDL", 10.0, direction=direction)
    a = analyze(b, Settings())
    assert all(state != "FAIL" for state, _ in check_results(a))
    assert equilibrium(a)["Difference"].max() < 0.1 and equilibrium(a)[["Load X", "Load Y", "Load Z"]].abs().max().max() > 59


def test_a_hole_counts_in_the_areas_and_the_notes():
    from osd.design.panels import slab_model
    from osd.report.facts import slab_areas, slab_load_check

    b = frame()
    b.beam("B1", (3000, 0), (3000, 5000), "2F", "BM")
    b.beam("G3", (6000, 0), (6000, 5000), "2F", "BM")
    b.slab("S1", [(0, 0), (6000, 0), (6000, 5000), (0, 5000)], "2F", 125, "C28", loads={"SIDL": 0.002},
           holes=[[(0, 0), (3000, 0), (3000, 5000), (0, 5000)]])
    assert slab_areas(b)["S1"] == pytest.approx(15e6)
    assert slab_load_check(analyze(b, Settings()))["Difference (%)"].abs().max() < 0.1
    assert "1 openings" in slab_model(b)[2][0]


def test_a_point_load_on_a_beam_not_joined():
    from osd.model.building import PointLoad

    b = frame()
    b.frames["G1"].joined = False
    b.point_loads.append(PointLoad((2000.0, 0.0, 4000.0), "SIDL", (0.0, 0.0, -5e3, 0.0, 0.0, 0.0)))
    assert analyze(b, Settings()).case("SIDL").R[:, 2].sum() == pytest.approx(5e3)


def test_slab_corners_a_few_mm_apart_make_one_joint():
    b = frame()
    b.slab("S1", [(0, 0), (3000, 0), (3000, 5000), (0, 5000)], "2F", 125, "C28", loads={"SIDL": 0.002})
    b.slab("S2", [(3002, 1.5), (5998, 0), (5998, 5000), (3002, 4998.5)], "2F", 125, "C28", loads={"SIDL": 0.002})
    b.bare_edges_carry = True
    mesh = build_mesh(b)
    assert len(mesh.pieces["G1"]) == 2 and min(e.L for e in mesh.elements) > 100
    assert analyze(b, Settings()).case("SIDL").R[:, 2].sum() == pytest.approx(60e3, rel=0.005)
