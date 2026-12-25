"""Beams curved in plan and in elevation: geometry, closed forms, loads, design and output."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare_reference import load_model  # noqa: E402

from osd.analysis.run import Settings, analyze  # noqa: E402
from osd.design.curved import AXIAL_FAILED, FAR_END, joint_tables  # noqa: E402
from osd.design.members import DesignOptions, connect, design_beams, design_members, extract  # noqa: E402
from osd.model import curve  # noqa: E402
from osd.model.building import Building, PointLoad  # noqa: E402
from osd.model.check import check_model, equilibrium  # noqa: E402
from osd.model.mesh import build_mesh  # noqa: E402

R, HALF = 5000.0, math.sqrt(0.5)
ALL = "UX UY UZ RX RY RZ"
GROSS = {"I33": 1.0, "I22": 1.0, "J": 1.0}


def one(start, end, **how):
    b = Building("one")
    b.set_stories(0, [("L", 5000.0)])
    b.concrete("C", 28.0)
    b.section("B", "C", 300, 500)
    b.pattern("D", "Dead")
    return b, b.curved_beam("CB", start, end, "L", "B", mods=GROSS, cardinal=10, rigid_zone=0.0, **how)


def solved(b):
    a = analyze(b, Settings())
    return a, next(c for c in a.cases if c.name == "D")


# ---- geometry ----
def test_arc():
    points = curve.arc((R, 0), (R * HALF, R * HALF), (0, R), joints=[1 / 3, (R * math.cos(1.2), R * math.sin(1.2))])
    assert points[0] == (R, 0) and points[-1] == (0, R)
    assert np.allclose(np.hypot(*np.array(points).T), R)
    turns = np.diff([math.atan2(y, x) for x, y in points])
    assert (turns > 0).all() and turns.max() <= math.radians(5.0) + 1e-9
    assert min(math.dist(p, (R * math.cos(math.pi / 6), R * math.sin(math.pi / 6))) for p in points) < 1e-6
    with pytest.raises(ValueError, match="straight line"):
        curve.arc((0, 0), (1000, 0), (2000, 0))
    with pytest.raises(ValueError, match="does not reach"):
        curve.third_point((0, 0), (6000, 0), radius=2000)
    left, right = (curve.third_point((0, 0), (6000, 0), radius=5000, side=s) for s in ("left", "right"))
    assert np.allclose(left, (3000, 1000)) and np.allclose(right, (3000, -1000))


def test_a_curved_beam_is_one_member():
    b, f = one((R, 0), (0, R), through=(R * HALF, R * HALF), joints=[0.5])
    assert f.curved == "plan" and f.length == pytest.approx(math.pi / 2 * R, rel=1e-3)
    assert np.allclose(b.on_curve("CB", 0.5), (R * HALF, R * HALF))
    assert b.along("CB", 1, 0) == b.along("CB")[::-1]
    mesh = build_mesh(b)
    assert len(mesh.pieces["CB"]) == len(f.path) + 1 == len(f.pieces)
    with pytest.raises(ValueError, match="turns over"):
        b.curved_beam("CB2", (0, 0), (6000, 0), "L", "B", radius=4000, pinned=True)
    f = b.curved_beam("CB3", (0, 0), (6000, 0), "L", "B", radius=4000)
    assert f.mods["J"] == f.mods["I33"] == 0.35                           # equilibrium torsion: GJ is not dropped


# ---- closed forms ----
def test_quarter_circle_cantilever():
    b, f = one((R, 0), (0, R), through=(R * HALF, R * HALF))
    b.support((R, 0.0), 5000.0, ALL)
    P = 1e4
    b.point_loads.append(PointLoad((0.0, R, 5000.0), "D", (0, 0, -P, 0, 0, 0)))
    a, c = solved(b)
    s, m, th = b.sections["B"], b.materials["C"], math.pi / 2
    tip = P * R**3 * ((th / 2 - math.sin(2 * th) / 4) / (m.E * s.i33)
                      + (1.5 * th - 2 * math.sin(th) + math.sin(2 * th) / 4) / (m.Gs * s.j)) + P * R * th / (m.Gs * s.shear_area)
    assert -c.U[a.mesh.node(f.j), 2] == pytest.approx(tip, rel=0.005)
    assert abs(c.F[0, 5]) == pytest.approx(P * R, rel=0.002)                   # M = T = P R at the support
    assert abs(c.F[0, 3]) == pytest.approx(P * R, rel=0.002)


def test_quarter_circle_fixed_at_both_ends():
    b, f = one((R, 0), (0, R), through=(R * HALF, R * HALF))
    for p in ((R, 0.0), (0.0, R)):
        b.support(p, 5000.0, ALL)
    b.line_load("CB", "D", 10.0)
    _, c = solved(b)
    s, m = b.sections["B"], b.materials["C"]
    t, stiff = np.linspace(0, math.pi / 4, 20001), m.E * s.i33 / (m.Gs * s.j)
    A, B, m0, t0 = np.cos(t), np.sin(t), -10 * R * R * (1 - np.cos(t)), -10 * R * R * (t - np.sin(t))
    crown = -np.trapezoid(m0 * A + stiff * t0 * B, t) / np.trapezoid(A * A + stiff * B * B, t)
    assert c.F[:, 5].max() == pytest.approx(crown, rel=0.005)
    assert c.F[:, 5].min() == pytest.approx(crown * A[-1] + m0[-1], rel=0.005)
    assert abs(c.F[0, 3]) == pytest.approx(abs(crown * B[-1] + t0[-1]), abs=0.003 * abs(c.F[:, 5].min()))


def test_two_hinged_arch():
    span, rise = 12000.0, 3000.0
    b, f = one((0, 0), (span, 0), rise=rise, pinned=True)
    assert f.curved == "elevation" and max(p[2] for p in f.points) == pytest.approx(8000)
    for x in (0.0, span):
        b.support((x, 0.0), 5000.0, ALL)
    b.line_load("CB", "D", 10.0)
    a, c = solved(b)
    s, E = b.sections["B"], b.materials["C"].E
    r = (span**2 / 4 + rise**2) / (2 * rise)
    phi = math.asin(span / 2 / r)
    t = np.linspace(-phi, phi, 40001)
    y, V = r * np.cos(t) - (r - rise), 10 * r * phi
    M0 = V * (span / 2 + r * np.sin(t)) - 10 * r * ((t + phi) * r * np.sin(t) + (np.cos(t) - math.cos(phi)) * r)
    Q0 = V - 10 * r * (t + phi)
    H = (np.trapezoid(M0 * y * r / (E * s.i33), t) + np.trapezoid(Q0 * np.sin(t) * np.cos(t) * r / (E * s.area), t)) / (
        np.trapezoid(y * y * r / (E * s.i33), t) + np.trapezoid(np.cos(t)**2 * r / (E * s.area), t))
    assert abs(c.R[a.mesh.node(f.i), 0]) == pytest.approx(H, rel=0.005)
    assert -c.F[0, 0] == pytest.approx(H * math.cos(phi) + V * math.sin(phi), rel=0.005)


# ---- the benchmark building ----
@pytest.fixture(scope="module")
def run():
    module = load_model(BENCH / "curve1")
    a = analyze(module.build(), module.settings())
    options = DesignOptions()
    return a, options, design_members(a, options)


def _row(design, name):
    return design.beams[design.beams["UniqueName"] == name].iloc[0]


def test_loads_of_the_building(run):
    a = run[0]
    assert not [m for m in check_model(a.building) if m[0] == "FAIL"]
    for name, axis, given, found in equilibrium(a):
        assert found == pytest.approx(given, abs=1.0), (name, axis)
    # the slab with the round edge: every kN of it arrives
    areas = {s.name: abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(s.outline, s.outline[1:] + s.outline[:1]))) / 2
             for s in a.building.slabs.values() if s.story == "2F"}
    live = next(c for c in a.cases if c.name == "LIVE")
    assert live.R[:, 2].sum() == pytest.approx(2.4e-3 * sum(areas.values()), rel=1e-3)


def test_mass_lies_on_the_curve():
    """Own weight and load of a quarter circle: the mass is centred on the arc, not between its ends."""
    b, f = one((R, 0), (0, R), through=(R * HALF, R * HALF))
    b.patterns["D"].self_weight = 1.0
    b.mass_source = {"D": 1.0}
    b.line_load("CB", "D", 3.0)
    b.support((R, 0.0), 5000.0, ALL)
    a, _ = solved(b)
    m, xyz = a.loads.mass(b.mass_source), np.array(a.mesh.xyz)
    assert m.sum() * 9806.65 == pytest.approx((3.0 + 300 * 500 * b.materials["C"].weight) * f.length, rel=2e-3)
    assert (m @ xyz[:, 0]) / m.sum() == pytest.approx(2 * R / math.pi, rel=0.003)


def test_design_of_curved_beams(run):
    a, options, design = run
    girder, cantilever, arch = (_row(design, n) for n in ("2FGX-3", "2FBX-9", "RDBX-9"))
    assert girder["Torsion_Basis"].startswith("Analysis torsion") and cantilever["Torsion_Basis"].startswith("Analysis torsion")
    assert "2FGX-1A" not in {n for n, t in zip(design.beams["UniqueName"], design.beams["Torsion_Basis"]) if t.startswith("Analysis torsion (a c")}
    assert "Cantilever" in cantilever["SupportStatus"]
    assert girder["Defl_span_mm"] == 6000 and "twist" in girder["Defl_span"]
    assert girder["Carrier_Depth_Check"] == "PASS" and girder["Carried_Beam_Depth"] == 500
    assert arch["Curved_Pu_kN"] < 0 and arch["Design_Status"] == "OK"


def test_deflection_has_the_twist(run):
    """The tip of the curved cantilever goes down more than M / EI alone gives."""
    a, options, design = run
    from design.concrete.beams.design import design_beams as sdt_beams
    from design.concrete.beams.design import load_path_pushes

    tables, _ = extract(connect(a, options), options)
    plain = sdt_beams(tables, options.smrf, options.gravity_combo, options.beam_bars, long_limit_divisor=options.long_limit,
                      load_path=load_path_pushes(tables, options.gravity_combo))
    straight = plain[plain["UniqueName"] == "2FGX-3"].iloc[0]
    assert _row(design, "2FGX-3")["Defl_total_mm"] != straight["Defl_total_mm"]
    assert len(design.beams) == len(plain) and list(design.beams["UniqueName"]) == list(plain["UniqueName"])


def test_too_much_compression(run):
    a, options, _ = run
    tables, _ = extract(connect(a, options), options)
    forces = tables["FACTORED LOADS"].copy()
    forces.loc[forces["UniqueName"] == "RDBX-9", "P"] = -500.0           # over 0.10 x 27.6 x 300 x 500 = 414 kN
    beams = design_beams({**tables, "FACTORED LOADS": forces}, options)
    assert set(beams.loc[beams["UniqueName"] == "RDBX-9", "Design_Status"]) == {AXIAL_FAILED}


def test_joints_see_the_beam_where_it_meets_the_column(run):
    a, options, design = run
    tables, _ = extract(connect(a, options), options)
    given, beams = joint_tables(tables, design.beams)
    assert "2FGX-3" + FAR_END in set(beams["UniqueName"])
    conn, points = given["CONNECTIVITY"].set_index("UniqueName"), given["POINTS"].set_index("UniqueName")
    xy = [points.loc[conn.loc["2FGX-3", end], ["X", "Y"]].astype(float).to_numpy() for end in ("UniquePtI", "UniquePtJ")]
    way = (xy[1] - xy[0]) / np.linalg.norm(xy[1] - xy[0])
    centre, _ = curve.circle((6000, 6000), (9000, 8500), (12000, 6000))
    out = (np.array([6000, 6000]) - centre) / np.linalg.norm(np.array([6000, 6000]) - centre)
    assert abs(way @ out) < 0.01                                           # square to the radius
    assert not design.columns["UniqueName"].str.contains(FAR_END).any()


def test_a_column_under_the_middle_is_refused():
    b, _ = one((R, 0), (0, R), through=(R * HALF, R * HALF), joints=[0.5])
    b.section("K", "C", 400, 400)
    b.column("K1", b.on_curve("CB", 0.5), "L", "K")
    b.support(b.on_curve("CB", 0.5), fixed=ALL)
    assert any(level == "FAIL" and "between its ends" in text for level, text in check_model(b))


def test_pictures_and_plan(run, tmp_path):
    import ezdxf
    from etabs_api.workflows.framing_plans import extent

    from osd.drawings import plans as sheets
    from osd.viz import geometry, plans

    a, _, design = run
    b = a.building
    solid = geometry.member(b, b.frames["2FGX-3"])
    rings = len(b.frames["2FGX-3"].points)
    assert len(solid.points) == 4 * rings and solid.triangles.max() < len(solid.points)
    plans.force_plan(a, "SIDL", "T", "2F", tmp_path / "t.png")
    plans.force_elevation(a, "SIDL", "M", tmp_path / "m.png", grid="1")
    floor = sheets.floor_plans(b)[0]
    where = sheets.write_plan(b, floor, sheets.plan_grids(b), extent([floor]), tmp_path / "p.dxf", 50.0)
    msp = ezdxf.readfile(tmp_path / "p.dxf").modelspace()
    texts = [t.dxf.text for t in msp.query("TEXT")]
    assert texts.count("2FGX-3") == 1 and not [t for t in texts if sheets.PIECE in t] and "2FGX-3" in where
    assert not msp.query("MLINE")


def test_etabs_objects():
    from osd.etabs.generate import objects, turned

    b = load_model(BENCH / "curve1").build()
    names = [o[0] for o in objects(b)]
    assert len(names) == len(set(names)) and "2FGX-3-1" in names and "2FGX-1A" in names
    assert sum(o[5] for o in objects(b) if o[1].name == "RDBX-9") == pytest.approx(b.frames["RDBX-9"].length)
    assert turned((1, 0, 0), (0, 5, 0)) and turned((0, 0, 5), (3, 0, 0)) and not turned((0, 0, 0), (0, 0, 3))
