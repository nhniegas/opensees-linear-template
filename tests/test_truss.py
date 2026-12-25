"""Trusses, angles and channels: properties and strengths by hand, layouts, statics, buckling, a floor over a chord, loop, drawings."""
import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare_reference import load_model  # noqa: E402

from osd.analysis.run import Settings, analyze  # noqa: E402
from osd.design.members import DesignOptions, design_members  # noqa: E402
from osd.loads.lateral import Seismic  # noqa: E402
from osd.model.building import Building, PointLoad  # noqa: E402
from osd.model.check import check_model, check_results  # noqa: E402
from osd.steel import nscp  # noqa: E402
from osd.steel.shapes import INCH, _folder, _named, _pair, aisc, principal, shape  # noqa: E402

E = 200000.0


@pytest.fixture(scope="module")
def analysis():
    module = load_model(BENCH / "truss1")
    return analyze(module.build(), module.settings())


@pytest.fixture(scope="module")
def design(analysis):
    return design_members(analysis, DesignOptions(steel={"slab_braces_beams": True}))


def one(kind="pratt", rise=0.0, depth=1000.0, n=6, floor=False, braces=(), **how):
    """A truss of 12 m on two pinned posts, 1 kN at every panel point of its top chord."""
    b = Building("truss")
    b.set_stories(0, [("R", 4000.0)])
    b.steel("A36", 248, 400)
    b.pattern("D", "Dead")
    b.pattern("P", "Live")
    for k, x in enumerate((0, 12000)):
        b.column(f"C{k}", (x, 0), "R", "HSS6X6X1/4_A36")
        b.support((x, 0), fixed="UX UY UZ RX RY RZ")
    b.truss("T", (0, 0), (12000, 0), "R", "2L_100X100X10X10_A36", "2L_90X90X8X10_A36", "2L_65X65X6X10_A36", depth, n, kind=kind, rise=rise, **how)
    b.truss_load("T", "P", 1.0)
    if floor:
        b.rigid_diaphragm("R")
    return b


def force(a, case, name, k=0):
    c = a.case(case)
    F = c.F[[r for r, e in enumerate(a.station_index) if a.mesh.elements[e].frame == name]]
    return F[:, k] / 1e3


# ---- shapes ----
def test_double_angles_against_the_table_of_aisc():
    n = 0
    for r in csv.DictReader(open(_folder() / "DBL_L_shapes.csv", encoding="utf-8-sig")):
        s, n = _pair(_named("L_shapes", r["shape"].replace("DBL_L", "2L"))), n + 1
        for v, power, key in ((s.Ix, 4, "Ix"), (s.Iy, 4, "Iy"), (s.Sx, 3, "Sx"), (s.Zy, 3, "Zy"), (math.sqrt(s.ro2), 1, "ro"), (s.H, 0, "H")):
            assert v / INCH ** power == pytest.approx(float(r[key]), rel=0.03), (r["shape"], key)
    assert n > 600


@pytest.mark.parametrize("name, beta", [("L8X6X1", 3.31), ("L8X4X1", 5.48), ("L6X4X1/2", 3.14), ("L4X3X1/2", 1.65)])
def test_principal_axes_of_unequal_angles(name, beta):
    s = aisc()[name]
    p = principal(s)
    assert p.Iw + p.Iz == pytest.approx(s.Ix + s.Iy)
    assert p.beta / INCH == pytest.approx(beta, rel=0.02)                   # AISC 360-10, Table C-F10.1


def test_shapes_by_dimension():
    for name, by_size in (("L4X4X1/2", "L_101.6X101.6X12.7"), ("C8X11.5", "CH_203.2X57.4X5.588X9.906")):
        s, q = aisc()[name], shape(by_size)
        for key in ("A", "Ix", "Iy", "Sx", "x"):
            assert getattr(q, key) == pytest.approx(getattr(s, key), rel=0.05), (name, key)
    assert shape("2L_100X75X8X10").d == 100 and shape("L_100X75X8").kind == "L" and shape("CH_200X75X9X12").kind == "C"


# ---- strengths ----
def test_one_angle_of_a_truss_by_hand():
    s = shape("L_90X90X8")
    for L in (1500.0, 2687.0):
        r = L / s.rx
        KLr = 72 + 0.75 * r if r <= 80 else 32 + 1.25 * r                    # NSCP 505.5(1)
        assert nscp.one_leg(s, L) == pytest.approx(KLr)
        Fe = math.pi ** 2 * E / KLr ** 2
        Fcr = 0.658 ** (248 / Fe) * 248 if KLr <= 4.71 * math.sqrt(E / 248) else 0.877 * Fe
        assert nscp.compression(s, 248, L, L, leg="long").value == pytest.approx(0.9 * Fcr * s.A, rel=1e-6)


def test_the_radius_is_about_the_axis_parallel_to_the_connected_leg():
    s, L = shape("L_100X75X8"), 2000.0
    assert s.rx > s.ry                                                       # the leg of 100 stands along the depth
    assert nscp.one_leg(s, L, "long") == pytest.approx(32 + 1.25 * L / s.ry)
    short = 72 + 0.75 * L / s.rx if L / s.rx <= 80 else 32 + 1.25 * L / s.rx
    assert nscp.one_leg(s, L, "short") == pytest.approx(max(short + 4 * ((100 / 75) ** 2 - 1), 0.95 * L / principal(s).rz))


def test_double_angle_buckles_with_a_twist_by_hand():
    s, L, a = shape("2L_100X100X10X10"), 3000.0, 1000.0
    G, one = 77200.0, s.one
    apart = (2 * one.x + 10) / (2 * one.ry)                                  # half the distance of the centroids / radius of one angle
    KLr = math.sqrt((L / s.ry) ** 2 + 0.82 * apart ** 2 / (1 + apart ** 2) * (a / one.ry) ** 2)                    # NSCP 505.6-2
    Fe = math.pi ** 2 * E / KLr ** 2
    Fcry = 0.658 ** (248 / Fe) * 248 if KLr <= 4.71 * math.sqrt(E / 248) else 0.877 * Fe
    Fcrz = G * s.J / (s.A * s.ro2)
    both = (Fcry + Fcrz) / (2 * s.H) * (1 - math.sqrt(1 - 4 * Fcry * Fcrz * s.H / (Fcry + Fcrz) ** 2))              # NSCP 505.4
    found = {q[0]: q[2] for q in nscp.compression(s, 248, 500.0, L, a=a).states}
    assert found["flexural-torsional buckling"] == pytest.approx(0.9 * both * s.A, rel=0.01)


def test_connectors_keep_one_angle_stiffer_than_the_pair():
    s = shape("2L_75X75X6X10")
    n, a = nscp.connectors(s, 2500.0, 2500.0, 2500.0)
    assert a == pytest.approx(2500.0 / (n + 1))
    assert a / principal(s.one).rz <= 0.75 * max(2500.0 / s.rx, 2500.0 / s.ry) + 1e-6             # NSCP 505.6.2
    assert 2500.0 / n / principal(s.one).rz > 0.75 * max(2500.0 / s.rx, 2500.0 / s.ry)


def test_a_special_brace_of_two_angles_says_how_its_connectors_are_detailed(design):
    from dataclasses import replace

    from osd.steel.frames import Role
    from osd.steel.members import SteelOptions, check

    d = replace(design.steel.demands["RT2-D1"], role=Role(part="brace", braced="SCBF"))
    c = check(d, shape("2L_100X100X10X10"), SimpleNamespace(name="A36", fy=248.0, fu=400.0, E=E, ry=None, rt=None), SteelOptions())
    assert c.values["stitches"]["n"] >= 2 and any("middle quarter" in n for n in c.notes)


# ---- trusses ----
@pytest.mark.parametrize("how", [{}, {"kind": "howe"}, {"kind": "warren"}, {"rise": 1500.0}, {"depth": 0.0, "rise": 2000.0},
                                 {"bearing": "top", "kind": "warren"}, {"depth_end": 1600.0}, {"kind": "warren", "posts": False}])
def test_layouts_stand_and_balance(how):
    a = analyze(one(**how), Settings())
    applied = sum(q.force[2] for q in a.building.point_loads if q.pattern == "P")
    assert -applied == pytest.approx(12.0e3, rel=0.01)
    assert not [t for level, t in check_results(a) if level == "FAIL"]
    assert a.case("P").U[:, 2].min() < -0.05


def test_chord_forces_are_the_moment_over_the_depth():
    a = analyze(one(), Settings())
    # 1 kN/m on 12 m: 2 kN at the inner joints, 1 kN at the ends
    top, bottom = force(a, "P", "T-TC"), force(a, "P", "T-BC")
    assert top.min() == pytest.approx(-18.0, rel=0.03)                       # M = 18 kN-m over 1 m
    assert bottom.max() == pytest.approx(16.0, rel=0.03)                     # at the joint before the middle: 5 x 4 - 2 x 2
    assert force(a, "P", "T-D1").max() == pytest.approx(5.0 * math.hypot(2, 1), rel=0.03)


def test_a_rigid_floor_does_not_hide_the_force_of_the_chord():
    free, held = (analyze(one(bearing="top", floor=f), Settings()) for f in (False, True))
    assert held.floor_chords and not free.floor_chords
    assert force(held, "P", "T-TC").min() == pytest.approx(force(free, "P", "T-TC").min(), rel=0.05)


def test_the_steel_checks_of_the_model():
    b = one(bearing="top", floor=True)
    said = [t for level, t in check_model(b) if level == "WARN"]
    assert any("in a rigid floor" in t for t in said) and any("sideways between its ends" in t for t in said)
    b = one()
    b.truss("X", (0, 5000), (12000, 5000), "R", "2L_90X90X8X10_A36", "2L_90X90X8X10_A36", "2L_65X65X6X10_A36", 1000, 6)
    assert any(level == "FAIL" and "truss X bears on nothing" in t for level, t in check_model(b))


def test_buckling_of_the_structure():
    def post(P):
        b = Building("post")
        b.set_stories(0, [("R", 6000.0)])
        b.steel("A36", 248, 400)
        b.pattern("D", "Dead")
        b.pdelta = {"D": 1.0}
        b.column("C", (0, 0), "R", "HSS6X6X1/4_A36")
        b.support((0, 0), fixed="UX UY UZ RX RY RZ")
        b.point_loads.append(PointLoad((0, 0, 6000.0), "D", (0, 0, -P, 0, 0, 0)))
        return b
    s = shape("HSS6X6X1/4")
    critical = 3 * E * s.Ix / 6000.0 ** 2                   # one element with P / h at its head: 3 EI / h2
    a = analyze(post(critical / 4), Settings())
    assert a.engine.buckling == pytest.approx(4.0, rel=0.02)
    with pytest.raises(RuntimeError, match="buckles under 0.8"):
        analyze(post(critical / 0.85), Settings())


def test_a_roof_without_bracing_is_refused():
    module = load_model(BENCH / "truss1")
    b = module.build()
    for name in [n for n in b.frames if n.startswith("RDX")]:
        del b.frames[name]
    with pytest.raises(RuntimeError, match="moves in Y most"):           # ETABS finds a negative period for it
        analyze(b, module.settings())


def test_mass_of_a_roof_stays_at_its_joints(analysis):
    z = analysis.engine.xyz[analysis.loose, 2]
    assert z.min() > 8999.0 and (z > 10000.0).sum() >= 9                    # the floor trusses sway with their floor
    f = analysis.statics["EQXPE"]
    assert f.floors.sum() + f.loose.sum() == pytest.approx(f.base_shear)


def test_against_etabs(analysis):
    """The run of ``generate_reference.py truss1`` in ETABS 22."""
    assert analysis.modes.periods[0] == pytest.approx(0.857, rel=0.01)
    assert analysis.modes.periods[1] == pytest.approx(0.499, rel=0.01)
    assert analysis.statics["EQXPE"].base_shear / 1e3 == pytest.approx(166.31, rel=0.01)


def test_wind_loads_of_the_model_without_a_floor():
    b = one(rise=1500.0)
    b.pattern("WX", "Wind")
    b.truss_load("T", "WX", -2.0)
    a = analyze(b, Settings())
    assert a.case("WX").R[:, 2].sum() == pytest.approx(-24.0e3, rel=0.01)
    assert not a.engine.floors


# ---- design ----
def test_unbraced_lengths_of_chords(design):
    d = design.steel.demands
    assert (d["RT2-TC1"].bracing.x, d["RT2-TC1"].bracing.y) == pytest.approx((1912.1, 1912.1), abs=1.0)          # a purlin at every joint
    assert (d["RT2-BC"].bracing.x, d["RT2-BC"].bracing.y) == pytest.approx((1875.0, 3750.0), abs=1.0)            # a strut at every other one
    assert d["FT3-BC"].bracing.y == pytest.approx(4500.0, abs=1.0)


def test_chord_check_by_hand(design):
    c, d = design.steel.checks["RT2-TC1"], design.steel.demands["RT2-TC1"]
    s = shape("2L_100X75X8X10")
    assert c.values["compression"].value == pytest.approx(
        nscp.compression(s, 248, d.bracing.x, d.bracing.y, a=c.values["stitches"]["a"]).value, rel=1e-6)
    rows = design.steel.table.set_index("UniqueName")
    assert rows.loc["RT2-TC1", "Kind"] == "chord" and rows.loc["RT2-D1", "Kind"] == "web"
    assert rows.loc["FT3-TC", "Pu (kN)"] < -600                              # the axial force the rigid floor hides


def test_sheets_of_angles_and_channels(design, analysis):
    from osd.steel.sheet import member_tables

    for name, word in (("RT2-TC1", "505.6"), ("RT1-D4", "505.5(1)"), ("RT1-V1", "505.4")):
        text = " ".join(str(x) for t in member_tables(design.steel, name, analysis.building) for x in (t.title, *t.rows, t.note))
        assert word in text and "nan" not in text


def test_loop_gives_a_truss_one_size_per_part():
    from osd.loop.steel import with_trusses

    b = one(kind="warren")
    groups = with_trusses(b, {"mine": ["C0", "C1"]})
    assert groups["mine"] == ["C0", "C1"]
    assert set(map(tuple, groups.values())) >= {tuple(n) for n in b.trusses["T"].members.values()}


def test_drawings(design, analysis, tmp_path):
    import ezdxf
    from osd.drawings import plans, schedules, trusses

    b = analysis.building
    pages = trusses.truss_pages(design.steel, b, tmp_path, (800.0, 700.0), ["2F", "RD"])
    where = {k for p in pages for k in p.where}
    assert {n for t in b.trusses.values() for n in t.names} <= where
    texts = [t.dxf.text for p in pages for t in ezdxf.readfile(p.path).modelspace().query("TEXT")]
    assert any(t.startswith("TRUSS FT1, FT2, FT3, FT4, FT5") for t in texts) and any(t.startswith("TRUSS RT1, RT3") for t in texts)
    rows = {r for p in schedules.steel_pages(design.steel, b, tmp_path, (800.0, 700.0), ["2F", "RD"]) for r in p.where}
    assert "RT1-D4" in rows
    floor = next(f for f in plans.floor_plans(b) if f.story == "RD")
    names = {f.name for f in floor.beams}
    assert "RT2" in names and "RT2-TC1" not in names and "RDP-21, RDS-21" in names          # the purlin over the strut


def test_seismic_rules_leave_trusses_out(analysis):
    from osd.irregularity.seismic_factors import redundancy

    module = load_model(BENCH / "truss1")
    assert all(r.rho >= 1.0 for r in redundancy(analysis).values())
    d = design_members(analyze(module.build(), Settings(seismic=Seismic(ca=0.44, cv=0.768, r=6.4))), DesignOptions(
        system="SB3", steel={"braced_frames": "SCBF", "slab_braces_beams": True}))
    assert not any(q.role for n, q in d.steel.demands.items() if q.truss or n.startswith("RDX"))          # nor the bracing of the roof
    assert np.isfinite(d.steel.table["Strength ratio"]).any()
