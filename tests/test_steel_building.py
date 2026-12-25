"""Steel members in a building: weight, forces, bracing, design, loop, pictures, plans and tables."""
import math
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare_reference import load_model  # noqa: E402

from osd.analysis.run import Settings, analyze  # noqa: E402
from osd.design.members import DesignOptions, design_members  # noqa: E402
from osd.model.building import Building  # noqa: E402
from osd.model.check import check_model  # noqa: E402
from osd.steel import nscp  # noqa: E402
from osd.steel.members import SteelOptions  # noqa: E402
from osd.steel.shapes import shape  # noqa: E402

ALL = "UX UY UZ RX RY RZ"


def simple(section="W18X50_A992", w=10.0, **how):
    """A pinned steel beam of 6 m between two concrete columns."""
    b = Building("simple")
    b.set_stories(0, [("L", 3000.0)])
    b.concrete("C", 28.0)
    b.steel("A992", 345, 450)
    b.steel("A500", 317, 400)
    b.section("CR_600X600", "C", 600, 600)
    b.pattern("D", "Dead")
    b.pattern("L", "Reducible Live")
    for n, x in enumerate((0, 6000), 1):
        b.column(f"C{n}", (x, 0), "L", "CR_600X600")
        b.support((x, 0), fixed=ALL)
    b.beam("SB", (0, 0), (6000, 0), "L", section, pinned=True, rigid_zone=0.0, **how)
    b.line_load("SB", "D", w)
    b.line_load("SB", "L", w)
    return b


@pytest.fixture(scope="module")
def run():
    module = load_model(BENCH / "steel1")
    a = analyze(module.build(), module.settings())
    return a, design_members(a, DesignOptions())


# ---- the strengths against the module of sdt ----
@pytest.mark.parametrize("name", ["W14X90", "W18X50", "W21X48", "W24X146", "W12X26", "W8X31"])
def test_same_strengths_as_sdt(name):
    from design.steel.wide_flange_aisc360 import WideFlangeCapacity

    s, other = shape(name), WideFlangeCapacity(name)
    for L in (2000.0, 5000.0, 9000.0):
        theirs = other.flexural_capacity(Lb=L, Cb=1.0).design_capacity
        assert nscp.flexure(s, 345.0, L).value / 1e6 == pytest.approx(theirs, rel=0.001)
        theirs = other.compressive_capacity(None, L, L, L).design_capacity        # AISC 360-22: other rules for slender webs
        assert nscp.compression(s, 345.0, L, L).value / 1e3 == pytest.approx(theirs, rel=0.015 if "slender" in nscp.compression(s, 345.0, L, L).state else 0.001)


# ---- one beam ----
def test_simple_beam_moment_deflection_and_ratio():
    a = analyze(simple(), Settings())
    d = design_members(a, DesignOptions()).steel
    c, s = d.checks["SB"], shape("W18X50")
    wu, L = 1.2 * 10 + 1.6 * 10, 5400.0                   # the pins are at the faces of the 600 mm columns, as in ETABS
    Mu = wu * L**2 / 8
    Cb = 12.5 / (2.5 + 6 * (4 * 1200 * 4200 / L**2) + 4)  # braced at 0 and 6000: its quarter points are 1200 mm from the pins
    P, M3 = abs(d.demands["SB"].forces[..., 5]).max(), nscp.flexure(s, 345.0, 6000.0, Cb).value
    x = d.demands["SB"].x - 300                           # every 0.5 m or less, as ETABS: the middle can lie between two
    assert P == pytest.approx(max(wu * s * (L - s) / 2 for s in x), rel=1e-3) and P > 0.99 * Mu
    # its end shear, 300 mm off the columns, bends them: held by the beam at the top, H = 1.5 V e / h
    H = 1.5 * (wu * L / 2) * 300 / 3000
    axial = H / 2 / nscp.compression(s, 345.0, 6000.0, 6000.0).value
    assert abs(d.demands["SB"].forces[..., 0]).max() == pytest.approx(H, rel=0.06)
    assert c.ratios["Axial and bending"][0] == pytest.approx(axial + P / M3, rel=0.01)
    exact = 5 * 10 * L**4 / (384 * 200000 * s.Ix)
    row = d.table.iloc[0]
    assert d.demands["SB"].deflection["live"] == pytest.approx(exact, rel=0.02) and row["Live deflection (mm)"] in (1.6, 1.7)
    ends = d.end_forces
    assert len(ends) and c.ratios["Shear"][0] == pytest.approx(wu * L / 2 / nscp.shear(s, 345.0).value, rel=0.01)


def test_options_change_the_unbraced_length():
    a = analyze(simple(), Settings())
    free = design_members(a, DesignOptions()).steel.checks["SB"].ratio
    held = design_members(a, DesignOptions(steel={"members": {"SB": {"Lb": 1500.0, "Cb": 1.0}}})).steel.checks["SB"]
    assert held.ratios["Axial and bending"][0] < free
    for wrong in ({"unknown": 1}, {"members": {"SB": {"Kz": 1}}}, {"net_area": 0}):
        with pytest.raises(ValueError):
            SteelOptions.read(wrong)


def test_weight_of_a_tube_is_the_nominal_one():
    """The strength uses the design wall, 0.93 of the nominal one; the weight is that of the whole wall."""
    b = simple("HSS14X6X1/2_A500")
    b.pattern("SW", "Dead", 1.0)
    a = analyze(b, Settings())
    s = shape("HSS14X6X1/2")
    assert s.weight == pytest.approx(62.46 * 0.0145939, rel=0.01)
    down = next(c for c in a.cases if c.name == "SW").R[:, 2].sum()
    concrete = 2 * 0.36e6 * 3000 * b.materials["C"].weight
    assert down == pytest.approx(concrete + s.weight * 5400, rel=1e-3)        # between the column faces, as ETABS


def test_a_beam_cut_in_two_is_refused():
    b = simple()
    b.steel_section("W8X31_A992", "W8X31", "A992")
    b.beam("X1", (0, 0), (0, 3000), "L", "W8X31_A992", pinned=True)
    b.beam("X2", (0, 3000), (0, 6000), "L", "W8X31_A992")
    b.column("C9", (0, 6000), "L", "CR_600X600")
    b.support((0, 6000), fixed=ALL)
    assert any(status == "FAIL" and "only continue each other" in text for status, text in check_model(b))


# ---- the benchmark building ----
def test_building_design(run):
    a, design = run
    steel = design.steel
    assert len(steel.table) == 16 and not steel.failing
    b = a.building
    assert set(steel.table["UniqueName"]) == {f.name for f in b.frames.values() if b.sections[f.section].steel}
    assert not set(steel.table["UniqueName"]) & (set(design.beams["UniqueName"]) | set(design.columns["UniqueName"]))
    assert steel.demands["2FGX-1C"].bracing.top == pytest.approx([0, 2667, 5333, 8000], abs=1)
    assert steel.demands["2F-C4A"].bracing.y == pytest.approx(4000) and steel.demands["2FBX-1"].bracing.free != (False, False)
    assert steel.demands["2FGX-3"].curved == "plan" and steel.demands["2FGX-3"].torque is not None


def test_no_moment_gradient_factor_on_a_curved_beam(run):
    values = {row["UniqueName"]: row for row in run[1].steel.table.to_dict("records")}
    assert values["2FGX-3"]["Cb"] == 1.0 and values["2FGX-1C"]["Cb"] > 1.0


def test_deflection_against_the_joints_of_the_model(run):
    """2FGX-1C has a joint at each third, where the infill beams land: the model moves there by bending and shear."""
    from design.concrete.beams.deflection import COMBO_FULL

    from osd.design.members import connect
    from osd.steel.framing import Framing

    a, design = run
    f, d = a.building.frames["2FGX-1C"], design.steel.demands["2FGX-1C"]
    nodes = [n for n, _ in Framing(a).nodes[f.name]]
    c = connect(a, DesignOptions())
    down = -c.results(COMBO_FULL, "U")[0][3][nodes, 2]
    model = max(down[k] - (down[0] + (down[-1] - down[0]) * k / 3) for k in (1, 2))
    # the total is the largest along the beam, at the middle: over the thirds, and without the shear of the web
    assert 0.8 * model < d.deflection["total"] < 1.25 * model


def test_the_slab_as_a_brace(run):
    a, design = run
    held = design_members(a, DesignOptions(steel={"slab_braces_beams": True})).steel
    row = {r["UniqueName"]: r for r in held.table.to_dict("records")}
    assert row["2FBY-1"]["Strength ratio"] < 0.6 * design.steel.checks["2FBY-1"].ratio


def test_steel_only_beams_and_a_failing_member():
    a = analyze(simple("W8X18_A992", w=25.0), Settings())
    d = design_members(a, DesignOptions())
    assert "SB" in d.steel.failing and not len(d.beams[d.beams["UniqueName"] == "SB"])
    assert d.steel.checks["SB"].ratio > 1.0


def test_tables_pictures_and_plan(run, tmp_path):
    import ezdxf
    from etabs_api.workflows.framing_plans import extent

    from osd.drawings import plans, schedules
    from osd.report import facts
    from osd.steel.sheet import member_tables
    from osd.viz import geometry

    a, design = run
    b = a.building
    for name in ("2FBY-1", "RDBY-1", "2FGX-3", "2F-C4A"):
        tables = member_tables(design.steel, name, b)
        assert tables[0].title == "Section and steel" and all(len(r) == len(t.header) for t in tables for r in t.rows)
        assert all(ord(ch) < 128 for t in tables for r in t.rows for cell in r for ch in str(cell))
    assert len(geometry.section_ring(b, b.frames["2F-C4A"])) == 12
    weight = facts.steel_sizes(b)["Weight (t)"].sum()
    assert weight == pytest.approx(10.48, abs=0.05)
    assert not facts.sizes(b)["Section"].str.startswith("W").any()
    floor = plans.floor_plans(b)[0]
    plans.write_plan(b, floor, plans.plan_grids(b), extent([floor]), tmp_path / "p.dxf", 50.0)
    msp = ezdxf.readfile(tmp_path / "p.dxf").modelspace()
    assert len(msp.query('LINE[layer=="S-WF"]')) == 12 and len(msp.query('LWPOLYLINE[layer=="S-WF"]')) == 2      # 6 beams and the curved one
    assert [len(e) for e in msp.query('LWPOLYLINE[layer=="S-COLS"]')].count(12) == 2
    pages = schedules.steel_pages(design.steel, b, tmp_path, (700.0, 900.0), ["2F", "RD"])
    texts = {t.dxf.text for p in pages for t in ezdxf.readfile(p.path).modelspace().query("TEXT")}
    assert {n for p in pages for n in p.where} == set(design.steel.demands) and {"W14X90", "HSS14X6X1/2", "PINNED"} <= texts


def test_summary_and_etabs_sections(run):
    from osd.job import compare

    old = {"global": {}, "beams": {}, "columns": {}, "steel": {"SB": {"section": "W18X50_A992", "status": "Pass", "strength": 0.5, "shear": 0.1}}}
    new = {"global": {}, "beams": {}, "columns": {}, "steel": {"SB": {"section": "W18X55_A992", "status": "Pass", "strength": 0.4, "shear": 0.1}}}
    assert any("SB" in line and "W18X55_A992" in line for line in compare(old, new)) and not compare(old, old)


def test_loop_takes_the_lightest_of_each_list():
    from osd.loop.run import run_loop

    def build(sizes):
        return simple((sizes or {}).get("SB", "W18X50_A992"))

    r = run_loop(build, Settings(), DesignOptions(), None, {"steel": {"girders": ["W12X26", "W16X31", "W18X50", "W24X76"]},
                                                            "resize_for_drift": False, "irregularity_rounds": 0}, verbose=False)
    chosen = r.after["SB"]
    a = analyze(build({"SB": chosen}), Settings())
    assert not design_members(a, DesignOptions()).steel.failing
    lighter = [n for n in ("W12X26", "W16X31", "W18X50", "W24X76") if shape(n).weight < shape(chosen.split("_")[0]).weight]
    for n in lighter:
        assert design_members(analyze(build({"SB": n + "_A992"}), Settings()), DesignOptions()).steel.failing
    assert math.isfinite(r.tonnes_after["beam"])
