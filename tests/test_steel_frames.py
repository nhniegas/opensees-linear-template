"""Steel moment frames and braced frames: the rules of NSCP Part 2A by hand, stability, braces in the model, loop, drawings."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare_reference import load_model  # noqa: E402

from osd.analysis.run import Settings, analyze  # noqa: E402
from osd.design.members import DesignOptions, design_members  # noqa: E402
from osd.loads.lateral import Seismic  # noqa: E402
from osd.model.building import Building, Steel  # noqa: E402
from osd.model.check import check_model  # noqa: E402
from osd.model.mesh import build_mesh  # noqa: E402
from osd.steel import nscp  # noqa: E402
from osd.steel.members import SteelOptions, system_findings  # noqa: E402
from osd.steel.seismic import expected, hinge_forces, plastic_spacing, seismic_limits, systems  # noqa: E402
from osd.steel.shapes import shape  # noqa: E402

E = 200000.0
FRAMES = {"moment_frames": "SMRF", "braced_frames": "SCBF"}


@pytest.fixture(scope="module")
def analysis():
    module = load_model(BENCH / "steel2")
    return analyze(module.build(), module.settings())


@pytest.fixture(scope="module")
def design(analysis):
    return design_members(analysis, DesignOptions(system="SB3", steel=FRAMES))


def bay(section="HSS6X6X1/2_A500", twice=True, beam=True, **how):
    """One bay of 6 x 4 m with crossed braces between pinned columns."""
    b = Building("bay")
    b.set_stories(0, [("L", 4000.0)])
    b.steel("A992", 345, 450)
    b.steel("A500", 317, 400)
    b.pattern("D", "Dead")
    b.mass_source = {"D": 1}
    for x in (0, 6000):
        for y in (0, 5000):
            b.column(f"C{x // 6000}{y // 5000}", (x, y), "L", "W14X90_A992")
            b.support((x, y), fixed="UX UY UZ RZ")
    for y in (0, 5000):
        if beam:
            b.beam(f"BX{y // 5000}", (0, y), (6000, y), "L", "W18X50_A992", pinned=True)
        b.brace(f"X{y // 5000}", (0, y), (6000, y), "L", section, **how)
        if twice:
            b.brace(f"Z{y // 5000}", (6000, y), (0, y), "L", section, **how)
    for x in (0, 6000):
        b.beam(f"BY{x // 6000}", (x, 0), (x, 5000), "L", "W18X50_A992")
        b.line_load(f"BY{x // 6000}", "D", 40.0)
    b.rigid_diaphragm("L")
    return b


SEISMIC = Settings(seismic=Seismic(ca=0.44, cv=0.768, r=6.0), spectra={}, modes=3)


# ---- the rules, by hand ----
def test_expected_strength_of_table_519_1():
    assert expected(Steel("A992", 345, 450), shape("W18X50")) == (1.1, 1.1)
    assert expected(Steel("A36", 248, 400), shape("W18X50")) == (1.5, 1.2)
    assert expected(Steel("A36", 248, 400), shape("BH_600X250X10X16")) == (1.3, 1.2)          # plates
    assert expected(Steel("A500", 317, 400), shape("HSS6X6X1/2")) == (1.4, 1.3)
    assert expected(Steel("X70", 485, 570, ry=1.2, rt=1.1), shape("HSS6X6X1/2")) == (1.2, 1.1)
    with pytest.raises(ValueError, match="519-1"):
        expected(Steel("X70", 485, 570), shape("HSS6X6X1/2"))


def test_limits_of_table_521_1():
    root = math.sqrt(E / 345)
    s = shape("W14X90")
    beam, column = seismic_limits(s, 345, "beam"), seismic_limits(s, 345, "column", 0.10)
    assert [q[2] for q in beam] == pytest.approx([0.30 * root, 2.45 * root])
    assert beam[0][1] == pytest.approx(s.bf / 2 / s.tf)
    assert column[1][2] == pytest.approx(3.14 * root * (1 - 0.154))
    assert seismic_limits(s, 345, "column", 0.3)[1][2] == pytest.approx(1.12 * root * 2.03)
    assert seismic_limits(s, 345, "column", 1.2)[1][2] == pytest.approx(1.49 * root)
    assert seismic_limits(s, 345, "column", 0.1, relaxed=True)[0][2] == pytest.approx(0.38 * root)
    assert seismic_limits(shape("HSS6X6X1/2"), 317, "brace")[0][2] == pytest.approx(0.64 * math.sqrt(E / 317))
    assert seismic_limits(shape("HSS16X0.375"), 317, "brace")[0][2] == pytest.approx(0.044 * E / 317)


def test_plastic_spacing_and_hinge():
    s = shape("W21X73")
    assert plastic_spacing(s, 345) == pytest.approx(0.12 * E / 345 * s.ry)
    assert plastic_spacing(shape("HSS6X6X1/2"), 317) == math.inf
    q = hinge_forces(s, 345, 1.1, {"both": True, "Lh": 7000.0, "gravity": 50e3})
    assert q["Mpr"] == pytest.approx(1.1 * 1.1 * 345 * s.Zx) and q["V"] == pytest.approx(2 * q["Mpr"] / 7000 + 50e3)


def test_which_frames_a_system_has():
    assert systems("SC1") == ("SMRF", "") and systems("SB4") == ("", "OCBF") and systems("SD12") == ("OMRF", "SCBF")
    assert systems("C1") == ("", "") and systems("C1", "SMRF", "none") == ("SMRF", "")
    with pytest.raises(ValueError):
        systems("C1", "IMRF")
    for wrong in ({"stability": "plain"}, {"omega0": 0.5}, {"hinge": 3}):
        with pytest.raises(ValueError):
            SteelOptions.read(wrong)


def test_patterns_of_names_for_unbraced_lengths():
    o = SteelOptions.read({"members": {"2FGX-*": {"Lb": 2000, "Cb": 1.0}, "2FGX-1A": {"Lb": 1500}}})
    assert o.given("2FGX-1A") == {"Lb": 1500, "Cb": 1.0} and o.given("2FGX-3C")["Lb"] == 2000 and o.given("3FGX-1A") == {}


# ---- braces in the model ----
def test_crossed_braces_are_joined_where_they_cross():
    mesh = build_mesh(bay())
    assert len(mesh.pieces["X0"]) == 2 and len(mesh.pieces["Z0"]) == 2
    middle = {mesh.elements[mesh.pieces[n][0]].nj for n in ("X0", "Z0")}
    assert len(middle) == 1 and mesh.xyz[middle.pop()] == pytest.approx([3000, 0, 2000])
    assert len(build_mesh(bay(joined=False)).pieces["X0"]) == 1
    with pytest.raises(ValueError, match="up and across"):
        b = bay()
        b.brace("V", (0, 0), (0, 0), "L", "HSS6X6X1/2_A500")


def test_braces_carry_the_story_shear():
    """The columns are pinned at the foot and the beams at both ends: all the shear along X goes to the four braces."""
    a = analyze(bay(), SEISMIC)
    case = "EQXPE"
    V = a.statics[case].base_shear
    cos = 6000 / math.hypot(6000, 4000)
    k = {n: int(np.searchsorted(a.station_index, a.mesh.pieces[n][0])) for n in ("X0", "Z0", "X1", "Z1")}
    force = {n: float(a.case(case).F[i, 0]) for n, i in k.items()}
    assert sum(abs(p) for p in force.values()) * cos == pytest.approx(V, rel=0.02)
    assert force["X0"] == pytest.approx(-force["Z0"], rel=0.02) and force["X0"] > 0        # it leans with the push: tension


def test_a_loose_brace_is_refused_by_the_check():
    b = bay()
    b.brace("W", (1500, 2000), (3000, 2000), "L", "HSS6X6X1/2_A500")
    assert any(state == "FAIL" and "W meets nothing" in text for state, text in check_model(b))
    assert not any("meets nothing" in text for _, text in check_model(bay()))


# ---- the frames of steel2 ----
def test_strong_column_weak_beam_by_hand(analysis, design):
    t = design.steel.joints
    row = t[(t["Column"] == "3F-C1C") & (t["Beams along"] == "X")].iloc[0]          # one beam, two columns of W14X211
    s, c = shape("W21X73"), shape("W14X211")
    face = c.d / 2
    d = design.steel.demands["3FGX-3A"]
    q = d.role.hinge
    assert q["Lh"] == pytest.approx(8000 - face - shape("W14X211").d / 2 - s.d, rel=1e-6)
    Mpr = 1.1 * 1.1 * 345 * s.Zx
    V = 2 * Mpr / q["Lh"] + q["gravity"]
    assert row["Sum Mpb (kN-m)"] == pytest.approx((Mpr + V * (s.d / 2 + face)) / 1e6, rel=1e-3)
    push = [design.steel.demands[n].role.plain_push for n in ("3F-C1C", "4F-C1C")]
    top = shape("W14X145")
    capacity = c.Zx * (345 - push[0] / c.A) + top.Zx * (345 - push[1] / top.A)
    assert row["Sum Mpc (kN-m)"] == pytest.approx(capacity / 1e6, rel=1e-3) and row["Column status"] == "OK"
    roof = t[t["Column"] == "RD-C1C"].iloc[0]
    assert roof["Column status"] == "not required"                                  # 522.6, the top story


def test_beam_at_its_braces_by_hand(design):
    """RyFyAg in one brace and 0.3Pn in the other: the braces above and below the beam both load it."""
    d, c = design.steel.demands["2FGY-A1"], design.steel.checks["2FGY-A1"]
    v = c.values["seismic"]["chevron"]

    def brace(name):
        q, own = design.steel.demands[name], shape(design.steel.demands[name].section.split("_")[0])
        return 1.4 * 317 * own.A, 0.3 * nscp.compression(own, 317, q.length, q.length).value / 0.9
    low, high = brace("2F-BRA1"), brace("3F-BRA1")
    down = low[0] - low[1], high[0] - high[1]
    expect = down[0] * 4200 / math.hypot(3500, 4200) - down[1] * 3600 / math.hypot(3500, 3600)       # those above pull it up
    assert abs(v["Q"]) == pytest.approx(abs(expect), rel=0.01)
    assert v["M"] >= abs(expect) * d.length / 4 * 0.98 and "Beam at the braces" in c.ratios


def test_brace_rules(design):
    c = design.steel.checks["4F-BRA1"]
    s = shape("HSS6X6X1/2")
    assert c.ratios["Brace slenderness"][0] == pytest.approx(math.hypot(7000, 3600) / s.rx / (4 * math.sqrt(E / 317)), rel=1e-3)
    assert "Brace compression with overstrength" in design.steel.checks["RD-BRA1"].ratios       # one diagonal: 100 % in tension
    assert "Brace compression with overstrength" not in c.ratios
    t = design.steel.connections.set_index("Member")
    assert t.loc["4F-BRA1", "Tension (kN)"] == pytest.approx(1.4 * 317 * s.A / 1e3, abs=0.1)


def test_beams_of_a_special_frame_need_braces(design):
    s = shape("W21X73")
    name = "2FGX-1A"
    assert design.steel.checks[name].ratios["Beam bracing"][0] == pytest.approx(8000 / (0.06 * s.ry * E / 345), rel=1e-3)
    assert any("NSCP 522.8" in p for p in design.steel.checks[name].problems)


def test_amplified_forces_are_omega_times_the_earthquake(analysis):
    plain = design_members(analysis, DesignOptions(system="SB3", steel={**FRAMES, "omega0": 1.0})).steel
    twice = design_members(analysis, DesignOptions(system="SB3", steel={**FRAMES, "omega0": 2.0})).steel
    more = design_members(analysis, DesignOptions(system="SB3", steel={**FRAMES, "omega0": 3.0})).steel
    push = [q.demands["2F-BRA1"].role.push for q in (plain, twice, more)]
    assert push[2] - push[1] == pytest.approx(push[1] - push[0], rel=1e-6) and push[1] > push[0]


def test_systems_that_zone_4_does_not_permit(analysis):
    assert any("not permitted" in p for p in system_findings(analysis, "SB4", ("", "OCBF"))[0])
    assert any("not permitted" in p for p in system_findings(analysis, "SC3", ("OMRF", ""))[0])
    problems, notes = system_findings(analysis, "SB3", ("", "SCBF"))
    assert not problems and not notes
    assert any("R = 6" in n for n in system_findings(analysis, "SC1", ("SMRF", ""))[1])


# ---- stability ----
def test_notional_loads(analysis):
    q = analysis.notional["SELFWEIGHT"]
    weight = analysis.case("SELFWEIGHT").R[:, 2].sum()
    assert set(q) == {"X", "Y"}
    shear = sum(abs(q["X"][int(np.searchsorted(analysis.station_index, analysis.mesh.pieces[f.name][0])), 1 if f.angle == 0 else 2])
                for f in analysis.building.frames.values() if f.kind == "column" and f.story == "2F")
    assert shear == pytest.approx(0.002 * weight, rel=0.06)          # what stands on the ground floor is not in the frames


def test_direct_analysis_has_softer_steel(analysis, design):
    assert design.steel.stability.method == "nominal" and 1.0 < design.steel.stability.ratio < 1.1
    direct = design_members(analysis, DesignOptions(system="SB3", steel={**FRAMES, "stability": "direct"})).steel
    assert direct.stability.method == "direct" and direct.stability.notional == pytest.approx(0.003)
    name = "2FGX-1A"                                                 # gravity alone hardly changes
    assert direct.table.set_index("UniqueName").loc[name, "Mu3 (kN-m)"] == pytest.approx(
        design.steel.table.set_index("UniqueName").loc[name, "Mu3 (kN-m)"], rel=0.05)


# ---- output ----
def test_sheets_and_drawings(analysis, design, tmp_path):
    import ezdxf
    from etabs_api.workflows.framing_plans import extent

    from osd.drawings import elevations, plans, schedules
    from osd.steel.sheet import member_tables

    b, steel = analysis.building, design.steel
    titles = {t.title for t in member_tables(steel, "2FGY-A1", b)}
    assert "Beam at its braces (NSCP 526.4.1, 527.3)" in titles and any(t.startswith("Seismic rules, SCBF") for t in titles)
    assert "Moment connections" in {t.title for t in member_tables(steel, "2F-C2A", b)}
    planes = elevations.frame_planes(steel, b)
    assert [p["name"] for p in planes] == ["1", "3", "A", "D"]
    pages = elevations.elevation_pages(steel, b, tmp_path, (700.0, 900.0))
    assert {"4F-BRA1", "2FGX-1A", "2F-C1A"} <= {n for p in pages for n in p.where}
    texts = [t.dxf.text for p in schedules.steel_pages(steel, b, tmp_path, (700.0, 900.0), ["2F", "3F", "4F", "RD"])
             for t in ezdxf.readfile(p.path).modelspace().query("TEXT")]
    assert "2F STEEL BRACE SCHEDULE" in texts and "2F SEISMIC CONNECTION FORCES" in texts and "BOTH ENDS" in texts
    floor = next(f for f in plans.floor_plans(b) if f.story == "4F")
    plans.write_plan(b, floor, plans.plan_grids(b), extent([floor]), tmp_path / "p.dxf", 50.0)
    marks = {t.dxf.text for t in ezdxf.readfile(tmp_path / "p.dxf").modelspace().query("TEXT")}
    assert "4F-BRA1, 4F-BRA2" in marks


def test_loop_sizes_braces_and_brings_the_drift_down():
    from osd.loop.run import run_loop

    def portal(sizes=None):
        """Two moment frames along X, too soft at the start, and crossed braces along Y."""
        sizes = sizes or {}
        b = Building("portal")
        b.set_stories(0, [("L", 5000.0)])
        b.steel("A992", 345, 450)
        b.steel("A500", 317, 400)
        b.pattern("D", "Dead")
        b.mass_source = {"D": 2.5}
        for x in (0, 7000):
            for y in (0, 6000):
                n = f"C{x // 7000}{y // 6000}"
                b.column(n, (x, y), "L", sizes.get(n, "W14X90_A992"))
                b.support((x, y), fixed="UX UY UZ RZ")
        for y in (0, 6000):
            n = f"G{y // 6000}"
            b.beam(n, (0, y), (7000, y), "L", sizes.get(n, "W18X50_A992"))
            b.line_load(n, "D", 45.0)
        for x in (0, 7000):
            k = x // 7000
            b.beam(f"B{k}", (x, 0), (x, 6000), "L", "W18X50_A992", pinned=True)
            b.brace(f"X{k}", (x, 0), (x, 6000), "L", sizes.get(f"X{k}", "HSS5X5X1/2_A500"))
            b.brace(f"Z{k}", (x, 6000), (x, 0), "L", sizes.get(f"Z{k}", "HSS5X5X1/2_A500"))
        b.rigid_diaphragm("L")
        return b
    options = DesignOptions(system="SD2", steel={**FRAMES, "members": {"G*": {"Lb": 1400}}})
    lists = {"columns": ["W14X90", "W14X132", "W14X176", "W14X211", "W14X257"], "girders": ["W18X50", "W21X73", "W24X94", "W24X131", "W27X146"],
             "braces": ["HSS5X5X1/2", "HSS6X6X1/2", "HSS7X7X5/8", "HSS8X8X5/8", "HSS10X10X5/8"]}
    r = run_loop(portal, SEISMIC, options, None, {"steel": lists, "irregularity_rounds": 0, "redundancy_system": "SD2"}, verbose=False)
    assert any(c.reason.startswith("story drift") for c in r.changes) and not r.drift_failures
    ix = [shape(r.after[n].split("_")[0]).Ix for n in ("G0", "C00")]
    assert ix[0] > shape("W18X50").Ix and ix[1] > shape("W14X90").Ix
    assert shape(r.after["X0"].split("_")[0]).weight > shape("HSS5X5X1/2").weight             # its slenderness
    assert not r.failing
