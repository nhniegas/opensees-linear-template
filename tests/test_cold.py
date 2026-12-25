"""Cold-formed C and Z purlins against the examples of the AISI Cold-Formed Steel Design Manual (2012 specification), and in a model."""
import math

import numpy as np
import pytest

from osd.analysis.run import Settings, analyze
from osd.design.members import DesignOptions, design_members
from osd.model.building import Building
from osd.steel import cold
from osd.steel.framing import Bracing
from osd.steel.members import Demand, SteelOptions, check
from osd.steel.purlins import regions, rods, with_stations
from osd.steel.shapes import shape

I, KSI, KIP = 25.4, 6.894757, 4448.2216
FY = 55 * KSI


def inches(kind, d, b, lip, t, r=0.1875, more=""):
    return shape(f"{kind}_{d * I}X{b * I}X{lip * I}X{t * I}{more}R{r * I}")


C59, C70 = inches("LC", 9, 2.5, 0.773, 0.059), inches("LC", 9, 2.5, 0.773, 0.070)
Z59 = inches("LZ", 8, 2.25, 0.91, 0.059, more="A50")


# ---- properties ----
def test_gross_properties_of_the_manual():                        # examples I-1 and I-3
    for s, A, Ix, Iy, J in ((C59, 0.881, 10.3, 0.698, 0.00102), (Z59, 0.822, 7.763, 1.076, 0.000954)):
        assert (s.A / I**2, s.Ix / I**4, s.Iy / I**4, s.J / I**4) == pytest.approx((A, Ix, Iy, J), rel=0.005)
    assert (C59.x - C59.tf / 2) / I == pytest.approx(0.612, rel=0.002) and C59.xo / I == pytest.approx(1.660, rel=0.01)
    assert Z59.Ixy / I**4 == pytest.approx(2.082, rel=0.001) and max(Z59.xo, Z59.yo) < 1e-6
    assert cold.least_radius(Z59) / I == pytest.approx(0.765, rel=0.002)
    # the warping constant of the manual is that of square corners
    assert shape(f"LC_{9 * I}X{2.5 * I}X{.773 * I}X{.059 * I}R0").Cw / I**6 == pytest.approx(11.9, rel=0.01)
    assert C59.Cw / I**6 < 11.9 and Z59.Cw / I**6 == pytest.approx(12.6, rel=0.02)


def test_a_section_of_the_japanese_tables():                      # JIS G 3350, C-150x65x20x2.3
    s = shape("LC_150X65X20X2.3")
    assert (s.A, s.Ix / 1e4, s.Iy / 1e4, s.Sx / 1e3, s.Sy / 1e3, s.x) == pytest.approx((701.2, 248, 41.1, 33.0, 9.37, 21.2), rel=0.005)


def test_names_and_outline():
    assert shape("LZ_200X65X20X2").kind == "LZ" and shape("lc_150x50x20x2A60R5").turn == 60 and shape("LC_150X50X20X2").R == 2
    for name in ("LC_150X50X20", "LC_150X4X20X2", "LC_60X50X40X2", "LC_150X50X20X2A20", "CH_200X75X9X12R5"):
        with pytest.raises(ValueError):
            shape(name)
    for s in (C59, Z59, shape("LC_200X75X20X3.2")):
        o = s.outline
        area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(o, o[1:] + o[:1]))) / 2
        assert area == pytest.approx(s.A, rel=0.003) and max(u for u, _ in o) == pytest.approx(s.d / 2)


# ---- effective sections ----
def test_effective_sections_of_the_manual():                      # examples I-8 and I-10
    for s, y, inertia, S in ((C59, 4.859, 9.18, 1.89), (Z59, 4.119, 7.394, 1.80)):
        e = cold.effective(s, FY)
        assert (e.y / I, e.I / I**4, e.S / I**3) == pytest.approx((y, inertia, S), rel=0.004)
    assert cold.squeezed(C59, 37.25 * KSI)[0] / I**2 == pytest.approx(0.515, rel=0.003)
    assert cold.squeezed(Z59, 25.9 * KSI)[0] / I**2 == pytest.approx(0.578, rel=0.003)
    e = cold.effective(C59, 20.0)                                 # nothing buckles at a low stress
    assert e.S == pytest.approx(C59.Sx, rel=1e-3) and cold.squeezed(C59, 1.0)[1] == pytest.approx(C59.Sy, rel=1e-3)


# ---- strengths ----
def test_distortional_buckling_of_the_manual():                   # Table II-7
    q = cold.distortion(C59)
    assert (q.L / I, q.kfe / KIP, q.kfg / I**2, q.kwe / KIP, q.kwg / I**2, q.Fd / KSI) == pytest.approx(
        (25.8, 0.221, 0.00863, 0.209, 0.00181, 41.2), rel=0.005)
    assert cold.flexure(C59, FY).states[1][2] / cold.PHI_B / KIP / I == pytest.approx(88.2, rel=0.005)
    assert cold.distortion(C59, True, 0.3 * KIP).Fd > 1.5 * q.Fd


def test_shear_and_web_crippling_of_the_manual():                 # example II-1
    assert cold.shear(C59, FY).value / cold.PHI_V / KIP == pytest.approx(3.44, rel=0.005)
    assert cold.shear(C70, FY).value / cold.PHI_V / KIP == pytest.approx(5.76, rel=0.005)
    for s, end, phi, Pn in ((C70, True, 0.85, 2.56), (C70, False, 0.90, 4.24), (C59, False, 0.90, 2.96)):
        strength, outside = cold.crippling(s, FY, 5 * I, end)
        assert strength.value / phi / KIP == pytest.approx(Pn, rel=0.004) and not outside
    assert cold.crippling(C59, FY, 10.0, True)[1]


def test_lateral_buckling():
    L = 56.3 * I                                                  # example II-1: 72.8, 82.4 and 194 ksi with Cb = 1.67
    assert cold.euler(L, C59.ry) / KSI == pytest.approx(72.8, rel=0.01)
    assert cold.twist(C59, L) / KSI == pytest.approx(82.4, rel=0.07)                 # its warping constant is that of square corners
    assert 1.67 * cold.lateral(C59, L) / KSI == pytest.approx(194, rel=0.04)
    assert float(cold.critical(2.78 * 248, 248)) == 248 and float(cold.critical(100, 248)) == 100
    assert float(cold.critical(300, 248)) == pytest.approx(10 / 9 * 248 * (1 - 2480 / 10800))
    s = shape("LC_150X65X20X2.3")
    Fe = cold.lateral(s, 4000.0)
    assert float(cold.buckled(s, 248, Fe)) == pytest.approx(0.9 * float(cold.critical(Fe, 248)) * cold.effective(s, float(cold.critical(Fe, 248))).S, rel=0.003)


def test_compression_by_hand():
    s, Fy = shape("LC_150X65X20X2.3"), 248.0
    fx, fy, ft = cold.euler(6000, s.rx), cold.euler(3000, s.ry), cold.twist(s, 3000)
    beta = 1 - s.xo**2 / s.ro2
    Fe = min(fy, (fx + ft - math.sqrt((fx + ft)**2 - 4 * beta * fx * ft)) / (2 * beta))
    Fn = 0.658**(Fy / Fe) * Fy if Fy / Fe <= 2.25 else 0.877 * Fe
    q = cold.compression(s, Fy, 6000, 3000)
    assert q.value == pytest.approx(0.85 * cold.squeezed(s, Fn)[0] * Fn, rel=1e-3)
    screwed = shape("LC_150X50X20X2.0")
    q = cold.compression(screwed, 345, 6000, 6000, screwed=6000)
    assert any("screwed" in n for n, *_ in q.states) and q.value > cold.compression(screwed, 345, 6000, 6000).value
    assert cold.compression(s, 345, 6000, 6000, screwed=6000).notes["outside"]                    # d/b 2.31


def test_uplift_factors():
    assert cold.uplift(shape("LC_150X50X20X2.3"), 248, 6000, False).R == 0.70
    assert cold.uplift(shape("LZ_200X65X20X2.3"), 248, 6000, False).R == 0.65
    assert cold.uplift(shape("LC_250X75X20X2.3"), 248, 6000, False).R == 0.40 and cold.uplift(shape("LZ_250X75X20X2.3"), 248, 6000, False).R == 0.50
    assert cold.uplift(shape("LC_200X65X20X2.3"), 248, 6000, True, 300).R == 0.60 and cold.uplift(shape("LZ_200X65X20X2.3"), 248, 6000, True, 300, 100).R == pytest.approx(0.672)
    assert not cold.uplift(shape("LC_200X65X20X2.3"), 248, 6000, True, 200).R                     # laps under 1.5d
    assert "d/b" in cold.uplift(shape("LC_150X65X20X2.3"), 248, 6000, False).outside[0]


# ---- the check ----
STEEL = type("S", (), {"name": "G", "fy": FY, "fu": 65 * KSI})()


def lapped_span():
    """The interior span of example II-1 under 1.2D + 1.6Lr: 25 ft, 162 plf, 12.0 and 7.16 kip-ft at its ends."""
    L, w, FT = 300 * I, 0.162 * KIP / (12 * I), KIP * 12 * I
    x = np.linspace(0, L, 41)
    V = w * L / 2 + (12.0 - 7.16) * FT / L                        # upwards at the start
    M = -12.0 * FT + V * x - w * x**2 / 2
    F = np.zeros((1, len(x), 6))
    F[0, :, 1], F[0, :, 5] = -(V - w * x), M
    return Demand("P", "beam", "R", "S", L, x, F, np.array([False]), ["1.2D + 1.6Lr"], Bracing(L, L, [0.0, L], [0.0, L]), (False, False),
                  reach=np.abs(F[..., 5]), torque=(F[..., 3], F[..., 3]))


def test_the_lapped_purlin_of_the_manual():
    d, lap = lapped_span(), 33 * I                                 # 2.75 ft
    c = check(d, C59, STEEL, SteelOptions(purlins={"sheathing": "through_fastened", "lap": lap, "bearing": 5 * I}))
    Mo, Vn, Pn = 8.66, 3.44, 2.96                                 # kip-ft, kips; phi of yielding is 0.95 in NSCP, 0.90 in the manual
    assert c.ratios["Bending with shear"][0] == pytest.approx(math.hypot(6.51 / (0.95 * Mo), 1.77 / (0.95 * Vn)), rel=0.01)
    assert c.ratios["Bending with shear"][2] == pytest.approx(lap)
    assert c.ratios["Bending with web crippling"][0] == pytest.approx((0.91 * 2.22 / Pn + 12.0 / (2 * Mo)) / (1.33 * 0.9), rel=0.01)
    assert c.ratios["Web crippling"][0] == pytest.approx(2.22 / (0.9 * Pn), rel=0.01)
    # the lower flange is free from the end of the lap to the point without moment, 7.44 ft from the support
    k, i, j, long = regions(with_stations(d, [lap, d.length - lap]), [0.0, d.length], lap)[0]
    assert (k, i) == (0, 0) and long == pytest.approx((7.44 - 2.75) * 12 * I, rel=0.03)


def test_sag_rods():
    assert rods(0) == 1 and rods(1) == 0.25 and rods(2) == pytest.approx(0.0889, abs=1e-4) and rods(3) < rods(2)


def roof(section="LC_150X50X20X2.3_G", angle=0.0, continuous=False, **steel):
    """Purlins of 6 m over three concrete beams."""
    b = Building("roof")
    b.set_stories(0, [("RF", 4000.0)])
    b.concrete("C", 28.0)
    b.steel("G", 248, 400)
    b.section("CR", "C", 400, 400)
    b.section("GX", "C", 400, 300)
    for n, kind in (("D", "Dead"), ("LR", "Roof Live"), ("WUP", "Wind")):
        b.pattern(n, kind)
    for y in (0, 6000, 12000):
        for x in (0, 3000):
            b.column(f"C{x}{y}", (x, y), "RF", "CR")
            b.support((x, y), fixed="UX UY UZ RX RY RZ")
        b.beam(f"GX{y}", (0, y), (3000, y), "RF", "GX")
    names = ["P"] if continuous else ["P1", "P2"]
    for k, n in enumerate(names):
        b.beam(n, (1500, 6000 * k), (1500, 12000 if continuous else 6000 * k + 6000), "RF", section, pinned=True, angle=angle)
        for pattern, w in (("D", 0.2), ("LR", 0.4), ("WUP", -0.7)):
            b.line_load(n, pattern, w)
    return analyze(b, Settings()), DesignOptions(steel=steel or None)


def test_a_purlin_in_a_model():
    s = shape("LC_150X50X20X2.3")
    free, held = (design_members(*roof(**({} if k == "none" else {"purlins": {"sheathing": k}}))).steel for k in ("none", "through_fastened"))
    a, b = free.checks["P1"], held.checks["P1"]
    F = held.demands["P1"].forces[..., 5]
    down, up = F.max(), -F.min()
    assert a.values["how"].startswith("lateral") and a.values["Lb"] == 6000 and any("554.3.2" in n for n in a.notes)
    e = cold.effective(s, 248.0)
    plain = cold.flexure(s, 248.0).value
    assert b.ratio >= max(down / plain, up / (0.9 * 0.7 * e.S * 248)) - 1e-6
    assert b.ratios["Axial and bending"][0] == pytest.approx(max(down / plain, up / (0.9 * 0.7 * e.S * 248)), rel=0.02) and a.ratio > 2 * b.ratio
    assert held.table.loc[held.table.UniqueName == "P1", "Seismic check"].item() == ""
    wide = design_members(*roof("LC_150X65X20X2.3_G", purlins={"sheathing": "through_fastened"})).steel.checks["P1"]
    assert any("outside NSCP 554.6.1.1" in n for n in wide.notes)
    known = design_members(*roof("LC_150X65X20X2.3_G", purlins={"sheathing": "through_fastened"}, members={"P*": {"Lb": 2000}})).steel.checks["P1"]
    assert known.ratios["Axial and bending"][0] < wide.ratios["Axial and bending"][0]


def test_purlin_on_a_slope_with_sag_rods():
    d = design_members(*roof(angle=10.0, purlins={"sheathing": "through_fastened"}, members={"P2": {"sag_rods": 1}})).steel
    one, two = d.checks["P1"].values["forces"], d.checks["P2"].values["forces"]
    assert abs(one[4]) == pytest.approx(math.tan(math.radians(10)) * abs(one[5]), rel=0.02) and abs(two[4]) == pytest.approx(abs(one[4]) / 4, rel=0.02)


def test_a_purlin_over_an_inner_support():
    from osd.steel.sheet import member_tables

    a, o = roof(continuous=True, purlins={"sheathing": "through_fastened", "lap": 300, "bearing": 75})
    d = design_members(a, o).steel
    c = d.checks["P"]
    assert c.values["supports"] == [6000.0] and c.values["uplift"].R == 0.60
    assert c.values["deflection"]["span"] == pytest.approx(6000, abs=1.0)                # not the two spans together
    assert [r[1] for r in c.values["crippling"]["rows"]] == ["end", "inner, lapped", "end"]
    end, inner = (c.values["crippling"]["rows"][k][2] for k in (0, 1))
    assert inner / end == pytest.approx(1.25 / 2 / 0.375, rel=0.03)                     # two equal spans, two webs over the support
    text = str([t.rows for t in member_tables(d, "P", a.building)])
    assert "R = 0.60" in text and "554.6.1.1" in text and "inner, lapped" in text


def test_wrong_values_are_refused():
    for given in ({"purlins": {"sheeting": 1}}, {"purlins": {"sheathing": "glued"}}, {"purlins": {"lap": -1}}, {"members": {"P": {"sag_rods": 1.5}}}):
        with pytest.raises(ValueError):
            SteelOptions.read(given)
    assert SteelOptions.read({"purlins": {"sag_rods": 2}, "members": {"P1": {"sag_rods": 1}}}).purlin("P1")["sag_rods"] == 1
    c = check(lapped_span(), shape("LC_300X50X20X1.2"), STEEL, SteelOptions())
    assert any(p.startswith("FLAT WIDTHS") for p in c.problems)


def test_solid_of_a_cold_formed_member():
    from osd.viz.geometry import _cap

    n = len(C59.outline)
    o, cap = np.array(C59.outline), _cap(n, "LC")
    p, q, r = (o[cap[:, k]] for k in range(3))
    area = np.abs((q - p)[:, 0] * (r - p)[:, 1] - (q - p)[:, 1] * (r - p)[:, 0]).sum() / 2
    assert area == pytest.approx(C59.A, rel=0.003)


def test_open_items_and_sheet_notes_of_purlins():
    from osd.drawings.draw import _purlin_notes
    from osd.job import Job

    job = Job()
    keys = {f"design.yaml {k}" for k in ("sheathing", "sag_rods", "lap", "bearing")}
    a, o = roof(purlins={"sheathing": "through_fastened", "sag_rods": 1})
    job._named(a.building)
    assert keys <= {h["covers"] for h in job.unconfirmed()}
    job.has_cold = False
    assert not keys & {h["covers"] for h in job.unconfirmed()} and any("live_limit" in h["covers"] for h in job.unconfirmed())
    notes = _purlin_notes(design_members(a, o).steel, a.building, ["RF"])
    assert len(notes) == 2 and "1 SAG ROD IN EACH SPAN" in notes[1] and notes[1].startswith("P1, P2")


def test_a_load_that_etabs_leaves_out_is_reported():
    import pandas as pd

    from osd.etabs.compare import global_report

    a, _ = roof()
    base = pd.DataFrame([{"OutputCase": c.name, "StepNumber": None, "FX": 0.0, "FY": 0.0,
                          "FZ": 0.0 if c.name == "WUP" else float(c.R.sum(axis=0)[2])} for c in a.cases])
    t = global_report(a, {"Base Reactions": base}).set_index("result")["%"]
    assert t["D FZ, kN"] < 1e-6 and t["WUP FZ, kN"] > 100
