"""Steel: shapes, the strengths of NSCP chapter 5 against the AISC design examples, torsion, and members of a building."""
import math

import numpy as np
import pytest

from osd.steel import nscp
from osd.steel.shapes import INCH, aisc, box, i_shape, shape, split_name, tube
from osd.steel.torsion import shear_stress, warping

KIP, KSI = 4448.2216, 6.8947573
KIPIN, KIPFT = KIP * INCH, KIP * INCH * 12


# ---- shapes ----
def test_names():
    assert len(aisc()) > 1000
    assert shape("w14x90").A == pytest.approx(26.5 * INCH**2)
    assert shape("HSS10X10X1_2") is shape("HSS10X10X1/2") and shape("HSS2-1/2X2X1/4").d == pytest.approx(2.5 * INCH)
    assert shape("HSS16X0.375").name == "HSS16.000X0.375" and shape("Pipe8STD").kind == "round"
    assert shape("H_400X200X8X13").tf == 13 and not shape("BH_600X250X10X16").rolled
    assert shape("RHS_200X100X6").tf == pytest.approx(5.58) and shape("RHSS_200X100X6").tf == 6
    assert split_name("W14X90_A992", ["A992", "C04"]) == ("W14X90", "A992") and split_name("CR_600X600_C04_G60", ["A992"]) is None
    for wrong in ("W14X91", "H_400X200X8", "BH_100X100X8X60", "RHS_20X20X6", "CR_600X600"):
        with pytest.raises(ValueError):
            shape(wrong)


def test_computed_properties_match_the_aisc_tables():
    for name in ("HSS10X10X1/2", "HSS12X4X1/4", "HSS6X4X3/8"):
        s = shape(name)
        mine = box(name, s.d, s.bf, s.tf, s.tf)
        for k in ("A", "Ix", "Iy", "Zx", "Zy", "Sx", "J", "h", "b"):
            assert getattr(mine, k) == pytest.approx(getattr(s, k), rel=0.012), (name, k)
    s = shape("HSS10.000X0.500")
    mine = tube(s.name, s.d, s.tf, s.tf)
    assert [mine.A, mine.Ix, mine.Zx, mine.J] == pytest.approx([s.A, s.Ix, s.Zx, s.J], rel=0.01)
    s = shape("W24X55")                              # without its fillets a rolled shape is a little weaker
    mine = i_shape(s.name, s.d, s.bf, s.tw, s.tf, True)
    for k in ("A", "Ix", "Iy", "Zx", "Zy", "Cw"):
        assert 0.96 * getattr(s, k) < getattr(mine, k) < 1.005 * getattr(s, k), k


# ---- AISC design examples (13th Ed.): E is 29 000 ksi there and 200 000 MPa here, the strengths of tables have three figures ----
def _in(name, *inches):
    return i_shape(name, *(INCH * v for v in inches), rolled=False)


COLUMNS = [("E.2 slender web", _in("BH", 17.0, 8.0, 0.25, 1.0), 50, 180, 180, 505),
           ("E.3 slender flanges", _in("BH", 8.0, 10.5, 0.25, 0.375), 50, 180, 180, 312),
           ("E.9 HSS", shape("HSS12X10X1/2"), 46, 192, 192, 673),
           ("E.10 HSS slender", shape("HSS12X8X3/16"), 46, 288, 288, 142)]


@pytest.mark.parametrize("name, s, Fy, Lx, Ly, wanted", COLUMNS, ids=[c[0] for c in COLUMNS])
def test_compression_examples(name, s, Fy, Lx, Ly, wanted):
    got = nscp.compression(s, Fy * KSI, Lx * INCH, Ly * INCH)
    assert got.value / KIP == pytest.approx(wanted, rel=0.01)


BEAMS = [("F.3b noncompact flange", "W21X48", 50, 398), ("F.7b HSS noncompact", "HSS10X6X3/16", 46, 57.0),
         ("F.8b HSS slender", "HSS8X8X3/16", 46, 42.5), ("W24X55 braced", "W24X55", 50, 503)]


@pytest.mark.parametrize("name, s, Fy, wanted", BEAMS, ids=[c[0] for c in BEAMS])
def test_flexure_examples(name, s, Fy, wanted):
    assert nscp.flexure(shape(s), Fy * KSI).value / KIPFT == pytest.approx(wanted, rel=0.01)


def test_lateral_torsional_buckling():
    s, Fy = shape("W18X50"), 50 * KSI                       # AISC Manual Table 3-2: Lp 5.83 ft, Lr 16.9 ft, phi Mp 379, phi Mr 233
    Lp, Lr = nscp.lateral_limits(s, Fy)
    assert Lp / INCH / 12 == pytest.approx(5.83, rel=0.005) and Lr / INCH / 12 == pytest.approx(16.9, rel=0.01)
    assert nscp.flexure(s, Fy, Lp).value / KIPFT == pytest.approx(379, rel=0.005)
    assert nscp.flexure(s, Fy, Lr).value / KIPFT == pytest.approx(233, rel=0.005)
    got = nscp.flexure(s, Fy, 11.7 * 12 * INCH, 1.01)       # Example F.1-2b: 305 kip-ft
    assert got.value / KIPFT == pytest.approx(305, rel=0.01) and got.state.startswith("lateral")
    got = nscp.flexure(s, Fy, 17.5 * 12 * INCH, 1.30)       # Example F.1-3b, beyond Lr: 288 kip-ft
    assert got.value / KIPFT == pytest.approx(288, rel=0.015)
    assert nscp.flexure(s, Fy, 17.5 * 12 * INCH, 3.0).value == pytest.approx(0.9 * Fy * s.Zx)      # never more than Mp


def test_webs_that_are_not_compact():
    Fy, tf = 345.0, 20.0
    values = [nscp.flexure(i_shape("BH", h + 2 * tf, 300, 8, tf, False), Fy).value / (h + 2 * tf) for h in range(600, 1800, 20)]
    kinds = [nscp.flexural_elements(i_shape("BH", h + 2 * tf, 300, 8, tf, False), Fy)[1].kind for h in range(600, 1800, 20)]
    assert {"compact", "noncompact", "slender"} == set(kinds)
    steps = np.diff(values) / np.array(values[:-1])
    assert abs(steps).max() < 0.03                           # no jump where one section of the code hands over to the next


def test_minor_axis_tube_and_shear():
    assert nscp.minor_flexure(shape("W12X58"), 50 * KSI).value / KIPFT == pytest.approx(122, rel=0.01)              # F.5
    pipe = tube("PIPE8XS", 8.63 * INCH, 0.465 * INCH, 0.465 * INCH)
    assert nscp.flexure(pipe, 35 * KSI).value / KIPFT == pytest.approx(81.4, rel=0.01)                              # F.9b
    # G.5 (its spec sheet) and G.6; H.5c: the HSS of the torsion example has h/t 22.8 and 61.4 kips
    assert nscp.shear(shape("HSS16X0.375"), 42 * KSI, 192 * INCH).value / KIP == pytest.approx(195, rel=0.01)
    assert nscp.shear(shape("W21X48"), 50 * KSI, minor=True).value / KIP == pytest.approx(189, rel=0.01)
    assert nscp.shear(shape("HSS6X4X1/4"), 46 * KSI).value / KIP == pytest.approx(61.4, rel=0.01)
    girder = _in("BH", 36.0, 12.0, 0.313, 1.5)                                                                      # G.8a
    assert nscp.shear(girder, 36 * KSI).value / KIP == pytest.approx(120, rel=0.01)
    s = shape("W18X50")
    assert nscp.shear(s, 50 * KSI).value == pytest.approx(0.6 * 50 * KSI * s.d * s.tw)                              # phi 1.00


def test_torsion_of_tubes():
    s = shape("HSS5X0.25")
    assert nscp.torsion(s, 42 * KSI, 168 * INCH).value / KIPIN == pytest.approx(180, rel=0.01)                      # H.5b
    assert nscp.interaction(0.3, 0.45, 0.18) == pytest.approx(0.3 + 8 / 9 * 0.63)
    assert nscp.interaction(0.1, 0.45, 0.18) == pytest.approx(0.05 + 0.63)


def test_amplifier():
    s = shape("W14X90")
    Pe = math.pi**2 * nscp.E * s.Ix / 4000**2
    assert nscp.amplifier(s, 0.2 * Pe, 4000, 1.0) == pytest.approx(1.25)
    assert nscp.amplifier(s, 0.2 * Pe, 4000, 0.6) == 1.0 and nscp.amplifier(s, -1e5, 4000, 1.0) == 1.0
    assert nscp.amplifier(s, 1.1 * Pe, 4000, 1.0) == math.inf


def test_w_shape_torsion_example():
    """Design Guide 9, Example 5.1: W10X49, 15 ft, 15 kips at midspan 6 in. off the web. Closed form of its case 3."""
    s, L, e = shape("W10X49"), 180 * INCH, 6 * INCH
    P = 15 * KIP
    half = np.linspace(0, L / 2, 9)
    x = np.concatenate([half, L / 2 + half])
    T = np.concatenate([np.full(9, P * e / 2), np.full(9, -P * e / 2)])
    w = warping(s, x, (False, False))
    a = math.sqrt(nscp.E * s.Cw / (nscp.G * s.J))
    normal = P * e / (2 * nscp.G * s.J * a) * math.tanh(L / (2 * a)) * nscp.E * s.Wno
    got = w.normal @ T
    assert abs(got[8]) == pytest.approx(normal, rel=1e-3) and abs(got[9]) == pytest.approx(normal, rel=1e-3)
    assert normal / KSI == pytest.approx(28.0, rel=0.02)
    assert got[0] == pytest.approx(0, abs=1e-6 * normal)
    end = P * e / (2 * nscp.G * s.J) * (1 - 1 / math.cosh(L / (2 * a)))                   # twist per length at the support
    assert abs((w.pure_flange @ T)[0]) == pytest.approx(nscp.G * s.tf * end, rel=1e-3)
    assert abs((w.pure_flange @ T)[0]) / KSI == pytest.approx(10.2, rel=0.03)
    assert (w.pure_flange @ T)[8] == pytest.approx(0, abs=1e-3)
    held = warping(s, x, (True, True))
    assert abs((held.normal @ T)[0]) == pytest.approx(P * e / 2 * a * math.tanh(L / (4 * a)) * s.Wno / s.Cw, rel=1e-3)
    web, flange = shear_stress(s)
    assert 7.5 * KIP * web / KSI == pytest.approx(2.45, rel=0.01) and 7.5 * KIP * flange / KSI == pytest.approx(0.64, rel=0.02)
