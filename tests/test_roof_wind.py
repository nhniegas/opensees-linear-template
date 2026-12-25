"""Wind on a roof: up in WUP, down in WDOWN, each one way only, beside the wind along X and Y that blows both ways."""
import pytest

from osd.analysis.run import Settings, analyze
from osd.design.members import DesignOptions, combinations, connect, strength_combinations
from osd.model.building import Building, PointLoad
from osd.model.check import check_model

LOADS = {"WX": 0.3, "WUP": -0.7, "WDOWN": 0.5}


def frame(*patterns, **loads):
    """A beam on two columns. ``WX`` pushes the top of a column, the others are on the beam."""
    b = Building("roof")
    b.set_stories(0, [("RF", 4000.0)])
    b.concrete("C", 28.0)
    b.section("CR", "C", 400, 400)
    b.section("GX", "C", 300, 400)
    for x in (0, 6000):
        b.column(f"C{x}", (x, 0), "RF", "CR")
        b.support((x, 0), fixed="UX UY UZ RX RY RZ")
    b.beam("G", (0, 0), (6000, 0), "RF", "GX")
    b.pattern("D", "Dead")
    b.line_load("G", "D", 2.0)
    for p in patterns:
        b.pattern(p, "Wind")
        w = loads.get(p, LOADS.get(p, 0.3))
        if p in ("WX", "WY") and p not in loads:
            b.point_loads.append(PointLoad((0.0, 0.0, 4000.0), p, (1000.0 * w, 0.0, 0.0, 0.0, 0.0, 0.0)))
        else:
            b.line_load("G", p, w)
    return b


def factors(b, options=None):
    a = analyze(b, Settings())
    combos = combinations(a, options or DesignOptions())
    c = connect(a, options or DesignOptions())
    return {n: c.expand(n) for n in strength_combinations(combos)}, {x.name: x for x in combos}


def test_roof_wind_keeps_its_direction():
    strength, every = factors(frame("WX", "WUP", "WDOWN"))
    wind = [f for f in strength.values() if f.get("WX")]
    assert {f["WX"] > 0 for f in wind} == {True, False}
    assert all(f.get("WUP", 0) >= 0 and f.get("WDOWN", 0) >= 0 for f in strength.values())
    assert not any(f.get("WUP") and f.get("WDOWN") for f in strength.values())
    assert all(abs(f["WX"]) == f[r] for f in wind for r in ("WUP", "WDOWN") if f.get(r))
    alone = [f for f in wind if not f.get("WUP") and not f.get("WDOWN")]
    assert len(wind) == 3 * len(alone)                                        # without the roof, with it up, with it down
    assert strength["ULS 108 0.9 DL - 1.0 WX + 1.0 WUP"] == pytest.approx({"D": 0.9, "WX": -1.0, "WUP": 1.0})
    members = {n for n, _ in every["ENVE_ULS_EQ"].combos}
    assert set(strength) == members                                           # the envelopes hold them too
    assert not any("WUP" in n for n in every if n.startswith("WDRIFT"))


def test_roof_wind_without_wind_on_walls():
    strength, _ = factors(frame("WUP"))
    lifted = {n: f for n, f in strength.items() if f.get("WUP")}
    assert set(lifted) == {"ULS 103 1.2 DL + 1.6 Lr + 0.5 WUP", "ULS 105 1.2 DL + f LL + 0.5 Lr + 1.0 WUP", "ULS 108 0.9 DL + 1.0 WUP"}
    assert all(f["WUP"] > 0 for f in lifted.values())


def test_a_model_without_roof_wind_is_as_before():
    from etabs_api.workflows.load_combinations import build_combinations

    strength, every = factors(frame("WX"))
    plain = {c.name for c in build_combinations({"D": "Dead", "WX": "Wind"}, 0.0) if not c.envelope}
    assert {n for n, c in every.items() if not c.envelope} <= plain and any(f.get("WX", 0) < 0 for f in strength.values())


def test_the_check_of_roof_wind():
    def said(b):
        return [(s, t) for s, t in check_model(b) if "WUP" in t or "WDOWN" in t or "wind" in t.lower()]

    assert not said(frame("WX", "WUP", "WDOWN")) and not said(frame("WX"))
    (state, text), = said(frame("WX", "WUP"))
    assert state == "WARN" and "207E.2.2" in text
    (state, text), = said(frame("WX", WX=-0.7))
    assert state == "WARN" and "both signs" in text
    assert [s for s, _ in said(frame("WUP", "WDOWN", WUP=0.7, WDOWN=-0.5))] == ["FAIL", "FAIL"]
    (state, text), = said(frame("WROOF"))
    assert state == "WARN" and "in no combination" in text
