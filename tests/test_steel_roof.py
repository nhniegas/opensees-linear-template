"""A steel roof alone on its supports: no columns, rafters over a ridge, purlins that hold one flange, and its plot without AutoCAD."""
import numpy as np
import pytest

from osd.analysis.run import Settings, analyze
from osd.design.members import DesignOptions, design_members
from osd.model.building import Building
from osd.model.check import check_model, check_results
from osd.results.drift import DriftOptions, check_drift, no_drift

SPAN, RISE = 14000.0, 700.0


def roof(ridge_beam=False, struts=(3500.0,), brace=False, slide=True, rigid=True, high=0.5):
    """Two rafters with a purlin at every eighth of the span, D 2, live 3 and suction 9 N/mm on them. ``high``: where the ridge is."""
    b = Building("roof")
    b.set_stories(0, [("RF", RISE)])
    b.steel("A36", 248, 400)
    for n, kind in (("D", "Dead"), ("LR", "Roof Live"), ("WUP", "Wind")):
        b.pattern(n, kind)
    b.mass_source = {"D": 1}
    top = high * SPAN

    def z(y):
        return RISE * (y / top if y <= top else (SPAN - y) / (SPAN - top))
    for k, x in enumerate((0.0, 6000.0)):
        joint = {} if rigid else {"release_j": "M3"}
        b.beam(f"RA{k}", (x, 0), (x, top), "RF", "W12X50_A36", elevation=(0, RISE), cardinal=10, **joint)
        b.beam(f"RB{k}", (x, top), (x, SPAN), "RF", "W12X50_A36", elevation=(RISE, 0), cardinal=10)
        for y in (0, SPAN):
            b.support((x, y), elevation=0, fixed="UX UY UZ RY RZ" if y == 0 or not slide else "UX UZ RY RZ")
        for n in (f"RA{k}", f"RB{k}"):
            for pattern, w in (("D", 2.0), ("LR", 3.0), ("WUP", -9.0)):
                b.line_load(n, pattern, w)
    if ridge_beam:
        b.beam("RG", (0, top), (6000, top), "RF", "W14X90_A36", elevation=RISE, cardinal=10)
        for x in (0, 6000):
            b.support((x, top), elevation=RISE, fixed="UZ")
    for q in range(1, 8):
        y = q * SPAN / 8
        b.beam(f"P{q}", (0, y), (6000, y), "RF", "LC_200X65X20X2.3_A36", elevation=z(y), pinned=True, cardinal=10)
    for y in struts:
        b.beam(f"S{y:.0f}", (0, y), (6000, y), "RF", "W8X18_A36", elevation=z(y), pinned=True, cardinal=10)
    if brace:
        b.brace("X1", (0, 0), (6000, top), "RF", "L_75X75X6_A36", bottom=0, top=RISE)
    return b


def steel(b, **options):
    a = analyze(b, Settings())
    return a, design_members(a, DesignOptions(steel=options or None))


def test_a_roof_without_columns_goes_through():
    a, d = steel(roof())
    assert not len(d.beams) and not len(d.columns) and len(d.steel.checks) == 4 + 7 + 1
    assert no_drift(a) and check_drift(a, DriftOptions(), DesignOptions()) is None
    states = [s for s, _ in check_results(a)]
    assert states == ["OK", "OK"]                                             # few modes are no fault where nothing uses them


def test_purlins_hold_the_upper_flange_only():
    _, d = steel(roof())
    held = d.steel.demands["RA0"].bracing
    assert len(held.top) == 5 and [round(p) for p in held.bottom] == [0, round(np.hypot(3500, 350)), round(np.hypot(7000, 700))]
    assert any("upper flange only" in n for n in d.steel.checks["RA0"].notes)
    fly = steel(roof(), purlins={"fly_braces": True})[1].steel
    one = steel(roof(), members={"P1": {"fly_braces": True}})[1].steel
    assert fly.demands["RA0"].bracing.bottom == fly.demands["RA0"].bracing.top
    assert len(one.demands["RA0"].bracing.bottom) == 4
    bare = steel(roof(struts=()))[1].steel
    ratio = {k: v.checks["RA0"].ratios["Axial and bending"][0] for k, v in (("fly", fly), ("struts", d.steel), ("bare", bare))}
    assert ratio["fly"] <= ratio["struts"] < ratio["bare"]                    # suction pulls the lower flange into compression
    with pytest.raises(ValueError):
        steel(roof(), purlins={"fly_braces": "yes"})


@pytest.mark.parametrize("high", [0.5, 0.4])
def test_deflection_of_a_rafter_over_its_ridge(high):
    a, d = steel(roof(high=high))
    down = -(a.case("D").U + a.case("LR").U)[:, 2]
    for n in ("RA0", "RB0"):
        q = d.steel.demands[n].deflection
        assert q["span"] == pytest.approx(SPAN) and not q["cantilever"]
        assert d.steel.demands[n].bracing.x == pytest.approx(sum(a.building.frames[g].length for g in ("RA0", "RB0")))
    most = max(d.steel.demands[n].deflection["total"] for n in ("RA0", "RB0"))
    assert most == pytest.approx(down.max(), rel=0.02)
    I33 = a.building.sections["W12X50_A36"].i33
    if high == 0.5:                                                           # 5 w L^4 / 384 EI and the weight of the purlins is not there
        assert most == pytest.approx(5 * 5.0 * SPAN**4 / (384 * 200000 * I33), rel=0.03)


def test_rafters_that_something_carries_at_the_ridge_span_by_themselves():
    for b in (roof(ridge_beam=True), roof(rigid=False, slide=False)):
        _, d = steel(b)
        q = d.steel.demands["RA0"]
        assert q.bracing.x == pytest.approx(np.hypot(SPAN / 2, RISE)) and q.deflection["span"] < 0.51 * SPAN


def test_a_roof_without_bracing_in_its_plane_is_said():
    said = [t for s, t in check_model(roof()) if s == "WARN" and "plane of the roof" in t]
    assert len(said) == 1 and "4 rafters" in said[0]
    assert not any("plane of the roof" in t for _, t in check_model(roof(brace=True)))


def test_comparison_of_a_model_without_torsion():
    import pandas as pd

    from osd.etabs.compare import FORCES, member_report

    rows = [{"case": "D", "step": 0, "frame": "B", "part": 0, "x": x, **dict.fromkeys(FORCES, 0.0), "M3": 5e7} for x in (0.0, 1000.0)]
    text = []
    member_report(pd.DataFrame(rows), pd.DataFrame(rows), print=lambda t: text.append(str(t)))
    assert any("100.00 %" in t for t in text)


def test_letters_are_drawn_with_a_pen_without_autocad(tmp_path):
    import ezdxf
    import pymupdf

    from osd.drawings import plot

    doc = ezdxf.new(setup=True)
    doc.styles.add("OFFICE", font="simplex.shx")
    doc.layers.add("T", color=2)
    page = doc.layouts.get("Layout1")
    page.add_text("RT-1", height=20, dxfattribs={"style": "OFFICE", "layer": "T", "insert": (100, 100)})
    doc.saveas(tmp_path / "a.dxf")
    plot.python_pdf(tmp_path / "a.dxf", "Layout1", tmp_path / "a.pdf")
    p = pymupdf.open(tmp_path / "a.pdf")[0]
    lines = [g for g in p.get_drawings() if g["type"] in ("s", "fs")]
    mm = 25.4 / 72
    assert lines and all(g["width"] * mm == pytest.approx(plot.PENS[2], abs=0.02) for g in lines)
    box = pymupdf.Rect()
    for g in lines:
        box |= g["rect"]
    assert box.x0 * mm == pytest.approx(100, abs=4) and (p.rect.height - box.y1) * mm == pytest.approx(100, abs=2)


def test_report_of_a_steel_roof_has_no_concrete(tmp_path):
    from docx import Document

    from osd.report import word

    a, d = steel(roof())
    path = word.write_report({"title": "Roof"}, a, d, None, None, [], tmp_path / "roof", options=DesignOptions())
    doc = Document(path)
    text = "\n".join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for row in t.rows for c in row.cells])
    assert "steel members were designed from those forces" in text and "nothing is designed with these modes" in text
    assert "L/360 live, L/240 dead and live" in text
    for wrong in ("f'c (MPa)", "Clear cover", "Strong column", "beam-column joints were", "Each floor with a slab", "NOT OK", "The spectrum is that"):
        assert wrong not in text
