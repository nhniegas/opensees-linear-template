"""Drawings of a small building on the plain sheet: no AutoCAD, no company files."""
import re
from types import SimpleNamespace

import ezdxf
import pandas as pd
import pytest
from osd import paths
from osd.drawings import SubmittalRefused, design_issues, draw, load_options, plans, plot, schedules, sheets
from osd.drawings.office import Office, find_office
from osd.model.building import Building

PLAIN = Office()


def building() -> Building:
    b = Building("two stories")
    b.grid("x", A=0, B=6000)
    b.grid("y", **{"1": 0, "2": 5000, "3": 10000})
    b.set_stories(0, [("2F", 3500), ("RD", 3200)])
    b.concrete("C28", 28.0)
    b.section("C400", "C28", 400, 400)
    b.section("G300X500", "C28", 300, 500)
    b.section("B250X400", "C28", 250, 400)
    b.pattern("SW", "Dead", 1.0)
    b.pattern("SDL", "Super Dead")
    b.pattern("LL", "Live")
    b.mass_source = {"SW": 1, "SDL": 1}
    for story, tag in (("2F", "2"), ("RD", "R")):
        for x in "AB":
            for y in "123":
                b.column(f"{tag}-C{y}{x}", (x, y), story, "C400")
            for y in "12":
                b.beam(f"{tag}GY-{x}{y}", (x, y), (x, str(int(y) + 1)), story, "G300X500")
        for y in "123":
            b.beam(f"{tag}GX-{y}", ("A", y), ("B", y), story, "G300X500")
        for y in "12":           # it frames in at the middle of the girders, where their names are
            b.beam(f"{tag}BY-{y}", (3000, y), (3000, str(int(y) + 1)), story, "B250X400", pinned=True)
        b.slab(f"S-{story}", [(0, 0), (6000, 0), (6000, 10000), (0, 10000)], story, 125, "C28",
               loads={"SDL": 1.5e-3, "LL": 2e-3})
    b.slab("OP", [(3125, 150), (5850, 150), (5850, 2600), (3125, 2600)], "2F", 0, "C28", opening=True)
    b.rigid_diaphragm("2F", "RD")
    for x in "AB":
        for y in "123":
            b.support((x, y))
    return b


@pytest.fixture(scope="module")
def designed():
    from osd.analysis.run import Settings, analyze
    from osd.design.members import DesignOptions, design_members

    a = analyze(building(), Settings(seismic=None, wind=None, modes=3))
    d = design_members(a, DesignOptions())
    for frame, column, good in ((d.beams, "Design_Status", "OK"), (d.columns, "Column_Design_Status", "PASS")):
        frame[column] = good                                    # the tests say themselves what fails
    return a.building, d


def failing(design):
    columns = design.columns.copy()
    bad = columns["UniqueName"] == "2-C2A"
    columns.loc[bad, "Column_Design_Status"] = "FAIL"
    columns.loc[bad, "Design_Status_Reason"] = "FAIL: joint shear above its strength (NSCP 418.8.4; ACI 18.8.4)"
    return SimpleNamespace(beams=design.beams, columns=columns)


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    b = building()
    floor = plans.floor_plans(b)[0]
    from etabs_api.workflows.framing_plans import extent

    panel = {"story": "2F", "z": 3500, "centre": [4500, 2500], "span": [3000, 5000], "angle": 0, "mark": "S-1",
             "kind": "ONE WAY", "short": "X", "free": 0, "passed": True}
    path = tmp_path_factory.mktemp("plan") / "plan.dxf"
    where = plans.write_plan(b, floor, plans.plan_grids(b), extent([floor]), path, 50.0, slabs=[panel],
                             clouded={"2-C2A"})
    return path, where, floor


def test_options():
    assert load_options({"sheets": {"plans": "S-111"}})["sheets"]["columns"] == "S-301"
    with pytest.raises(ValueError, match="unknown option 'plan'"):
        load_options({"plan": True})


def test_marks_of_columns():
    names = {"GF-C1A": "C1A", "2F - C1": "C1", "2GC-1": "C1", "PD2PC-1A": "PC1A", "2-CC1": "CC1", "C1": "C1"}
    assert {n: plans.column_mark(n) for n in names} == names


def test_every_beam_is_drawn_and_survives_the_importer(plan):
    path, where, floor = plan
    msp = ezdxf.readfile(path).modelspace()
    assert not msp.query("MLINE")                               # the importer leaves multilines out
    assert len(msp.query('LINE[layer=="S-GIRDER" | layer=="S-BEAM"]')) == 2 * len(floor.beams)
    assert {f.name for f in floor.beams} | {c.name for c in floor.columns} <= set(where)


def test_no_line_through_a_name(plan):
    msp = ezdxf.readfile(plan[0]).modelspace()
    lines = plans._segments(msp)
    texts = [t for t in msp.query("TEXT") if t.dxf.layer in ("S-ANNO-TEXT", "S-ANNO-SLAB")]
    assert any(t.dxf.text == "S-1" for t in texts)
    for t in texts:
        spot = plans._box(t).buffer(-0.05 * t.dxf.height)
        assert not [q for q in lines if q.intersects(spot)], t.dxf.text


def test_clouds_bulge_outward():
    points = sheets.cloud_points(0, 0, 10, 5, 4.0)
    area = sum(x1 * y2 - x2 * y1 for (x1, y1, *_), (x2, y2, *_) in zip(points, points[1:] + points[:1])) / 2
    assert area == pytest.approx(200) and all(p[4] > 0 for p in points) and len(points) >= 8


def test_reason_is_short(designed):
    issues = design_issues(failing(designed[1]))
    assert [(i.member, i.text) for i in issues] == [("2-C2A", "JOINT SHEAR ABOVE ITS STRENGTH")]


def test_every_reason_of_a_joint_is_on_the_sheet():
    """One joint can fail for its size and for its shear: the first must not hide the second."""
    from osd.drawings.draw import _short

    text = ("FAIL: joint shear above its strength with the size of column 3-C2A (NSCP 418.8.4; ACI 18.8.4); NSCP 418.8.2.3 (ACI 18.8.2.3): "
            "column side 400 mm of column 3-C2A < 20 x 25 mm beam bar; NSCP 418.6.2.1(c) (ACI 18.6.2.1(c)): beam 900 mm wider than "
            "column 2-C2A allows, c2 + 2 min(c2, 0.75 c1) = 800 mm")
    assert _short(text).split("; ") == [
        "JOINT SHEAR ABOVE ITS STRENGTH WITH THE SIZE OF COLUMN 3-C2A", "COLUMN SIDE 400 MM OF COLUMN 3-C2A < 20 X 25 MM BEAM BAR",
        "BEAM 900 MM WIDER THAN COLUMN 2-C2A ALLOWS"]


def test_a_hold_on_one_check_leaves_the_others_open():
    from osd.drawings.draw import Issue, _held

    item = Issue("COLUMN SIDE 500 MM < 20 X 28 MM BEAM BAR; JOINT SHEAR ABOVE ITS STRENGTH", "RD-C2")

    def held(*checks, member="RD-C2"):
        return _held(item, [Issue("bars to 25 mm", member)] * len(checks), [{"member": member, "check": c} for c in checks])

    assert [held("column side"), held("joint shear"), held("column side", "joint shear"), held(""), held("", member="RD-C3"), held()] == [
        False, False, True, True, False, False]


def test_a_joint_says_which_column_counts():
    """The joint of 3-C2 (600) and RD-C2 (500) has the size of RD-C2: the item of 3-C2 says "above", that of RD-C2 nothing.
    The columns of line C4 fail in the same way, so the list has one item for both lines."""
    joint = "FAIL: joint shear above its strength{} (NSCP 418.8.4; ACI 18.8.4); NSCP 418.8.2.3 (ACI 18.8.2.3): column side 500 mm{} < 20 x 28 mm beam bar"
    size = lambda name: joint.format(f" with the size of column {name}", f" of column {name}")
    rows = [("3-C2", "3F", "J", size("RD-C2")), ("RD-C2", "RD", "I", size("RD-C2")), ("RD-C2", "RD", "J", joint.format("", "")),
            ("3-C4", "3F", "J", size("RD-C4")), ("RD-C4", "RD", "I", size("RD-C4")),
            ("C2", "2F", "I", size("C2B")), ("C2B", "GF", "J", size("C2B")),           # one name begins like the other
            *((n, "4F", e, "FAIL: NSCP 418.6.2.1(c) (ACI 18.6.2.1(c)): beam 900 mm wider than column 4-C2 allows, c2 = 400 mm")
              for n, e in (("4-C2", "J"), ("5-C2", "I")))]
    columns = pd.DataFrame(rows, columns=["UniqueName", "Story", "End", "Design_Status_Reason"]).assign(Column_Design_Status="FAIL")
    own = "COLUMN SIDE 500 MM < 20 X 28 MM BEAM BAR; JOINT SHEAR ABOVE ITS STRENGTH"
    other = "COLUMN SIDE 500 MM OF THE COLUMN {0} < 20 X 28 MM BEAM BAR; JOINT SHEAR ABOVE ITS STRENGTH WITH THE SIZE OF THE COLUMN {0}"
    assert [(i.member, i.text) for i in design_issues(SimpleNamespace(beams=None, columns=columns))] == [
        ("3-C2", other.format("ABOVE")), ("RD-C2", own), ("3-C4", other.format("ABOVE")), ("RD-C4", own),
        ("C2", other.format("BELOW")), ("C2B", own),
        ("4-C2", "BEAM 900 MM WIDER THAN THE COLUMN ALLOWS"), ("5-C2", "BEAM 900 MM WIDER THAN THE COLUMN BELOW ALLOWS")]


def test_beam_schedule_pages(designed, tmp_path):
    rows = pd.concat([designed[1].beams.assign(UniqueName=designed[1].beams["UniqueName"] + f"X{n}") for n in range(9)])
    pages = schedules.beam_pages(rows, tmp_path, sheets.CONTENT)
    assert len(pages) > 1
    assert set().union(*(p.where for p in pages)) == set(rows["UniqueName"])
    for p in pages:
        assert p.size[0] <= sheets.CONTENT[0] + 1 and p.size[1] <= sheets.CONTENT[1] + 1
        heights = [t.dxf.height for t in ezdxf.readfile(p.path).modelspace().query("TEXT")]
        assert min(heights) == pytest.approx(2.5)


def test_check_print(designed, tmp_path):
    from pypdf import PdfReader

    done = draw(designed[0], failing(designed[1]), {"code": "T", "stories": ["2F"], "beam_schedule": False}, tmp_path,
                issues=["Drift, 2F: \u0394M = 0.021"], office=PLAIN)
    assert [s.number for s in done.sheets] == ["S-201", "S-301"] and not done.problems
    pages = PdfReader(str(done.pdf)).pages
    assert [tuple(round(float(v)) for v in p.mediabox[2:]) for p in pages] == [(2880, 2160)] * 2
    for sheet in done.sheets:
        assert [m[1] for m in sheet.marks] == ["2-C2A"]
    assert [p.name for p in tmp_path.glob("*.*") if p.suffix != ".json"] == ["T CHECK PRINT.pdf"]


def test_submittal(designed, tmp_path, monkeypatch):
    monkeypatch.setattr(plot, "python", lambda jobs: [_blank(pdf) for _, _, pdf in jobs])
    b, options = designed[0], {"code": "T", "stories": ["2F"], "beam_schedule": False}
    bad, folder = failing(designed[1]), tmp_path / "out"
    with pytest.raises(SubmittalRefused, match="2-C2A: JOINT SHEAR"):
        draw(b, bad, options, folder, "submittal", office=PLAIN)
    with pytest.raises(SubmittalRefused):                       # the hold is on another check
        draw(b, bad, options, folder, "submittal", holds=[{"member": "2-C2A", "check": "deflection", "reason": "x"}],
             office=PLAIN)
    with pytest.raises(ValueError, match="gives no reason"):
        draw(b, bad, options, folder, "submittal", holds=[{"member": "2-C2A", "reason": " "}], office=PLAIN)
    assert not folder.exists()

    hold = [{"member": "2-C2A", "check": "joint shear", "reason": "Column to be enlarged"}]
    first = draw(b, bad, options, folder, "submittal", holds=hold, office=PLAIN)
    plan = folder / "S-201 T 2F FRAMING PLAN.dxf"
    assert plan in first.files
    doc = ezdxf.readfile(plan)
    words = " ".join(t.dxf.text for t in doc.layouts.get("S-201").query("TEXT"))
    assert "HOLD:" in words and "COLUMN TO BE ENLARGED: 2-C2A" in words and "CHECKING" not in words
    assert not doc.modelspace().query('*[layer=="S-CHECK"]')
    assert all(d.get_geometry_block() is not None for d in doc.modelspace().query("DIMENSION"))

    plan.write_text(plan.read_text("utf-8") + "\n", "utf-8")    # somebody works on the delivered sheet
    kept = plan.read_bytes()
    again = draw(b, bad, options, folder, "submittal", holds=hold, office=PLAIN)
    assert plan.read_bytes() == kept and folder / "S-201 T 2F FRAMING PLAN - rev a.dxf" in again.files
    assert any("was changed after it was delivered" in m for m in again.messages)


def _blank(pdf):
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(2880, 2160)
    w.write(str(pdf))


def test_office_paths(tmp_path, monkeypatch):
    for name in ("OSD_DRAFTING_STANDARD", "OSD_TITLE_BLOCK"):
        monkeypatch.delenv(name, raising=False)
    assert find_office(folder=tmp_path) == Office()
    (tmp_path / "standard").mkdir()
    (tmp_path / "settings.local.yaml").write_text(f"drafting_standard: '{tmp_path / 'standard'}'\n", "utf-8")
    office = find_office(folder=tmp_path)
    assert office.standard == (tmp_path / "standard").resolve() and not office.can_make_sheet
    with pytest.raises(FileNotFoundError, match="title block"):
        find_office(str(tmp_path / "none.dwg"), tmp_path)


def test_nothing_private_in_the_folder():
    folder = paths.ROOT / "core" / "osd" / "drawings"
    text = "".join(p.read_text("utf-8") for p in folder.iterdir() if p.suffix in (".py", ".yaml"))
    assert not re.search(r"[A-Z]:\\+Users|/Users/", text)
    assert {p.suffix for p in folder.iterdir() if p.is_file()} == {".py", ".yaml"}
