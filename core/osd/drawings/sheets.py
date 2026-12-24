"""One 40 x 30 in sheet: the drawing in a locked viewport, its title, notes, clouds and title block.

With the drafting standard the sheet is made by its own tool (``sdt_to_sheet.py``) from its template;
without it a plain sheet with the same areas is made here. Paper space is in mm at 1:1.
"""
from __future__ import annotations

import math
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.drawings.office import Office

PAPER = (1016.0, 762.0)
AREA = (15.0, 65.0, 900.0, 747.0)        # what sdt_to_sheet keeps clear of a title block
PANEL = 105.0                            # width of the notes panel at the right of the area
CONTENT = (AREA[2] - AREA[0] - PANEL - 8.0, AREA[3] - AREA[1])     # what a drawing may take
CHECK_LAYER = "S-CHECK"                  # colour 240 prints red with the office plot style
CHECK_COLOUR = 240
LINES = {"HIDDEN": [9.525, 6.35, -3.175], "CENTER": [50.8, 31.75, -6.35, 6.35, -6.35]}
RED_WIDTH = 0.36                         # mm on paper


@dataclass
class Sheet:
    number: str
    title: str
    content: Path
    scale: float = 1.0
    window: tuple[float, float, float, float] | None = None
    where: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    plan: str = ""                       # the title under a plan (its story), with its elevation
    elevation: float = 0.0
    dxf: Path | None = None
    marks: list = field(default_factory=list)       # (id, member, text) clouded on this sheet

    @property
    def layout(self) -> str:
        return self.number


def _style(ecc, layer: str) -> dict:
    return {"layer": layer, "style": ecc.TEXT_STYLE, "width": ecc.TEXT_WIDTH}


def make_sheet(sheet: Sheet, out: Path, office: Office) -> None:
    """Write the sheet DXF with its viewport, sheet number and title."""
    x0, y0, x1, y1 = sheet.window
    if office.can_make_sheet:
        run = subprocess.run(
            [sys.executable, str(office.tool("sdt_to_sheet.py")), "--dxf", str(sheet.content), "--out", str(out),
             "--sheet", sheet.number, "--title", sheet.title, "--scale", f"{sheet.scale:g}",
             f"--window={x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}", "--template", str(office.template)],
            check=False, capture_output=True, text=True, timeout=120)
        if run.returncode or not out.is_file():
            raise RuntimeError(f"sdt_to_sheet.py failed on {sheet.number}: {(run.stderr or run.stdout)[-600:]}")
    else:
        _plain_sheet(sheet, out)
    sheet.dxf = out


def _plain_sheet(sheet: Sheet, out: Path) -> None:
    import ezdxf
    from ezdxf.addons.importer import Importer
    from utilities import ecc_drafting as ecc

    source = ezdxf.readfile(sheet.content)
    doc = ezdxf.new("R2018", setup=True)
    doc.units = 4
    for name, pattern in LINES.items():                    # mm on paper, as the template of the office has them
        if name in doc.linetypes:
            doc.linetypes.remove(name)
        doc.linetypes.add(name, pattern)
    doc.header["$LTSCALE"], doc.header["$PSLTSCALE"] = 1.0, 1
    ecc.setup(doc)
    importer = Importer(source, doc)
    importer.import_modelspace()
    importer.finalize()
    layout = doc.layouts.get("Layout1")
    doc.layouts.rename("Layout1", sheet.number)
    layout = doc.layouts.get(sheet.number)
    layout.page_setup(size=PAPER, margins=(0, 0, 0, 0), units="mm", scale=(1, 1))
    x0, y0, x1, y1 = sheet.window
    w, h = min((x1 - x0) / sheet.scale, AREA[2] - AREA[0]), min((y1 - y0) / sheet.scale, AREA[3] - AREA[1])
    vp = layout.add_viewport(center=(AREA[0] + w / 2, AREA[3] - h / 2), size=(w, h),
                             view_center_point=((x0 + x1) / 2, (y0 + y1) / 2), view_height=h * sheet.scale,
                             dxfattribs={"layer": "Defpoints"})
    vp.dxf.flags |= 16384
    titles = _style(ecc, ecc.layer("titles"))
    layout.add_text(sheet.number, height=5.0, dxfattribs=titles).set_placement((930.0, 30.0))
    layout.add_text(sheet.title, height=3.0, dxfattribs=titles).set_placement((780.0, 45.0))
    doc.saveas(out)


def finish(sheet: Sheet, office: Office, project: dict, stamp: str = "", listed: list[str] | None = None,
           heading: str = "") -> None:
    """Title under the plan, notes panel, title block or plain frame, and the check marks.

    ``sheet.marks`` are clouded; ``listed`` lines go into the panel under ``heading``."""
    import ezdxf
    from utilities import ecc_drafting as ecc

    doc = ezdxf.readfile(sheet.dxf)
    msp, layout = doc.modelspace(), doc.layouts.get(sheet.number)
    if CHECK_LAYER not in doc.layers:
        doc.layers.add(CHECK_LAYER, color=CHECK_COLOUR)
    _dimensions(doc, sheet.content)
    for t in msp.query("TEXT"):
        if not t.dxf.hasattr("width") or t.dxf.width == 1.0:
            t.dxf.width = ecc.TEXT_WIDTH
    view = next(v for v in layout.query("VIEWPORT") if v.dxf.id != 1 and v.dxf.layer == "Defpoints")
    if sheet.plan:
        _plan_title(doc, msp, sheet)
        view.dxf.center = (AREA[0] + CONTENT[0] / 2, (AREA[1] + AREA[3]) / 2)
    if sheet.marks:
        _cloud(msp, sheet, ecc)
    _panel(layout, sheet, ecc, stamp, listed or [], heading)
    if office.title_block:
        _attach(doc, layout, office.title_block, project)
    else:
        _frame(layout, ecc, project, sheet, plain=not office.can_make_sheet)
    doc.saveas(sheet.dxf)


def _dimensions(doc, content: Path) -> None:
    """The importer drops the picture of every dimension: AutoCAD makes it again, but the clash check, the
    labels and the plot without AutoCAD would not see the dimensions. It is copied from the content."""
    import ezdxf
    from ezdxf.addons.importer import Importer

    bare = [d for d in doc.modelspace().query("DIMENSION") if d.get_geometry_block() is None]
    if not bare:
        return
    source = ezdxf.readfile(content)
    importer = Importer(source, doc)
    whole = {_place(d): d for d in source.modelspace().query("DIMENSION")}
    for d in bare:
        picture = whole[_place(d)].get_geometry_block() if _place(d) in whole else None
        if picture is not None:
            block = doc.blocks.new_anonymous_block(type_char="D")
            importer.import_entities(picture, target_layout=block)
            d.dxf.geometry = block.name
    importer.finalize()


def _place(dim) -> tuple:
    return tuple(round(v, 1) for name in ("defpoint", "defpoint2", "defpoint3") for v in dim.dxf.get(name))


def _plan_title(doc, msp, sheet: Sheet) -> None:
    """The title symbol of the standard in place of the two lines sdt writes under a plan."""
    if "ECC TITLE1" not in doc.blocks:
        return
    old = [t for t in msp.query("TEXT") if t.dxf.text == f"{sheet.plan} FRAMING PLAN" or t.dxf.text.startswith("ELEV. ")]
    if not old:
        return
    p = old[0].dxf.align_point
    for t in old:
        msp.delete_entity(t)
    s = sheet.scale
    symbol = msp.add_blockref("ECC TITLE1", (p.x - 45 * s, p.y - 4 * s),
                              dxfattribs={"xscale": s, "yscale": s, "layer": "S-ANNO-TEXT"})
    symbol.add_auto_attribs({"NUMBER": "1", "S-000": sheet.number, "TITLEDRAWING": f"{sheet.plan} FRAMING PLAN",
                             "SECONDTITLE": f"ELEV. {sheet.elevation / 1000:+.2f} m", "SCALE": f"1 : {s:g}"})


# ---- the panel ----
def _wrap(line: str) -> list[str]:
    return textwrap.wrap(line, 43, break_on_hyphens=False)


def _panel(layout, sheet: Sheet, ecc, stamp: str, listed: list[str], heading: str) -> None:
    x, y = AREA[2] - PANEL, AREA[3] - 6.0
    if stamp:
        red = _style(ecc, CHECK_LAYER)
        layout.add_lwpolyline([(x, y), (x + PANEL, y), (x + PANEL, y - 22), (x, y - 22)], close=True,
                              dxfattribs={"layer": CHECK_LAYER, "const_width": RED_WIDTH})
        for text, height, down in ((stamp, 7.0, 13.0), ("NOT FOR CONSTRUCTION", 3.5, 19.5)):
            layout.add_text(text, height=height, dxfattribs=red).set_placement(
                (x + PANEL / 2, y - down), align=_align("BOTTOM_CENTER"))
        y -= 32.0

    def block(title: str, lines: list[str], layer: str, numbered: bool, floor: float) -> None:
        nonlocal y
        style = _style(ecc, layer)
        layout.add_text(title, height=3.5, dxfattribs=style).set_placement((x, y - 3.5))
        layout.add_line((x, y - 5.0), (x + 0.95 * 3.5 * ecc.TEXT_WIDTH * len(title), y - 5.0),
                        dxfattribs={"layer": layer})
        y -= 11.0
        for n, line in enumerate(lines, 1):
            rows = _wrap(line) or [""]
            if y - 4.5 * len(rows) < floor:
                layout.add_text(f"AND {len(lines) - n + 1} MORE: SEE THE DESIGN RESULTS", height=2.5,
                                dxfattribs=style).set_placement((x, y - 2.5))
                y -= 6.0
                return
            for k, row in enumerate(rows):
                row = row.replace("\u00a0", " ")
                if numbered and k == 0:
                    layout.add_text(f"{n}.", height=2.5, dxfattribs=style).set_placement((x, y - 2.5))
                layout.add_text(row, height=2.5, dxfattribs=style).set_placement((x + (7 if numbered else 0), y - 2.5))
                y -= 4.5
            y -= 1.0
        y -= 6.0

    notes = [n for n in sheet.notes if n]
    keep = 5.5 * sum(len(_wrap(n)) for n in notes) + 20.0
    if listed:
        block(heading, listed, CHECK_LAYER if stamp else ecc.layer("text"), False, AREA[1] + keep)
    if notes:
        block("NOTES:", notes, ecc.layer("text"), True, AREA[1])


def _align(name: str):
    from ezdxf.enums import TextEntityAlignment
    return getattr(TextEntityAlignment, name)


# ---- title block ----
def _attach(doc, layout, file: Path, project: dict) -> None:
    """The project's title block as an external reference beside the sheets (``Xref/``)."""
    name = "X-TITLE BLOCK"
    doc.add_xref_def(f".\\Xref\\{file.name}", name)
    if "X-TITLE" not in doc.layers:
        doc.layers.add("X-TITLE", color=7)
    layout.add_blockref(name, tuple(project.get("title_block_at") or (0, 0)), dxfattribs={"layer": "X-TITLE"})


def _frame(layout, ecc, project: dict, sheet: Sheet, plain: bool) -> None:
    """A border; on the plain sheet also a strip with the project, sheet and date. The title block is the
    project's own, so on the office sheet its place stays empty until it is given."""
    def box(a, b, c, d, layer="schedule"):
        layout.add_lwpolyline([(a, b), (c, b), (c, d), (a, d)], close=True, dxfattribs={"layer": ecc.layer(layer)})

    if not plain:
        return
    box(10, 10, PAPER[0] - 10, PAPER[1] - 10)
    layout.add_line((10, 60), (PAPER[0] - 10, 60), dxfattribs={"layer": ecc.layer("schedule")})
    for x in (300, 600, 765, 915):
        layout.add_line((x, 10), (x, 60), dxfattribs={"layer": ecc.layer("symbols")})
    small, big = _style(ecc, ecc.layer("text")), _style(ecc, ecc.layer("titles"))
    for x, head, value in ((15, "PROJECT", project.get("project") or ""), (305, "PREPARED / CHECKED", ""),
                           (605, "DATE", project.get("date") or ""), (605, "", project.get("revision") or "")):
        if head:
            layout.add_text(head, height=2.0, dxfattribs=small).set_placement((x, 54))
        layout.add_text(value, height=3.5, dxfattribs=big).set_placement((x, 42 if head else 30))
    layout.add_text("SHEET TITLE", height=2.0, dxfattribs=small).set_placement((770, 54))
    layout.add_text("SHEET NO.", height=2.0, dxfattribs=small).set_placement((920, 54))
    # the number and the title written with the viewport move into their boxes
    for t in list(layout.query("TEXT")):
        if t.dxf.text == sheet.number and t.dxf.height == 5.0:
            t.set_placement((925, 30))
        elif t.dxf.text == sheet.title and t.dxf.height == 3.0:
            layout.delete_entity(t)
            for k, row in enumerate(textwrap.wrap(sheet.title, 48)):
                layout.add_text(row, height=3.0, dxfattribs=big).set_placement((770, 44 - 6 * k))


# ---- clouds ----
def cloud_points(x: float, y: float, a: float, b: float, arc: float) -> list[tuple]:
    """A revision cloud round a box: corners counter-clockwise, every arc bulging outward."""
    corners = [(x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b)]
    out = []
    for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1]):
        n = max(2, round(math.hypot(x2 - x1, y2 - y1) / arc))
        out += [(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n, 0.0, 0.0, 0.55) for k in range(n)]
    return out


def _boxes(msp, s: float) -> list:
    """What a label must keep clear of: texts, lines (grids, beams, the rules of a table), members, sections."""
    from ezdxf import bbox
    from shapely import LineString, box
    from shapely.affinity import rotate

    out = []
    parts = [q for e in msp for q in (e.virtual_entities() if e.dxftype() == "DIMENSION" else [e])]
    for e in parts:
        if e.dxftype() == "LINE":
            out.append(LineString([e.dxf.start.vec2, e.dxf.end.vec2]))
        elif e.dxftype() == "LWPOLYLINE" and len(e) > 1:
            points = list(e.get_points("xy"))
            out.append(LineString(points + points[:1] if e.closed else points))
        if e.dxftype() == "TEXT":
            p = e.dxf.align_point if e.dxf.hasattr("align_point") else e.dxf.insert
            w, h = 0.95 * e.dxf.width * e.dxf.height * len(e.dxf.text), e.dxf.height
            name = e.get_align_enum().name
            x = p.x - (w / 2 if "CENTER" in name or name == "MIDDLE" else 0)
            y = p.y - (h / 2 if "MIDDLE" in name else 0)
            out.append(rotate(box(x, y, x + w, y + h), e.dxf.rotation, origin=(p.x, p.y)))
        elif e.dxftype() in ("HATCH", "INSERT", "MTEXT") or (
                e.dxftype() in ("LWPOLYLINE", "MLINE") and e.dxf.layer in
                ("S-DETAIL", "S-GIRDER", "S-TIEBEAM", "S-COLS", "S-WALL")):
            b = bbox.extents([e], fast=True)
            if b.has_data and (b.size.x < 60 * s or b.size.y < 60 * s):
                out.append(box(b.extmin.x, b.extmin.y, b.extmax.x, b.extmax.y))
    return out


def _cloud(msp, sheet: Sheet, ecc) -> None:
    """One cloud on each marked member, its number and fault beside it, clear of everything printed."""
    from shapely import STRtree, box

    s = sheet.scale
    x0, y0, x1, y1 = sheet.window
    inside = box(x0 + 2 * s, y0 + 2 * s, x1 - 2 * s, y1 - 2 * s)
    solid = _boxes(msp, s)
    clouds = {}
    for number, member, _ in sheet.marks:
        x, y, a, b = sheet.where[member]
        pad = 1.2 * s if sheet.plan else 0.6                   # the rows of a schedule are 7 mm high
        clouds[number] = (x, y, a + pad + 0.6 * s, b + pad)
    grown = [box(x - a - 1.6 * s, y - b - 1.6 * s, x + a + 1.6 * s, y + b + 1.6 * s) for x, y, a, b in clouds.values()]
    tree = STRtree(solid + grown)
    fixed = solid + grown
    labels: list = []
    height, style = 2.0 * s, _style(ecc, CHECK_LAYER)
    line = 1.6 * height

    def clear(area) -> bool:
        if not inside.contains(area) or any(area.intersects(q) for q in labels):
            return False
        return not any(fixed[k].intersects(area) for k in tree.query(area))

    for number, member, text in sheet.marks:
        x, y, a, b = clouds[number]
        msp.add_lwpolyline(cloud_points(x, y, a, b, 4.0 * s), format="xyseb", close=True,
                           dxfattribs={"layer": CHECK_LAYER, "const_width": RED_WIDTH * s})
        spot = None
        full = [textwrap.wrap(f"{number} {text}", n) for n in (22, 15, 12)]
        tries = [(far, rows) for far in (2.2, 5.0, 9.0, 14.0, 20.0) for rows in full]
        tries += [(far, [number]) for far in (2.2, 5.0, 9.0)]
        for far, rows in tries:
            w = 0.95 * ecc.TEXT_WIDTH * height * max(len(r) for r in rows)
            h = line * (len(rows) - 1) + height
            gx, gy, pad = a + far * s, b + far * s, 0.8 * s
            spots = [(x + gx, y - h / 2), (x - gx - w, y - h / 2), (x - w / 2, y + gy), (x - w / 2, y - gy - h),
                     (x + gx, y + gy), (x - gx - w, y + gy), (x + gx, y - gy - h), (x - gx - w, y - gy - h)]
            spot = next(((u, v) for u, v in spots if clear(box(u - pad, v - pad, u + w + pad, v + h + pad))), None)
            if spot:
                break
        if not spot:                                   # no room: the number alone, on the cloud's own corner
            rows = [number]
            w, h, far, pad = 0.95 * ecc.TEXT_WIDTH * height * len(number), height, 0.0, 0.3 * s
            spot = (x - a, y + b - 0.2 * h)
        u, v = spot
        area = box(u - pad, v - pad, u + w + pad, v + h + pad)
        labels.append(area)
        paper = msp.add_hatch(color=256, dxfattribs={"layer": CHECK_LAYER})
        paper.rgb = (255, 255, 255)                    # white backing, printed white
        paper.paths.add_polyline_path(list(area.exterior.coords), is_closed=True)
        if far > 5.0:
            ends = [(u, v + h / 2), (u + w, v + h / 2), (u + w / 2, v), (u + w / 2, v + h)]
            edge = [(x + a, y), (x - a, y), (x, y + b), (x, y - b)]
            p, q = min(((p, q) for p in ends for q in edge), key=lambda e: math.dist(*e))
            msp.add_line(p, q, dxfattribs={"layer": CHECK_LAYER})
        for k, row in enumerate(rows):
            msp.add_text(row, height=height, dxfattribs=style).set_placement((u, v + h - height - k * line))


def sheet_problems(sheet: Sheet, office: Office) -> list[str]:
    """What the clash check of the standard finds on the sheet, and a drawing wider than its area."""
    out = []
    x0, y0, x1, y1 = sheet.window
    if (x1 - x0) / sheet.scale > CONTENT[0] + 1 or (y1 - y0) / sheet.scale > CONTENT[1] + 1:
        out.append(f"{sheet.number}: the drawing does not fit at 1:{sheet.scale:g}; give a smaller scale")
    tool = office.tool("clash_check.py")
    if tool:
        run = subprocess.run([sys.executable, "-X", "utf8", str(tool), str(sheet.dxf), sheet.number],
                             check=False, capture_output=True, text=True, encoding="utf-8", timeout=300)
        found = [q for q in run.stdout.splitlines() if q.startswith(("TEXT/TEXT", "LINE/TEXT", "NOT READ", "NOTHING"))]
        out += [f"{sheet.number}: {q}" for q in found]
        if run.returncode and not found:
            out.append(f"{sheet.number}: the clash check did not finish: {run.stderr[-200:]}")
    return out
