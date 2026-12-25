"""Schedules drawn by sdt from our design, cut into tables that fit the sheet and laid out on it.

All at paper size (mm). A page is a DXF plus where each member is on it.
"""
from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path

CAPS = {"Beam": "BEAM", "Mark": "MARK", "Section": "SECTION", "Left Support": "LEFT SUPPORT",
        "Mid Support": "MIDSPAN", "Right Support": "RIGHT SUPPORT", "Top": "TOP", "Bottom": "BOTTOM",
        "Web": "WEB", "Bars": "BARS", "Stirrups": "STIRRUPS", "Remarks": "REMARKS"}
HEADING = 14.0           # mm above a table for its title
WIDTH_FACTOR = 0.85
TABLE = 208.0            # width of the sdt beam schedule as it draws it


@dataclass
class Page:
    path: Path
    title: str
    size: tuple[float, float]
    where: dict = field(default_factory=dict)      # member -> (x, y, half width, half height)
    stories: list = field(default_factory=list)


class Sheetful:
    """Tables being laid out on one page, top left first."""

    def __init__(self):
        import ezdxf
        from utilities import ecc_drafting as ecc

        self.doc = ezdxf.new("R2018", setup=True)
        self.doc.units = 4
        ecc.setup(self.doc)
        self.msp = self.doc.modelspace()
        self.ecc = ecc
        self.where, self.stories = {}, []

    def heading(self, text: str, x: float, y: float) -> None:
        self.msp.add_text(text, height=4.0, dxfattribs={
            "layer": self.ecc.layer("titles"), "style": self.ecc.TEXT_STYLE, "width": WIDTH_FACTOR}
        ).set_placement((x, y + 5.0))

    def place(self, path: Path, x: float, y: float, size: float = 1.0, wide: float | None = None) -> list:
        """Copy the model space of ``path`` with its origin at (x, y); returns the texts placed. ``wide``: the size
        across when it is not the same (cells only, the texts keep their height)."""
        import ezdxf
        from ezdxf.addons.importer import Importer
        from ezdxf.math import Matrix44

        source = ezdxf.readfile(path)
        before = len(self.msp)
        importer = Importer(source, self.doc)
        importer.import_modelspace()
        importer.finalize()
        move = Matrix44.scale(wide or size, size, 1.0) @ Matrix44.translate(x, y, 0)
        new = list(self.msp)[before:]
        for e in new:
            height = e.dxf.height if e.dxftype() == "TEXT" else 0.0
            e.transform(move)
            if height:
                e.dxf.height = height * size
        return [e for e in new if e.dxftype() == "TEXT"]

    def save(self, path: Path, title: str) -> Page:
        from ezdxf import bbox

        self.doc.saveas(path)
        box = bbox.extents(self.msp, fast=True)
        return Page(path, title, (box.size.x, box.size.y), self.where, self.stories)


def _at(t):
    return t.dxf.align_point if t.dxf.hasattr("align_point") else t.dxf.insert


def beam_pages(results: pd.DataFrame, folder: Path, area: tuple[float, float], size: float = 1.25,
               order: list[str] | None = None) -> list[Page]:
    """Girder and beam schedules of every floor, flowing down the columns of the sheets."""
    from design.concrete.beams.results import sort_beam_rows
    from design.concrete.beams.schedule import generate_dxf_beam_schedule
    from design.concrete.beams.supports import is_gravity_beam

    results = sort_beam_rows(results)
    gravity = results["SupportStatus"].map(is_gravity_beam)
    present = list(dict.fromkeys(results["Story"].astype(str)))
    stories = [s for s in order or present if s in present]
    gap = 10.0
    across = max(1, int((area[0] + gap) // (0.96 * TABLE * size + gap)))         # cells up to 4 % narrower
    width = min(TABLE * size, (area[0] + gap) / across - gap)
    row, header = 13.5 * size, 12.0 * size
    pages, sheet, column, y = [], None, 0, 0.0
    for story in stories:
        for label, rows in (("GIRDER", results[(results["Story"] == story) & ~gravity]),
                            ("BEAM", results[(results["Story"] == story) & gravity])):
            names = list(dict.fromkeys(rows["UniqueName"]))
            started = False
            while names:
                room = int((area[1] + y - HEADING - header) // row)
                if sheet is None or room < min(3, len(names)):
                    column += 1
                    y = 0.0
                    if sheet is None or column >= across:
                        sheet, column = Sheetful(), 0
                        pages.append(sheet)
                    continue
                part, names = names[:room], names[room:]
                file = folder / f"beams {len(pages)} {story} {label} {column} {round(-y)}.dxf"
                generate_dxf_beam_schedule(f"{story} {label}S", rows[rows["UniqueName"].isin(part)], str(file))
                x = column * (width + gap)
                sheet.heading(f"{story} {label} SCHEDULE" + (" (CONT.)" if started else ""), x, y - HEADING)
                if story not in sheet.stories:
                    sheet.stories.append(story)
                for t in sheet.place(file, x, y - HEADING, size, width / TABLE):
                    if t.dxf.text.startswith("THRU L / R"):          # goes to the notes of the sheet
                        sheet.msp.delete_entity(t)
                        continue
                    t.dxf.text = CAPS.get(t.dxf.text, t.dxf.text)
                    wide = 0.95 * WIDTH_FACTOR * t.dxf.height * len(t.dxf.text)
                    cell = 14.0 * size
                    is_mark = t.dxf.text in part
                    t.dxf.width = WIDTH_FACTOR * min(1.0, cell / wide) if is_mark else \
                        WIDTH_FACTOR if len(t.dxf.text) < 20 else 0.78
                    if is_mark:
                        p = _at(t)
                        sheet.where[t.dxf.text] = (p.x, p.y, min(wide, cell) / 2, 0.6 * t.dxf.height)
                y -= HEADING + header + row * len(part) + 4.0
                started = True
    out = []
    for n, sheet in enumerate(pages):
        title = "GIRDER AND BEAM SCHEDULE - " + ", ".join(sheet.stories)
        out.append(sheet.save(folder / f"beam schedule {n + 1}.dxf", title))
    return out


@contextmanager
def _plan_marks():
    """The column schedule groups the columns by the marks of the plan. sdt alone would give ``2-CA1`` a column
    of its own on every floor."""
    from design.concrete.columns import schedule

    from osd.drawings.plans import column_mark

    kept, schedule._common_column_mark = schedule._common_column_mark, column_mark
    try:
        yield
    finally:
        schedule._common_column_mark = kept


def main_bar(columns: pd.DataFrame) -> float:
    """The column bar the design used, from its steel ratio (the report does not name it)."""
    r = columns.iloc[0]
    round_ = str(r["Shape"]).startswith("Circ")
    gross = math.pi * float(r["Diameter_mm"]) ** 2 / 4 if round_ else float(r["Width_mm"]) * float(r["Depth_mm"])
    d = math.sqrt(4 * float(r["Reinforcement_Ratio"]) * gross / float(r["Longitudinal_Bars"]) / math.pi)
    return min((10.0, 12.0, 16.0, 20.0, 25.0, 28.0, 32.0, 36.0, 40.0), key=lambda bar: abs(bar - d))


def column_pages(columns: pd.DataFrame, folder: Path, area: tuple[float, float], scale: float = 20.0,
                 ties: str = "hoops", smrf: bool = True, order: list[str] | None = None) -> list[Page]:
    """The column schedule, cut by marks across the sheets and by stories down them."""
    from design.concrete.columns.report import column_report_display, without_attrs
    from design.concrete.columns.schedule import generate_dxf_column_schedule
    from utilities.ordering import natural_key

    from osd.drawings.plans import column_mark

    raw = without_attrs(columns).drop_duplicates(subset=["UniqueName"])
    report = column_report_display(raw)
    marks = report["Unique Name"].map(column_mark).astype(str)
    names = sorted(dict.fromkeys(marks), key=natural_key)
    present = set(report["Story"].astype(str))
    stories = [s for s in order or sorted(present) if s in present]             # lowest first
    size = raw[["Width_mm", "Depth_mm", "Diameter_mm"]].apply(pd.to_numeric, errors="coerce")
    cell = max(90.0, math.ceil(size[["Width_mm", "Diameter_mm"]].max().max() / scale / 0.78))
    deep = max(88.0, math.ceil(size[["Depth_mm", "Diameter_mm"]].max().max() / scale / 0.82)) + 35.0
    across = max(1, int((area[0] - 139.0) // cell))
    down = max(1, int((area[1] - HEADING - 8.0) // deep))
    bar, out = main_bar(raw), []
    top_down = stories[::-1]
    for s in range(0, len(top_down), down):
        floors = top_down[s:s + down]
        for m in range(0, len(names), across):
            part = names[m:m + across]
            rows = report[marks.isin(part) & report["Story"].astype(str).isin(floors)]
            if rows.empty:
                continue
            page = Sheetful()
            file = folder / f"columns {len(out) + 1}.dxf"
            with _plan_marks():
                generate_dxf_column_schedule(rows, str(file), bar, 40.0, smrf, ties, story_order=order or stories,
                                             section_scale=scale)
            page.stories = floors[::-1]
            texts = page.place(file, 0.0, -HEADING)
            for t in texts:
                t.dxf.width = WIDTH_FACTOR
                if t.dxf.text.startswith("COLUMN SECTIONS DRAWN"):
                    page.msp.delete_entity(t)
            texts = [t for t in texts if t.is_alive]
            page.heading(f"COLUMN SCHEDULE (SECTIONS 1 : {scale:g})", 0.0, -HEADING)
            header = {t.dxf.text: _at(t).x for t in texts if t.dxf.text in part}
            level = {t.dxf.text.split(" TO ")[-1]: _at(t).y for t in texts if " TO " in t.dxf.text}
            for r in rows.itertuples(index=False):
                name = str(r[list(rows.columns).index("Unique Name")])
                x = header.get(column_mark(name))
                y = level.get(str(r[list(rows.columns).index("Story")]))
                near = [t for t in texts if x is not None and y is not None and abs(_at(t).x - x) < 1.0
                        and abs(_at(t).y - y) < deep / 2 and t.dxf.text not in part]
                if near:
                    t = max(near, key=lambda t: _at(t).y)                       # the SIZE row
                    p = _at(t)
                    page.where[name] = (p.x, p.y, 0.4 * t.dxf.height * len(t.dxf.text), 0.6 * t.dxf.height)
            out.append(page.save(folder / f"column schedule {len(out) + 1}.dxf",
                                 f"COLUMN SCHEDULE - {part[0]} TO {part[-1]}, " + ", ".join(page.stories)))
    return out


def table_page(write, folder: Path, name: str, title: str, area: tuple[float, float]) -> Page:
    """A schedule that sdt draws whole (``write(path)``): walls and slabs. It is made smaller only as a
    last resort, down to 0.8; the sheet check reports one that still does not fit."""
    from ezdxf import bbox

    page, file = Sheetful(), folder / f"{name} source.dxf"
    write(str(file))
    texts = page.place(file, 0.0, 0.0)
    for t in list(texts):
        if not t.dxf.text.strip():
            page.msp.delete_entity(t)
            continue
        t.dxf.width = WIDTH_FACTOR * min(1.0, t.dxf.height / 2.5)             # none under 2.5 mm; as wide as before
        t.dxf.height = max(t.dxf.height, 2.5)
        t.dxf.text = "NONE" if t.dxf.text == "none" else t.dxf.text
        note = re.match(r"WALL SECTIONS DRAWN TO SCALE 1:(\d+)", t.dxf.text)
        if note:
            t.dxf.text, t.dxf.height = f"WALL SCHEDULE (SECTIONS 1 : {note.group(1)})", 4.0
    box = bbox.extents(page.msp, fast=True)
    k = max(0.8, min(1.0, area[0] / box.size.x, area[1] / box.size.y))
    if k < 1.0:
        from ezdxf.math import Matrix44
        for e in page.msp:
            e.transform(Matrix44.scale(k))
    return page.save(folder / f"{name}.dxf", title)


def _texts(page: Page) -> list:
    import ezdxf
    return list(ezdxf.readfile(page.path).modelspace().query("TEXT"))


def _spot(t) -> tuple:
    p = _at(t)
    return p.x, p.y, 0.4 * t.dxf.height * len(t.dxf.text), 0.6 * t.dxf.height


def slab_pages(marks, folder: Path, area) -> list[Page]:
    """``marks``: the ``Mark`` list of sdt ``slabs.schedule.assign_marks``. Three floors side by side, the next
    three under them while the sheet has room."""
    from design.concrete.slabs.schedule_dxf import write_slab_schedule

    floors = list(dict.fromkeys(m.story for m in marks))
    out, bands, y = [], [], 0.0

    def close() -> None:
        nonlocal bands, y
        page = _stack(bands, folder / f"slab schedule {len(out) + 1}.dxf")
        page.title = "SLAB SCHEDULE - " + ", ".join(page.stories)
        out.append(page)
        bands, y = [], 0.0

    for n in range(0, len(floors), 3):
        stories = floors[n:n + 3]
        part = [m for m in marks if m.story in stories]
        page = table_page(lambda p, part=part: write_slab_schedule(p, part), folder, f"slabs {n}", "", area)
        page.stories = stories
        texts = _texts(page)
        for m in part:
            title = next(t for t in texts if t.dxf.text == f"{m.story} SLAB SCHEDULE")
            row = min((t for t in texts if t.dxf.text == m.name and _at(t).x > _at(title).x), key=lambda t: _at(t).x)
            page.where[f"{m.story} {m.name}"] = _spot(row)
        if bands and y + page.size[1] > area[1]:
            close()
        bands.append((page, y))
        y += page.size[1] + 10.0
    close()
    return out


def _stack(bands: list, path: Path) -> Page:
    sheet = Sheetful()
    for page, down in bands:
        sheet.place(page.path, 0.0, -down)
        sheet.where.update({k: (x, y - down, a, b) for k, (x, y, a, b) in page.where.items()})
        sheet.stories += page.stories
    return sheet.save(path, "")


def wall_pages(walls: list[dict], folder: Path, area, scale: float = 50.0) -> list[Page]:
    """``walls``: the dicts sdt ``wall_schedule.write_wall_schedule`` takes (name, stories from the top). Cut by
    walls across the sheets and by stories down them."""
    from design.concrete.wall_schedule import write_wall_schedule

    def draw(part, stories) -> Page:
        cut = [{**w, "stories": [s for s in w["stories"] if str(s["story"]) in stories]} for w in part]
        cut = [w for w in cut if w["stories"]]
        title = f"WALL SCHEDULE - {part[0]['name']}" + (f" TO {part[-1]['name']}" if len(part) > 1 else "")
        page = table_page(lambda p: write_wall_schedule(p, cut, scale), folder, f"wall schedule {len(out) + 1}",
                          f"{title}, {', '.join(stories[::-1])}", area)
        texts = _texts(page)
        level = {t.dxf.text: _at(t).y for t in texts}
        for wall in cut:
            x = next(_at(t).x for t in texts if t.dxf.text == wall["name"])
            column = [t for t in texts if abs(_at(t).x - x) < 1.0 and t.dxf.text != wall["name"]]
            for name in (str(s["story"]) for s in wall["stories"]):       # its thickness, beside the story
                if name in level and column:
                    page.where[f"{wall['name']} {name}"] = _spot(min(column, key=lambda t: abs(_at(t).y - level[name])))
        return page

    out, rest = [], list(walls)
    while rest:
        count, order = len(rest), list(dict.fromkeys(str(s["story"]) for w in rest for s in w["stories"]))
        down = len(order)
        while True:
            page = draw(rest[:count], order[:down])
            if count > 1 and page.size[0] > area[0]:
                count = max(1, min(count - 1, int(count * area[0] / page.size[0])))
            elif down > 1 and page.size[1] > area[1]:
                down = max(1, min(down - 1, int(down * area[1] / page.size[1])))
            else:
                break
        part, rest = rest[:count], rest[count:]
        out.append(page)
        for n in range(down, len(order), down):
            if any(str(s["story"]) in order[n:n + down] for w in part for s in w["stories"]):
                out.append(draw(part, order[n:n + down]))
    return out


STEEL_COLUMNS = (("MARK", 30.0), ("SHAPE", 40.0), ("STEEL", 20.0), ("LENGTH", 20.0), ("ENDS", 34.0), ("COMP", 18.0), ("TENS", 18.0),
                 ("V2", 18.0), ("V3", 18.0), ("M3", 20.0), ("M2", 20.0), ("TORS", 18.0))


def _end(release: str) -> str:
    return "PINNED" if "M3" in release and "M2" in release else "PINNED (M3)" if "M3" in release else "FIXED"


def steel_pages(steel, building, folder: Path, area: tuple[float, float], order: list[str]) -> list[Page]:
    """The steel members of every floor with the largest end forces their connections are designed for, then the forces that
    NSCP Part 2A asks of the connections of the seismic frames."""
    from utilities.ordering import natural_key

    peak = {}
    for name, d in steel.demands.items():
        f = d.forces[:, [0, -1]] / [1e3, 1e3, 1e3, 1e6, 1e6, 1e6]
        peak[name] = [max(-f[..., 0].min(), 0.0), max(f[..., 0].max(), 0.0), *(abs(f[..., k]).max() for k in (1, 2, 5, 4)),
                      (abs(d.torque[0]) + d.torque[1])[:, [0, -1]].max() / 1e6]

    def cells(name) -> list:
        d, f = steel.demands[name], building.frames[name]
        s, ends = building.sections[d.section], (_end(f.release_i), _end(f.release_j))
        return [name, s.shape.name, s.material, f"{d.length:.0f}", ends[0] if ends[0] == ends[1] else " / ".join(ends),
                *(f"{v:.0f}" if v >= 0.5 else "-" for v in peak[name])]
    blocks = []
    for story in order:
        for kind, label in (("column", "STEEL COLUMN"), ("beam", "STEEL BEAM"), ("brace", "STEEL BRACE")):
            names = sorted((n for n, d in steel.demands.items() if d.story == story and d.kind == kind and not d.truss), key=natural_key)
            blocks.append((story, f"{story} {label} SCHEDULE", [cells(n) for n in names]))
    pages = _tables(blocks, STEEL_COLUMNS, 5, "END FORCES, LRFD (kN, kN-m)", folder, area, "steel schedule", "STEEL MEMBER SCHEDULE")
    if building.trusses:
        blocks = [(story, f"{story} TRUSS MEMBER SCHEDULE", [_truss_cells(steel, building, n) for t in sorted(
            building.trusses.values(), key=lambda t: natural_key(t.name)) if t.story == story for n in t.names]) for story in order]
        pages += _tables(blocks, TRUSS_COLUMNS, 5, "LARGEST FORCES, LRFD (kN, kN-m)", folder, area, "truss schedule", "TRUSS MEMBER SCHEDULE")
    t = steel.connections
    if t is not None and len(t):
        blocks = [(story, f"{story} SEISMIC CONNECTION FORCES", _connections(t[t["Story"] == story], building)) for story in order]
        pages += _tables(blocks, CONNECTION_COLUMNS, 3, "REQUIRED STRENGTH, LRFD (kN, kN-m)", folder, area, "steel connections",
                         "SEISMIC CONNECTION FORCES")
    return pages


TRUSS_COLUMNS = (("MARK", 30.0), ("SHAPE", 44.0), ("STEEL", 20.0), ("LENGTH", 20.0), ("FILLERS", 34.0), ("COMP", 20.0), ("TENS", 20.0),
                 ("V2", 18.0), ("M3", 18.0))


def _truss_cells(steel, building, name: str) -> list:
    """A truss member with the largest forces along it: the axial force of a chord is largest at the middle of the truss."""
    d, c = steel.demands[name], steel.checks[name]
    s, F = building.sections[d.section], d.forces
    q = c.values.get("stitches")
    fillers = "-" if q is None else "NONE" if not q["n"] else f"{q['n']} PER PANEL" if d.kind == "beam" else f"{q['n']} AT {q['a']:.0f}"
    forces = max(-F[..., 0].min(), 0.0) / 1e3, max(F[..., 0].max(), 0.0) / 1e3, abs(F[..., 1]).max() / 1e3, abs(F[..., 5]).max() / 1e6
    return [name, s.shape.name, s.material, f"{d.length:.0f}", fillers, *(f"{v:.0f}" if v >= 0.5 else "-" for v in forces)]


CONNECTION_COLUMNS = (("MARK", 30.0), ("SHAPE", 40.0), ("AT", 26.0), ("TENS", 20.0), ("COMP", 20.0), ("SHEAR", 20.0), ("M3", 20.0),
                      ("M2", 20.0), ("NSCP", 24.0))


def _connections(t: pd.DataFrame, building) -> list[list]:
    """Rows of the connection forces; two ends that ask the same become one row."""
    out: list[list] = []
    for r in t.to_dict("records"):
        forces = ["-" if r[k] is None or r[k] != r[k] or abs(r[k]) < 0.5 else f"{r[k]:.0f}" for k in (
            "Tension (kN)", "Compression (kN)", "Shear (kN)", "M3 (kN-m)", "M2 (kN-m)")]
        clause = re.search(r"NSCP ([0-9.]+)", str(r["Rule"]))
        row = [r["Member"], building.sections[r["Section"]].shape.name, r["Place"], *forces, clause.group(1) if clause else "-"]
        if out and out[-1][0] == row[0] and out[-1][3:] == row[3:]:
            out[-1][2] = "both ends"
        else:
            out.append(row)
    return out


def _tables(blocks: list[tuple], columns: tuple, free: int, group: str, folder: Path, area: tuple[float, float], file: str,
            title: str) -> list[Page]:
    """Tables that flow down the columns of the sheets. ``blocks``: (story, heading, rows of texts, the mark first); the columns
    from ``free`` on stand under the heading ``group``."""
    from ezdxf.enums import TextEntityAlignment

    row, gap, width = 7.0, 12.0, sum(w for _, w in columns)
    across = max(1, int((area[0] + gap) // (width + gap)))
    pages, sheet, column, y = [], None, 0, 0.0
    for story, heading, rows in blocks:
        started = False
        while rows:
            room = int((area[1] + y - HEADING) // row) - 2
            if sheet is None or room < min(3, len(rows)):
                column, y = column + 1, 0.0
                if sheet is None or column >= across:
                    sheet, column = Sheetful(), 0
                    pages.append(sheet)
                continue
            part, rows = rows[:room], rows[room:]
            x0, top = column * (width + gap), y - HEADING
            sheet.heading(heading + (" (CONT.)" if started else ""), x0, top)
            if story not in sheet.stories:
                sheet.stories.append(story)

            def put(text, x, wide, line, middle=row / 2, height=2.5):
                t = sheet.msp.add_text(text, height=height, dxfattribs={
                    "layer": sheet.ecc.layer("text"), "style": sheet.ecc.TEXT_STYLE,
                    "width": WIDTH_FACTOR * min(1.0, 0.92 * wide / (0.95 * WIDTH_FACTOR * height * max(len(text), 1)))})
                t.set_placement((x + wide / 2, line - middle), align=TextEntityAlignment.MIDDLE_CENTER)
                return t

            x = x0
            for k, (name, wide) in enumerate(columns):
                if k < free:
                    put(name, x, wide, top, row)
                else:
                    put(name, x, wide, top - row)
                x += wide
            start = x0 + sum(w for _, w in columns[:free])
            put(group, start, x0 + width - start, top)
            for n, cells in enumerate(part):
                line, x = top - (n + 2) * row, x0
                for k, (text, (_, wide)) in enumerate(zip(cells, columns)):
                    t = put(str(text).upper(), x, wide, line)
                    if k == 0:
                        sheet.where.setdefault(cells[0], (_at(t).x, _at(t).y, min(wide, 0.95 * WIDTH_FACTOR * 2.5 * len(cells[0])) / 2, 1.5))
                    x += wide
            low, thin = top - (len(part) + 2) * row, {"layer": sheet.ecc.layer("symbols")}
            thick = {"layer": sheet.ecc.layer("schedule")}
            sheet.msp.add_lwpolyline([(x0, top), (x0 + width, top), (x0 + width, low), (x0, low)], close=True, dxfattribs=thick)
            sheet.msp.add_line((x0, top - 2 * row), (x0 + width, top - 2 * row), dxfattribs=thick)
            sheet.msp.add_line((start, top - row), (x0 + width, top - row), dxfattribs=thin)
            for n in range(1, len(part)):
                sheet.msp.add_line((x0, top - (n + 2) * row), (x0 + width, top - (n + 2) * row), dxfattribs=thin)
            x = x0
            for k, (_, wide) in enumerate(columns[:-1]):
                x += wide
                sheet.msp.add_line((x, top if k < free else top - row), (x, low), dxfattribs=thin)
            y = low - 4.0
            started = True
    return [sheet.save(folder / f"{file} {n + 1}.dxf", f"{title} - " + ", ".join(sheet.stories)) for n, sheet in enumerate(pages)]
