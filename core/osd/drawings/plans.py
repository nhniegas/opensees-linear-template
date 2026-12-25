"""Framing plans: our ``Building`` as the plain plan data of sdt, one DXF per floor in model coordinates."""
from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

from osd import paths  # noqa: F401 - puts the sdt copy on the path

SCALES = (50, 75, 100, 150, 200, 250, 300)
MARGIN = 40.0            # mm on paper from the plan to the far side of the grid bubbles
TITLE = 45.0             # mm on paper under the plan for its title


PIECE = "~"          # between the name of a curved beam and the number of its piece
JOIN = ", "            # between the marks of beams that lie over each other in plan
STEEL = "S-WF"           # wide-flange members in plan, drafting standard


def _joint(p) -> str:
    return ",".join(str(round(c)) for c in p)


def column_mark(name: str) -> str:
    """The mark of a column, the same on the plan and in the schedule: ``GF-C1A`` and ``2F - C1A`` are C1A, and
    ``2GC-1`` is C1. The name after its level is kept whole: sdt's schedule reads only its end, which makes both
    ``2-CC1`` and ``2-C1`` C1."""
    from design.concrete.columns.tables import _common_column_mark
    from etabs_api.workflows import framing_plans

    text = re.sub(r"\s*-\s*", "-", str(name).strip())
    mark = framing_plans.column_mark(text)
    return str(_common_column_mark(text)) if mark[:1].isdigit() else mark


def floor_plans(b, stories: list[str] | None = None) -> list:
    """The floors that have members, lowest first, as sdt ``FloorPlan``s."""
    from etabs_api.workflows.framing_plans import FloorPlan, PlanBeam, PlanColumn, PlanWall

    def column(f, end) -> PlanColumn:
        s = b.sections[f.section]
        bottom, top = sorted((f.i, f.j), key=lambda p: p[2])
        x, y, _ = top if end == "top" else bottom
        return PlanColumn(f.name, x, y, s.depth if s.circular else s.width, s.depth, f.angle, s.circular,
                          _joint(top), _joint(bottom))

    out = []
    columns = [f for f in b.frames.values() if f.kind == "column"]
    for story in b.stories:
        floor = FloorPlan(story.name, story.elevation)
        floor.columns = [column(f, "top") for f in columns if f.story == story.name]
        below = {c.top for c in floor.columns}
        level = [column(f, "bottom") for f in columns if abs(min(f.i[2], f.j[2]) - story.elevation) < 1.0]
        floor.columns_above = [c for c in level if c.bottom not in below]
        supports = below | {c.bottom for c in floor.columns_above}
        for t in b.trusses.values():                 # a truss is one line with its name
            if t.story == story.name:
                (x1, y1, _), (x2, y2, _) = t.ends
                i, j = (_joint(p) for p in t.ends)
                wide = max(b.sections[b.frames[n].section].width for n in t.members[t.bearing])
                floor.beams.append(PlanBeam(t.name, x1, y1, x2, y2, wide, i, j, girder=i in supports or j in supports))
        for f in b.frames.values():
            if f.kind == "beam" and f.story == story.name and not f.truss:
                s, i, j = b.sections[f.section], _joint(f.i), _joint(f.j)
                if f.curved == "plan":              # sdt draws straight beams: one for each piece, see _curves
                    ends = [_joint(p) for p in f.points]
                    floor.beams += [PlanBeam(f"{f.name}{PIECE}{k}", *p[:2], *q[:2], 0.0 if s.circular else s.width, ends[k],
                                             ends[k + 1], girder=i in supports or j in supports)
                                    for k, (p, q, *_) in enumerate(f.pieces)]
                    continue
                floor.beams.append(PlanBeam(f.name, *f.i[:2], *f.j[:2], 0.0 if s.circular and not s.steel else s.width, i, j,
                                            girder=i in supports or j in supports))
        floor.beams = _stacked(b, floor.beams)
        floor.walls = [PlanWall(w.name, *w.a, *w.b, w.thickness) for w in b.walls.values() if w.story == story.name]
        if (floor.beams or floor.columns or floor.walls) and (not stories or story.name in stories):
            out.append(floor)
    return out


def _stacked(b, beams: list) -> list:
    """Beams of a story that lie over each other in plan, as a purlin over a strut, are one line with all their marks, the highest first."""
    groups: dict[tuple, list] = {}
    for f in beams:
        groups.setdefault(tuple(sorted(((round(f.x1), round(f.y1)), (round(f.x2), round(f.y2))))), []).append(f)
    out = []
    for own in groups.values():
        keep = max(own, key=lambda f: f.width)
        if len(own) > 1:
            high = {f.name: max(b.frames[f.name].i[2], b.frames[f.name].j[2]) if f.name in b.frames else b.level(b.trusses[f.name].story)
                    for f in own if PIECE not in f.name}
            if len(high) == len(own):
                keep = replace(keep, name=JOIN.join(sorted(high, key=lambda n: -high[n])))
        out.append(keep)
    return out


def plan_grids(b, more: list[dict] | None = None) -> list:
    """The grid lines of the building, and those of ``drawings.yaml`` (label, x1, y1, x2, y2)."""
    from etabs_api.workflows.framing_plans import PlanGrid

    far = 1e6
    out = [PlanGrid(str(n), x, -far, x, far) for n, x in b.grids["x"].items()]
    out += [PlanGrid(str(n), -far, y, far, y) for n, y in b.grids["y"].items()]
    for g in more or []:
        out.append(PlanGrid(str(g["label"]), *(float(g[k]) for k in ("x1", "y1", "x2", "y2"))))
    return out


def fit_scale(box, width: float, height: float) -> float:
    """The largest usual scale at which the plan, its bubbles and its title fit in ``width`` x ``height`` mm."""
    for scale in SCALES:
        if (box[2] - box[0]) / scale + 2 * MARGIN <= width and \
                (box[3] - box[1]) / scale + 2 * MARGIN + TITLE <= height:
            return float(scale)
    return float(SCALES[-1])


def slab_note(b, story: str) -> str:
    """``SLAB: 125 mm THICK``, or the thicknesses there are."""
    thick = sorted({round(s.thickness) for s in b.slabs.values() if s.story == story and not s.opening})
    if not thick:
        return ""
    if len(thick) == 1:
        return f"SLAB: {thick[0]} mm THICK UNLESS NOTED."
    return "SLAB THICKNESS: SEE THE SLAB MARKS (" + ", ".join(f"{t} mm" for t in thick) + ")."


def write_plan(b, floor, grids, box, path: Path, scale: float, dimensions: bool = True, slabs=None,
               clouded=(), walls: dict | None = None) -> dict:
    """One floor drawn by sdt, then the slab edges and openings our model has. The marks of the ``clouded``
    members stand clear of the cloud. ``walls``: the mark of each wall panel. Returns where each member is:
    name -> (x, y, half width, half height)."""
    import ezdxf
    from etabs_api.workflows.framing_plans import PlanOptions, column_outline, write_framing_plans

    if slabs:
        floor.slabs = [p for p in slabs if str(p.get("story")) == floor.story]
    write_framing_plans([floor], grids, str(path), PlanOptions(dimensions=dimensions, scale=scale))
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    _slab_lines(doc, msp, b, floor, scale)
    _steel(doc, msp, b, floor)
    _braces(doc, msp, b, floor, scale)
    _curves(msp, b, floor)
    _plain_lines(msp)
    openings = [s.outline for s in b.slabs.values() if s.story == floor.story and s.opening]
    openings += [h for s in b.slabs.values() if s.story == floor.story for h in s.holes if not _covered(b, s, h)]
    _clear_slab_marks(msp, floor, openings, scale)
    _wall_marks(msp, floor, walls or {}, 2.5 * scale)
    _clear_names(msp, floor, set((walls or {}).values()))
    _clear_marks(msp, floor, scale, set(clouded) | {f.name for f in floor.beams if set(f.name.split(JOIN)) & set(clouded)})
    _clear_dimensions(msp, scale)
    doc.saveas(path)

    where = {}
    for c in floor.columns:
        corners = column_outline(c)
        half = (c.depth / 2, c.depth / 2) if c.circular else (max(abs(x - c.x) for x, _ in corners),
                                                              max(abs(y - c.y) for _, y in corners))
        where[c.name] = (c.x, c.y, *half)
    names = {_whole(f.name) for f in floor.beams}
    for t in msp.query("TEXT"):
        if t.dxf.text in names:
            p = t.dxf.align_point if t.dxf.hasattr("align_point") else t.dxf.insert
            half = 0.45 * t.dxf.height * len(t.dxf.text)
            turn = math.radians(t.dxf.rotation)
            h = 0.6 * t.dxf.height
            for name in t.dxf.text.split(JOIN):
                where[name] = (p.x, p.y, abs(half * math.cos(turn)) + abs(h * math.sin(turn)),
                               abs(half * math.sin(turn)) + abs(h * math.cos(turn)))
    for w in floor.walls:
        where[w.name] = ((w.x1 + w.x2) / 2, (w.y1 + w.y2) / 2, abs(w.x2 - w.x1) / 2 + w.thickness / 2,
                         abs(w.y2 - w.y1) / 2 + w.thickness / 2)
    return where


def _slab_lines(doc, msp, b, floor, scale: float) -> None:
    """Slab edges that no beam covers, and openings with a cross."""
    from shapely import LineString, Polygon, union_all
    from utilities import ecc_drafting as ecc

    ecc.setup(doc, ["concrete", "symbol_lines", "text"])
    doc.header["$LTSCALE"], doc.header["$PSLTSCALE"] = 10.0 * scale, 0       # as sdt leaves its plans
    slabs = [s for s in b.slabs.values() if s.story == floor.story]
    if not any(not s.opening for s in slabs):
        return
    covered = union_all([LineString([(f.x1, f.y1), (f.x2, f.y2)]).buffer(max(f.width, 100.0) / 2 + 1.0)
                         for f in floor.beams] or [LineString()])
    whole = union_all([Polygon(s.outline).buffer(0).difference(union_all([Polygon(h).buffer(0) for h in s.holes]))
                       for s in slabs if not s.opening])
    edges = whole.boundary.difference(covered)
    for line in getattr(edges, "geoms", [edges]):
        if line.length > 300.0:
            msp.add_lwpolyline(list(line.coords), dxfattribs={"layer": ecc.layer("concrete")})
    outlines = [s.outline for s in slabs if s.opening] + [h for s in slabs for h in s.holes if not _covered(b, s, h)]
    for outline in outlines:
        x0, y0, x1, y1 = Polygon(outline).bounds
        style = {"layer": ecc.layer("symbol_lines")}
        msp.add_lwpolyline(outline, close=True, dxfattribs=style)
        if len(outline) == 4:
            for k in (0, 1):
                msp.add_line(outline[k], outline[k + 2], dxfattribs=style)
        else:
            msp.add_line((x0, y0), (x1, y1), dxfattribs=style)


def _covered(b, slab, hole) -> bool:
    """Another slab of the floor fills this hole: it is no opening."""
    from shapely import Polygon, union_all

    others = union_all([Polygon(s.outline).buffer(1.0) for s in b.slabs.values()
                        if s.story == slab.story and not s.opening and s is not slab])
    shape = Polygon(hole).buffer(0)
    return shape.intersection(others).area > 0.99 * shape.area


def _whole(name: str) -> str:
    return name.split(PIECE)[0]


def _drawn(msp, floor) -> list:
    """The beams of the floor with the multiline sdt drew for each."""
    from etabs_api.workflows.framing_plans import beam_end_cuts, trimmed_ends

    cuts = beam_end_cuts(floor)
    drawn = [f for f in floor.beams if f.width > 0 and trimmed_ends(f, (cuts[f.name][0][0], cuts[f.name][1][0]))]
    lines = list(msp.query("MLINE"))
    if len(lines) != len(drawn):
        raise RuntimeError(f"{floor.story}: {len(lines)} beams on the plan, {len(drawn)} expected")
    return list(zip(drawn, lines))


def _steel(doc, msp, b, floor) -> None:
    """Steel beams go to the layer of the office for them, and a column of an I-shape is drawn as one."""
    from osd.viz.geometry import plan_ring

    own = {f.name for f in b.frames.values() if b.sections[f.section].steel} | set(b.trusses)
    if not own:
        return
    if STEEL not in doc.layers:
        doc.layers.add(STEEL, color=2, linetype="HIDDEN" if "HIDDEN" in doc.linetypes else "Continuous")
    steel = {f.name for f in floor.beams if set(_whole(f.name).split(JOIN)) <= own}
    if steel:
        for f, line in _drawn(msp, floor):
            if f.name in steel:
                line.dxf.layer = STEEL
    for c in floor.columns:
        if c.name not in own or not b.sections[b.frames[c.name].section].shape.kind == "I":
            continue
        ring = [tuple(p) for p in plan_ring(b, b.frames[c.name])]
        for e in msp.query('LWPOLYLINE[layer=="S-COLS"]'):
            points = [p[:2] for p in e.get_points("xy")]
            if len(points) == 4 and math.dist([sum(v) / 4 for v in zip(*points)], (c.x, c.y)) < 1.0:
                e.set_points(ring, format="xy")
        for e in msp.query('HATCH[layer=="S-COLS"]'):
            for path in e.paths.paths:
                points = [p[:2] for p in getattr(path, "vertices", ())]
                if len(points) == 4 and math.dist([sum(v) / 4 for v in zip(*points)], (c.x, c.y)) < 1.0:
                    path.set_vertices([(x, y, 0.0) for x, y in ring], is_closed=True)


def _braces(doc, msp, b, floor, scale: float) -> None:
    """The braces below the floor: a hidden line beside the beam over them, on the side away from the mark of the beam.
    Braces that lie over each other in plan share one line and one mark."""
    from ezdxf.enums import TextEntityAlignment
    from utilities import ecc_drafting as ecc

    bays: dict[tuple, list[str]] = {}
    for f in b.frames.values():
        if f.kind == "brace" and f.story == floor.story and not f.truss:
            bays.setdefault(tuple(sorted((tuple(round(v) for v in f.i[:2]), tuple(round(v) for v in f.j[:2])))), []).append(f.name)
    if bays and STEEL not in doc.layers:
        doc.layers.add(STEEL, color=2, linetype="HIDDEN" if "HIDDEN" in doc.linetypes else "Continuous")
    for (p, q), names in bays.items():
        long = math.dist(p, q)
        if long < 1.0:
            continue
        ux, uy = (q[0] - p[0]) / long, (q[1] - p[1]) / long
        nx, ny = (uy, -ux) if ux > 1e-6 or uy > 0 else (-uy, ux)                    # below the line, or to its right
        beside = max((g.width / 2 for g in floor.beams if max(_off(z, (g.x1, g.y1), (g.x2, g.y2)) for z in (p, q)) < 50.0), default=0.0)
        away, trim, height = beside + 2.0 * scale, min(0.08 * long, 6.0 * scale), 2.5 * scale
        msp.add_line((p[0] + nx * away + ux * trim, p[1] + ny * away + uy * trim), (q[0] + nx * away - ux * trim, q[1] + ny * away - uy * trim),
                     dxfattribs={"layer": STEEL})
        out, mark, turn = away + 2.4 * scale, ", ".join(sorted(names)), math.degrees(math.atan2(uy, ux))
        # clear of the beams that frame into the middle of the bay
        at = 0.5 if len(names) == 1 and long < 0.6 * _bay(floor, p, q) else 0.3
        msp.add_text(mark, height=height, dxfattribs={"layer": ecc.layer("text"), "style": ecc.TEXT_STYLE,
                                                      "rotation": turn + 180.0 if turn <= -90.0 + 1e-6 else turn,
                                                      "width": 0.85 * min(1.0, 0.55 * long / (0.95 * 0.85 * height * len(mark)))}
                     ).set_placement((p[0] + at * (q[0] - p[0]) + nx * out, p[1] + at * (q[1] - p[1]) + ny * out),
                                     align=TextEntityAlignment.MIDDLE_CENTER)


def _bay(floor, p, q) -> float:
    """Length of the beam over a brace."""
    return max((math.dist((g.x1, g.y1), (g.x2, g.y2)) for g in floor.beams
                if max(_off(z, (g.x1, g.y1), (g.x2, g.y2)) for z in (p, q)) < 50.0), default=math.dist(p, q))


def _off(z, a, b) -> float:
    """How far a plan point is from the line through two others."""
    long = max(math.dist(a, b), 1e-9)
    return abs((z[0] - a[0]) * (b[1] - a[1]) - (z[1] - a[1]) * (b[0] - a[0])) / long


def _curves(msp, b, floor) -> None:
    """The straight pieces sdt drew of a beam curved in plan become its two edges, with one mark outside the bend."""
    import numpy as np
    from etabs_api.workflows.framing_plans import column_outline
    from ezdxf.enums import TextEntityAlignment
    from shapely import LineString, Point, Polygon, union_all

    names = {_whole(f.name) for f in floor.beams if PIECE in f.name}
    if not names:
        return
    columns = [Point(c.x, c.y).buffer(c.depth / 2) if c.circular else Polygon(column_outline(c))
               for c in [*floor.columns, *floor.columns_above]]
    layers = {}
    for f, line in _drawn(msp, floor):
        if PIECE in f.name:
            layers[_whole(f.name)] = line.dxf.layer
            msp.delete_entity(line)
    marks = {t.dxf.text: t for t in msp.query("TEXT") if PIECE in t.dxf.text}
    for name in names:
        f = b.frames[name]
        middle, half = LineString([p[:2] for p in f.points]), b.sections[f.section].width / 2
        stop = list(columns)
        for g in floor.beams:                           # a girder that one of its ends lands on
            q = LineString([(g.x1, g.y1), (g.x2, g.y2)])
            if _whole(g.name) != name and any(q.distance(e) < 50.0 < q.project(e) < q.length - 50.0
                                              for e in (Point(f.i[:2]), Point(f.j[:2]))):
                stop.append(q.buffer(g.width / 2, cap_style="flat"))
        if name in layers:
            for side in (half, -half):
                edge = middle.offset_curve(side, join_style="mitre").difference(union_all(stop))
                for part in getattr(edge, "geoms", [edge]):
                    if part.length > 1.0:
                        msp.add_lwpolyline(list(part.coords), dxfattribs={"layer": layers[name]})
        own = sorted((t for n, t in marks.items() if _whole(n) == name), key=lambda t: int(t.dxf.text.split(PIECE)[1]))
        keep = own[len(own) // 2]
        for t in own:
            if t is not keep:
                msp.delete_entity(t)
        (x, y), way = (v[:2] for v in f.at(f.length / 2))
        out = np.array([x, y]) - np.add(f.i, f.j)[:2] / 2
        normal = np.array([-way[1], way[0]]) * (1 if np.dot([-way[1], way[0]], out) > 0 else -1)
        turn = math.degrees(math.atan2(way[1], way[0]))
        turn = turn - 180 if turn > 90.01 else turn + 180 if turn <= -89.99 else turn
        keep.dxf.text, keep.dxf.rotation = name, turn
        keep.set_placement(tuple(np.array([x, y]) + normal * (half + 1.3 * keep.dxf.height)), align=TextEntityAlignment.MIDDLE_CENTER)


def _plain_lines(msp) -> None:
    """Beams as two lines each in place of a multiline: the importer that makes the sheets leaves multilines
    out without a word, and the beams with them."""
    for e in list(msp.query("MLINE")):
        for part in e.virtual_entities():
            line = msp.add_line(part.dxf.start, part.dxf.end, dxfattribs={"layer": e.dxf.layer})
            if e.dxf.hasattr("ltscale"):
                line.dxf.ltscale = e.dxf.ltscale
        msp.delete_entity(e)


def _box(t):
    """The room a text takes on the drawing."""
    from shapely import box
    from shapely.affinity import rotate

    p = t.dxf.align_point if t.dxf.hasattr("align_point") else t.dxf.insert
    w, h, name = 0.85 * t.dxf.height * len(t.dxf.text), t.dxf.height, t.get_align_enum().name
    x = p.x - (w / 2 if "CENTER" in name or name == "MIDDLE" else 0)
    y = p.y - (h / 2 if "MIDDLE" in name else 0)
    return rotate(box(x, y, x + w, y + h), t.dxf.rotation, origin=(p.x, p.y))


def _segments(msp) -> list:
    from shapely import LineString

    return [LineString([e.dxf.start.vec2, e.dxf.end.vec2]) for e in msp.query("LINE")] + [
        LineString([*e.get_points("xy"), *(e.get_points("xy")[:1] if e.closed else [])])
        for e in msp.query("LWPOLYLINE") if len(e) > 1]


def _clear_names(msp, floor, walls: set) -> None:
    """The name of a beam or a wall slides along it, off the beams that frame in, openings and other texts."""
    from shapely import STRtree
    from shapely.affinity import translate

    length = {_whole(f.name): math.dist((f.x1, f.y1), (f.x2, f.y2)) for f in floor.beams}
    texts = list(msp.query("TEXT"))
    lines, boxes = _segments(msp), {id(t): _box(t) for t in texts}
    tree = STRtree(lines)
    for t in texts:
        if t.dxf.text not in length and t.dxf.text not in walls:
            continue
        own, turn, h = boxes[id(t)], math.radians(t.dxf.rotation), t.dxf.height
        far = 0.35 * length.get(t.dxf.text, 40.0 * h)
        for k in range(int(2 * far / (0.5 * h)) + 1):
            step = 0.5 * h * ((k + 1) // 2) * (1 if k % 2 else -1)
            dx, dy = step * math.cos(turn), step * math.sin(turn)
            area = translate(own, dx, dy)
            if not any(lines[n].intersects(area) for n in tree.query(area)) \
                    and not any(q.intersects(area) for key, q in boxes.items() if key != id(t)):
                if step:
                    t.translate(dx, dy, 0)
                    boxes[id(t)] = area
                break


def _wall_marks(msp, floor, marks: dict, height: float) -> None:
    """The mark of each wall beside its longest panel of the floor."""
    from ezdxf.enums import TextEntityAlignment
    from utilities import ecc_drafting as ecc

    longest: dict = {}
    for w in floor.walls:
        size = math.dist((w.x1, w.y1), (w.x2, w.y2))
        if w.name in marks and size > longest.get(marks[w.name], (0.0,))[0]:
            longest[marks[w.name]] = (size, w)
    for mark, (_, w) in longest.items():
        turn = math.degrees(math.atan2(w.y2 - w.y1, w.x2 - w.x1)) % 180.0
        turn = turn - 180.0 if turn > 90.0 + 1e-6 else turn
        out = w.thickness / 2 + 0.9 * height
        x = (w.x1 + w.x2) / 2 - out * math.sin(math.radians(turn))
        y = (w.y1 + w.y2) / 2 + out * math.cos(math.radians(turn))
        msp.add_text(mark, height=height, dxfattribs={"layer": ecc.layer("text"), "style": ecc.TEXT_STYLE,
                                                      "rotation": turn}
                     ).set_placement((x, y), align=TextEntityAlignment.MIDDLE_CENTER)


def _clear_slab_marks(msp, floor, openings: list, scale: float) -> None:
    """A slab mark that falls on an opening moves, with its span arrows, to the slab of the same bay."""
    from shapely import LineString, Polygon, unary_union
    from shapely.affinity import translate

    marks = [t for t in msp.query('TEXT[layer=="S-ANNO-SLAB"]')]
    if not marks or not openings:
        return
    holes = unary_union([Polygon(o).buffer(0) for o in openings])
    beams = [LineString([(f.x1, f.y1), (f.x2, f.y2)]) for f in floor.beams]
    beams += [LineString([(w.x1, w.y1), (w.x2, w.y2)]) for w in floor.walls]
    solid = unary_union([holes, *(q.buffer(max(f.width, 100.0) / 2) for q, f in zip(beams, floor.beams))])
    arrows = [(e, LineString([e.dxf.start.vec2, e.dxf.end.vec2])) for e in msp.query('LINE[layer=="S-ANNO-SLAB"]')]
    for t in marks:
        spot = _box(t)
        if not spot.intersects(holes) or not arrows:
            continue
        group = [min(arrows, key=lambda a: a[1].distance(spot))]
        for _ in range(3):                                       # the lines that touch it: the other span, the barbs
            group += [a for a in arrows if a not in group and any(a[1].distance(g[1]) < 1.0 for g in group)]
        shape = unary_union([spot, *(g[1] for g in group)])
        centre, step = shape.centroid, 2.5 * scale
        tries = sorted(((i * step, j * step) for i in range(-24, 25) for j in range(-24, 25)),
                       key=lambda d: math.hypot(*d))
        for dx, dy in tries:
            path = LineString([(centre.x, centre.y), (centre.x + dx, centre.y + dy)])
            room = translate(shape, dx, dy).buffer(0.8 * scale)
            if not room.intersects(solid) and not any(path.intersects(q) for q in beams):
                for e in (t, *(g[0] for g in group)):
                    e.translate(dx, dy, 0)
                break


def _clear_dimensions(msp, scale: float) -> None:
    """The figure of a dimension slides along its line until no grid line runs through it."""
    from ezdxf.math import Vec3

    grids = [(e.dxf.start, e.dxf.end) for e in msp.query('LINE[layer=="S-GRID"]')]
    for dim in msp.query("DIMENSION"):
        block = dim.get_geometry_block()
        texts = [t for t in block if t.dxftype() in ("TEXT", "MTEXT")] if block is not None else []
        if not texts:
            continue
        upright = abs(math.sin(math.radians(dim.dxf.angle))) > 0.5
        axis = 1 if upright else 0
        across = [p[axis] for p, q in grids if abs(p[axis] - q[axis]) < 1.0]
        centre, half = dim.dxf.text_midpoint[axis], 7.0 * scale
        for step in (0, 1, -1, 2, -2, 3, -3):
            at = centre + step * 8.0 * scale
            if all(abs(at - g) > half for g in across):
                break
        else:
            continue
        if step:
            move = Vec3(0, at - centre, 0) if upright else Vec3(at - centre, 0, 0)
            for t in texts:
                t.translate(*move)
            dim.dxf.text_midpoint = Vec3(dim.dxf.text_midpoint) + move
            dim.dxf.dimtype |= 128                          # the place of the figure is ours


def _clear_marks(msp, floor, scale: float, clouded: set) -> None:
    """Column marks move to the corner of the column that no beam mark, beam or grid line uses."""
    from etabs_api.workflows.framing_plans import column_mark as drawn_mark
    from etabs_api.workflows.framing_plans import column_outline
    from ezdxf.enums import TextEntityAlignment
    from shapely import LineString, STRtree, box
    from shapely.affinity import rotate

    def text_box(t):
        p = t.dxf.align_point if t.dxf.hasattr("align_point") else t.dxf.insert
        w, h = 0.8 * t.dxf.height * len(t.dxf.text), t.dxf.height
        return rotate(box(p.x - w / 2, p.y - h / 2, p.x + w / 2, p.y + h / 2), t.dxf.rotation, origin=(p.x, p.y))

    marks = {drawn_mark(c.name): c for c in floor.columns}
    texts = [t for t in msp.query("TEXT")]
    own = [t for t in texts if t.dxf.text in marks and t.get_align_enum().name == "BOTTOM_LEFT"]
    solid = [text_box(t) for t in texts if t not in own]
    solid += [LineString([(f.x1, f.y1), (f.x2, f.y2)]).buffer(f.width / 2, cap_style="flat") for f in floor.beams]
    solid += [LineString([(e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)]) for e in msp.query("LINE")]
    tree = STRtree(solid)
    for t in own:
        c = min((c for c in floor.columns if drawn_mark(c.name) == t.dxf.text),
                key=lambda c: math.dist((c.x, c.y), (t.dxf.align_point.x, t.dxf.align_point.y)))
        corners = [(c.x + a * c.depth / 2, c.y + e * c.depth / 2) for a, e in ((1, 1), (-1, -1))] if c.circular \
            else column_outline(c)
        rx, ry = max(abs(x - c.x) for x, _ in corners), max(abs(y - c.y) for _, y in corners)
        h = t.dxf.height
        w, gap = 0.8 * h * len(t.dxf.text), (3.0 * scale if c.name in clouded else 0.45 * h)
        best = None
        for far in (0.0, 0.6 * h, 1.2 * h):
            for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                x = c.x + sx * (rx + gap + far) - (w if sx < 0 else 0)
                y = c.y + sy * (ry + gap + far) - (h if sy < 0 else 0)
                area = box(x, y, x + w, y + h)
                hits = sum(solid[k].intersection(area.buffer(0.15 * h)).area + solid[k].intersection(area).length
                           for k in tree.query(area.buffer(0.15 * h)))
                if best is None or hits < best[0] - 1e-6:
                    best = (hits, x, y)
        t.set_placement((best[1], best[2]), align=TextEntityAlignment.LEFT)
        t.dxf.text = column_mark(c.name)
