"""Elevations of the steel frames that carry the earthquake, as line diagrams at paper size: members, marks, sections, braces and
moment connections (NSCP 518 asks the drawings to show the seismic load resisting system)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from osd.drawings.schedules import HEADING, WIDTH_FACTOR, Page, Sheetful

SCALES = (50, 75, 100, 125, 150, 200, 250, 300, 400)
SIDE, ABOVE, GAP = 22.0, 14.0, 10.0           # mm of paper left of a frame, over it, and between frames
NEAR = 50.0                                   # mm: members this close to a plane are in it


def frame_planes(steel, building) -> list[dict]:
    """The vertical planes with braces or moment connections of the steel frames, and the members in each."""
    b, planes = building, []
    for name, d in steel.demands.items():
        f = b.frames[name]
        if not d.role or f.kind == "column" or f.kind == "beam" and not (d.role.moment and d.role.hinge):
            continue
        u = np.subtract(f.j, f.i)[:2]
        u = u / np.linalg.norm(u)
        u = u if u[0] > 1e-6 or abs(u[0]) <= 1e-6 and u[1] > 0 else -u
        offset = float(np.dot(f.i[:2], (-u[1], u[0])))
        plane = next((p for p in planes if abs(float(p["u"] @ u)) > 0.9999 and abs(p["offset"] - offset) <= NEAR), None)
        if plane is None:
            planes.append(plane := {"u": u, "offset": offset, "kinds": set()})
        plane["kinds"].add(d.role.braced if f.kind == "brace" else d.role.moment)
    for p in planes:
        across = np.array([-p["u"][1], p["u"][0]])
        own = [f for f in b.frames.values() if all(abs(float(np.dot(q[:2], across)) - p["offset"]) <= NEAR for q in (f.i, f.j))]
        columns = [f for f in own if f.kind == "column"]
        p["members"] = [f for f in own if f.kind != "beam" or not f.path]
        s = [float(np.dot(q[:2], p["u"])) for f in own for q in (f.i, f.j)]
        p["span"], p["columns"] = (min(s), max(s)), columns
        p["name"] = _grid_name(b, p)
    return sorted(planes, key=lambda p: (abs(p["u"][1]) > 0.7, -p["offset"] if abs(p["u"][1]) > 0.7 else p["offset"]))


def _grid_name(b, plane) -> str:
    u, offset = plane["u"], plane["offset"]
    axis, value = ("y", offset) if abs(u[0]) > 0.9999 else ("x", -offset) if abs(u[1]) > 0.9999 else ("", 0.0)
    return next((str(n) for n, v in b.grids.get(axis, {}).items() if abs(v - value) <= NEAR), "")


def elevation_pages(steel, building, folder: Path, area: tuple[float, float]) -> list[Page]:
    planes = frame_planes(steel, building)
    if not planes:
        return []
    b = building
    base = b.base
    tall = max(s.elevation for s in b.stories) - base
    wide = max(p["span"][1] - p["span"][0] for p in planes)
    head = HEADING + ABOVE
    scale = next((s for s in SCALES if wide / s + SIDE + GAP <= area[0] and tall / s + head + GAP <= area[1]), SCALES[-1])
    pages, x, y, low = [], 0.0, 0.0, 0.0
    sheet = None
    for p in planes:
        w, h = (p["span"][1] - p["span"][0]) / scale + SIDE + GAP, tall / scale + head + GAP
        if sheet is None or x + w > area[0] and -(low - h) > area[1]:
            sheet, x, y, low = Sheetful(), 0.0, 0.0, 0.0
            pages.append(sheet)
        elif x + w > area[0]:
            x, y = 0.0, low
        _elevation(sheet, steel, b, p, x + SIDE, y - head - tall / scale, scale)
        low = min(low, y - h)
        x += w
    many = len(pages) > 1
    return [s.save(folder / f"steel elevations {n + 1}.dxf", "STEEL FRAME ELEVATIONS" + (f" {n + 1}" if many else "")) for n, s in enumerate(pages)]


def _elevation(sheet, steel, b, plane, x0: float, y0: float, scale: float) -> None:
    from ezdxf.enums import TextEntityAlignment as Align

    ecc, msp, u, base = sheet.ecc, sheet.msp, plane["u"], b.base

    def at(q) -> tuple[float, float]:
        return x0 + (float(np.dot(q[:2], u)) - plane["span"][0]) / scale, y0 + (q[2] - base) / scale

    def text(words, where, turn=0.0, height=2.5, role="text", fit=None, align=Align.MIDDLE_CENTER):
        factor = WIDTH_FACTOR if fit is None else WIDTH_FACTOR * min(1.0, fit / (0.95 * WIDTH_FACTOR * height * max(len(words), 1)))
        msp.add_text(words, height=height, dxfattribs={"layer": ecc.layer(role), "style": ecc.TEXT_STYLE, "width": factor, "rotation": turn}
                     ).set_placement(where, align=align)

    right = x0 + (plane["span"][1] - plane["span"][0]) / scale
    top = y0 + (max(s.elevation for s in b.stories) - base) / scale
    kinds = {"SMRF": "SPECIAL MOMENT FRAME (SMRF)", "OMRF": "ORDINARY MOMENT FRAME (OMRF)", "SCBF": "SPECIAL CONCENTRICALLY BRACED FRAME (SCBF)",
             "OCBF": "ORDINARY CONCENTRICALLY BRACED FRAME (OCBF)"}
    sheet.heading((f"GRID {plane['name']}: " if plane["name"] else "") + " AND ".join(kinds[k] for k in sorted(plane["kinds"])),
                  x0 - SIDE, top + ABOVE)
    for name, z in [("BASE", base), *((s.name, s.elevation) for s in b.stories)]:
        level = y0 + (z - base) / scale
        msp.add_line((x0 - SIDE + 1, level), (x0 - 3, level), dxfattribs={"layer": ecc.layer("symbols")})
        text(str(name), (x0 - SIDE + 1.5, level + 2.0), fit=16.0, align=Align.MIDDLE_LEFT)
    axis = "x" if abs(u[0]) > 0.9999 else "y" if abs(u[1]) > 0.9999 else ""
    for name, v in b.grids.get(axis, {}).items():
        s = x0 + (v - plane["span"][0]) / scale
        if x0 - 0.1 <= s <= right + 0.1:
            msp.add_line((s, top + 1.5), (s, top + 4.0), dxfattribs={"layer": ecc.layer("grid")})
            msp.add_circle((s, top + 8.0), 4.0, dxfattribs={"layer": ecc.layer("symbols")})
            text(str(name), (s, top + 8.0), fit=6.0)
    for f in plane["members"]:
        p, q = sorted((at(f.i), at(f.j)))
        s = b.sections[f.section]
        role = "columns" if f.kind == "column" else "girders"
        msp.add_line(p, q, dxfattribs={"layer": ecc.layer(role), "linetype": "Continuous"})
        long, turn = math.dist(p, q), math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
        words = f"{f.name} {s.shape.name}" if s.steel else f"{f.name} {f.section}"
        height, room = 2.5, long - 6.0
        if f.kind == "column":
            turn, middle = 90.0, (p[0] - 2.4, (p[1] + q[1]) / 2)
        elif f.kind == "beam":
            met = steel.demands.get(f.name)
            part = 0.25 if met is not None and met.role and met.role.chevrons else 0.5             # clear of the braces at its middle
            middle, room = (p[0] + part * (q[0] - p[0]), p[1] + part * (q[1] - p[1]) + 2.4), 2 * part * long - 6.0
        else:                                           # on the lower third: braces cross at the middle
            t = 0.33 if q[1] > p[1] else 0.67
            n = math.radians(turn)
            middle = (p[0] + t * (q[0] - p[0]) - 2.4 * math.sin(n), p[1] + t * (q[1] - p[1]) + 2.4 * math.cos(n))
            room = 0.62 * long
        text(words.upper(), middle, turn, height, fit=room)
        d = steel.demands.get(f.name)
        if d is not None:
            half = min(room, 0.95 * WIDTH_FACTOR * height * len(words)) / 2
            n = math.radians(turn)
            sheet.where.setdefault(f.name, (*middle, abs(half * math.cos(n)) + 1.5 * abs(math.sin(n)), abs(half * math.sin(n)) + 1.5 * abs(math.cos(n))))
        if f.kind == "beam" and d is not None and d.role and d.role.hinge:
            for end in d.role.hinge["face"]:                             # a moment connection: a filled triangle
                c, away = (at(f.i), at(f.j)) if end == 0 else (at(f.j), at(f.i))
                way = 1.0 if away[0] > c[0] else -1.0
                points = [(c[0], c[1] + 1.5), (c[0], c[1] - 1.5), (c[0] + way * 3.0, c[1])]
                msp.add_solid([*points, points[-1]], dxfattribs={"layer": ecc.layer("symbols")})


__all__ = ["elevation_pages", "frame_planes"]
