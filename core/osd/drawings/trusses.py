"""Elevations of the steel trusses as line diagrams at paper size: members with their marks and shapes, panels, depths and supports.
Trusses that are the same share one elevation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from osd.drawings.schedules import HEADING, WIDTH_FACTOR, Page, Sheetful

SCALES = (20, 25, 30, 40, 50, 75, 100, 125, 150, 200)
SIDE, BELOW, OVER, GAP = 14.0, 24.0, 8.0, 12.0          # mm of paper beside, under and over a truss, and between trusses
OUTER = 5.0                                             # from an outer face of the truss to the marks of its chords


def alike(b, t) -> tuple:
    """What two trusses must share to be drawn as one."""
    z, (a, e) = b.level(t.story), t.ends
    u = np.subtract(e, a)[:2] / t.span

    def flat(p) -> tuple:
        return round(float(np.subtract(p[:2], a[:2]) @ u)), round(p[2] - z)
    return tuple((n[len(t.name):], b.frames[n].section, flat(b.frames[n].i), flat(b.frames[n].j)) for n in t.names)


def truss_pages(steel, building, folder: Path, area: tuple[float, float], stories: list[str]) -> list[Page]:
    from utilities.ordering import natural_key

    b, groups = building, {}
    for t in sorted(b.trusses.values(), key=lambda t: natural_key(t.name)):
        if t.story in stories:
            groups.setdefault(alike(b, t), []).append(t)
    if not groups:
        return []
    pages, sheet, x, y, low = [], None, 0.0, 0.0, 0.0
    for same in groups.values():
        t = same[0]
        z = [p[2] for chord in t.joints.values() for p in chord if p is not None]
        tall = max(z) - min(z)
        # as large as it can be, but not over half a sheet high: the marks need the room
        scale = next((s for s in SCALES if t.span / s + 2 * SIDE <= area[0] and tall / s + HEADING + OVER + BELOW <= area[1] / 2), SCALES[-1])
        w, h = t.span / scale + 2 * SIDE + GAP, tall / scale + HEADING + OVER + BELOW + GAP
        if sheet is None or x + w - GAP > area[0] and -(low - h + GAP) > area[1]:
            sheet, x, y, low = Sheetful(), 0.0, 0.0, 0.0
            pages.append(sheet)
        elif x + w - GAP > area[0]:
            x, y = 0.0, low
        _truss(sheet, steel, b, same, x + SIDE, y - HEADING - OVER - tall / scale, min(z), scale)
        low = min(low, y - h)
        x += w
    many = len(pages) > 1
    return [s.save(folder / f"truss elevations {n + 1}.dxf", "TRUSS ELEVATIONS" + (f" {n + 1}" if many else "")) for n, s in enumerate(pages)]


def _truss(sheet, steel, b, same: list, x0: float, y0: float, z0: float, scale: float) -> None:
    from ezdxf.enums import TextEntityAlignment as Align

    t, ecc, msp = same[0], sheet.ecc, sheet.msp
    a, e = t.ends
    u = np.subtract(e, a)[:2] / t.span
    lines = {"layer": ecc.layer("symbols")}

    def at(p) -> tuple[float, float]:
        return x0 + float(np.subtract(p[:2], a[:2]) @ u) / scale, y0 + (p[2] - z0) / scale

    def text(words, where, turn=0.0, height=2.5, fit=None, align=Align.MIDDLE_CENTER) -> float:
        wide = 0.95 * WIDTH_FACTOR * height * max(len(words), 1)
        share = 1.0 if fit is None else min(1.0, fit / wide)
        msp.add_text(words, height=height, dxfattribs={"layer": ecc.layer("text"), "style": ecc.TEXT_STYLE, "width": WIDTH_FACTOR * share,
                                                       "rotation": turn}).set_placement(where, align=align)
        return wide * share

    names = ", ".join(q.name for q in same)
    top = max(at(p)[1] for p in t.joints["top"] if p is not None)
    sheet.heading(f"TRUSS {names} ({t.story}), 1:{scale}", x0 - SIDE, top + OVER)
    if t.story not in sheet.stories:
        sheet.stories.append(t.story)
    for name in t.names:
        f = b.frames[name]
        p, q = sorted((at(f.i), at(f.j)))
        msp.add_line(p, q, dxfattribs={"layer": ecc.layer("girders"), "linetype": "Continuous"})
        tail, shape = name[len(t.name) + 1:], b.sections[f.section].shape.name
        long, turn = math.dist(p, q), math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
        n = math.radians(turn)
        if f.chord:
            side = OUTER - 2.0 if f.part == "top" else -(OUTER - 2.0)
            words, fit = f"{tail}: {shape}", long - 4.0
            middle = ((p[0] + q[0]) / 2 - side * math.sin(n), (p[1] + q[1]) / 2 + side * math.cos(n))
        else:                                                    # its mark on one side of its line, clear of the other webs
            words, fit = f"{tail} {shape}", max(long - 7.0, 4.0)
            turn = 90.0 if abs(turn) > 89.9 else turn
            middle = ((p[0] + q[0]) / 2 - 2.0 * math.sin(math.radians(turn)), (p[1] + q[1]) / 2 + 2.0 * math.cos(math.radians(turn)))
        wide = text(words.upper(), middle, turn, 2.5, fit)
        half = abs(wide / 2 * math.cos(n)) + 1.5 * abs(math.sin(n)), abs(wide / 2 * math.sin(n)) + 1.5 * abs(math.cos(n))
        for other in same:
            sheet.where.setdefault(f"{other.name}-{tail}", (*middle, *half))
    # the supports
    for p in t.ends:
        x, y = at(p)
        msp.add_lwpolyline([(x, y), (x - 2.0, y - 3.5), (x + 2.0, y - 3.5)], close=True, dxfattribs=lines)
    # panels and span under the truss, depths beside it
    low = min(at(p)[1] for chord in t.joints.values() for p in chord if p is not None)
    places = sorted({round(at(p)[0], 3) for chord in t.joints.values() for p in chord if p is not None})
    real = [(s - x0) * scale for s in places]
    first, second = low - 12.0, low - 19.0

    def tick(x, y) -> None:
        msp.add_line((x - 0.8, y - 0.8), (x + 0.8, y + 0.8), dxfattribs=lines)

    for line in (first, second):
        msp.add_line((places[0] - 1.5, line), (places[-1] + 1.5, line), dxfattribs=lines)
    for s in places:
        msp.add_line((s, first + 5.0), (s, first - 1.5), dxfattribs=lines)
        tick(s, first)
    for p, q, m, n in zip(places, places[1:], real, real[1:]):
        text(f"{n - m:.0f}", ((p + q) / 2, first + 2.0), fit=q - p - 2.0)
    for s in (places[0], places[-1]):
        msp.add_line((s, first - 1.5), (s, second - 1.5), dxfattribs=lines)
        tick(s, second)
    text(f"{t.span:.0f}", ((places[0] + places[-1]) / 2, second + 2.0))
    height = [(p, q) for p, q in zip(t.joints["top"], t.joints["bottom"]) if p is not None and q is not None and p[2] - q[2] > 1.0]
    for p, q, side in ((*height[0], -1), (*height[-1], 1)):
        x, lo, hi = at(p)[0] + side * 7.0, at(q)[1], at(p)[1]
        if abs(at(p)[0] - (places[0] if side < 0 else places[-1])) > 0.1:
            continue                                             # an end where the chords meet, or an open one
        msp.add_line((x, lo - 1.5), (x, hi + 1.5), dxfattribs=lines)
        for level in (lo, hi):
            msp.add_line((x - 1.5, level), (x - side * 5.0, level), dxfattribs=lines)
            tick(x, level)
        text(f"{p[2] - q[2]:.0f}", (x - 2.0, (lo + hi) / 2), 90.0, fit=max(hi - lo - 1.0, 5.0))
    deep = max(p[2] - q[2] for p, q in height)
    text(f"LARGEST DEPTH BETWEEN THE CHORD AXES: {deep:.0f}", (places[0], second - 4.0), align=Align.MIDDLE_LEFT)


__all__ = ["alike", "truss_pages"]
