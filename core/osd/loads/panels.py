"""Slab load to the beams and walls around it: 45 degree lines (nearest side) for a two-way
panel, half the span to each end for a one-way panel. The same areas as an ETABS membrane."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

TOL = 1.0
STEP = 5.0       # mm: the smallest side of a panel that means anything


@dataclass
class Support:
    """A line that takes slab load: a beam or a wall top."""

    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    start: float = 0.0            # distance of ``a`` from the start of the member: the pieces of a curved beam


def _simplify(ring) -> list[np.ndarray]:
    """The corners of a panel, counter-clockwise. Points along its sides and steps under ``STEP``
    (two joints a fraction of a millimetre apart) are left out: as a side of their own they would
    spoil the split of the load."""
    pts = [np.array(p, float) for p in ring[:-1]]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for k in range(len(pts)):
            a, p, c = pts[k - 1], pts[k], pts[(k + 1) % len(pts)]
            chord = np.linalg.norm(c - a)
            off = abs((c - a)[0] * (p - a)[1] - (c - a)[1] * (p - a)[0]) / chord if chord > STEP else 0.0
            if np.linalg.norm(p - a) < STEP or off < STEP:
                del pts[k]
                changed = True
                break
    area = sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(pts, pts[1:] + pts[:1]))
    return pts if area > 0 else pts[::-1]


def panel_strips(polygon: Polygon, supports: list[Support], one_way: bool = False, angle: float = 0.0,
                 bare_edges: bool = False):
    """[(support, s from its start, s to, depth from, depth to)]: the slab width (mm) that
    loads each support along its length. Sums to the panel area. With ``bare_edges`` a side without a
    beam takes its share too, as in ETABS: a Support named "" between its two corners."""
    corners = _simplify(list(polygon.exterior.coords))
    sides = []
    for p, q in zip(corners, corners[1:] + corners[:1]):
        d = (q - p) / np.linalg.norm(q - p)
        sides.append((p, q, d, np.array([-d[1], d[0]])))
    mid = [LineString([p, q]) for p, q, *_ in sides]
    held = []                                   # the supports lying on each side
    for line, (p, q, d, _) in zip(mid, sides):
        on = [s for s in supports if line.distance(LineString([s.a, s.b]).interpolate(0.5, normalized=True)) < STEP * 2
              or (line.buffer(STEP).intersection(LineString([s.a, s.b])).length > 10)]
        held.append([s for s in on if abs(np.dot(np.subtract(s.b, s.a) / np.linalg.norm(
            np.subtract(s.b, s.a)), d)) > 0.9999])
    if bare_edges:
        held = [h or [Support("", tuple(p), tuple(q))] for h, (p, q, *_) in zip(held, sides)]
    carries = [bool(h) for h in held]
    if one_way:
        u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        spans = [c and abs(np.dot(u, n)) > 0.15 for c, (*_, n) in zip(carries, sides)]
        if any(spans):
            carries = spans
        else:
            one_way = False
    # a triangle carried on its three sides: ETABS gives a third to each (apex at the centroid)
    centre = sum(corners) / 3 if len(corners) == 3 and all(carries) and not one_way else None
    out = []
    for k, (p, q, d, n) in enumerate(sides):
        if not carries[k]:
            continue
        length = np.linalg.norm(q - p)

        def depth(s: np.ndarray) -> np.ndarray:
            """Slab width that loads the side, at the distances ``s`` along it."""
            others = [(np.dot(p - pm, nm) + s * np.dot(d, nm), nm, carries[m])
                      for m, (pm, _, _, nm) in enumerate(sides) if m != k]       # distance to each other side
            if one_way:
                toward = u if np.dot(u, n) > 0 else -u
                chord, share = np.full(len(s), np.inf), np.ones(len(s))
                for dist, nm, held_there in others:
                    rate = np.dot(toward, nm)
                    if rate < -1e-9:
                        t = np.maximum(dist, 0.0) / -rate
                        near = t < chord
                        chord[near], share[near] = t[near], 0.5 if held_there else 1.0
                return chord * share * np.dot(toward, n)
            if centre is not None:
                along, peak = np.dot(centre - p, d), np.dot(centre - p, n)
                return peak * np.minimum(s / along, (length - s) / (length - along))
            best = np.full(len(s), np.inf)
            for dist, nm, held_there in others:
                c = np.dot(n, nm)
                rate = (1 - c) if held_there else -c      # bisector, or the free edge itself
                if rate > 1e-9:
                    best = np.minimum(best, np.maximum(dist, 0.0) / rate)
            return best

        # the depth is linear between breaks: find them on a fine grid, then refine
        s = np.linspace(0, length, 81)
        t = depth(s)
        bend = np.abs(np.diff(t, 2))
        breaks = [0.0]
        for m in np.nonzero(bend > 1e-6 * max(1.0, t.max()))[0]:
            left = (t[m] - t[m - 1]) / (s[1]) if m > 0 else None
            right = (t[m + 3] - t[m + 2]) / (s[1]) if m + 3 < len(t) else None
            if left is None or right is None or abs(left - right) < 1e-9:
                breaks.append(s[m + 1])
            else:
                x = (t[m + 2] - right * s[m + 2] - t[m] + left * s[m]) / (left - right)
                breaks.append(float(np.clip(x, s[m], s[m + 2])))
        breaks = sorted({round(v, 3) for v in [*breaks, length]})
        for lo, hi in zip(breaks, breaks[1:]):
            if hi - lo < 1e-3:
                continue
            tl, th = depth(np.array([lo + 1e-6 * length, hi - 1e-6 * length]))
            for sup in held[k]:
                a, b = np.array(sup.a), np.array(sup.b)
                e = (b - a) / np.linalg.norm(b - a)
                s0, s1 = np.dot(a - p, d), np.dot(b - p, d)
                x0, x1 = max(lo, min(s0, s1)), min(hi, max(s0, s1))
                if x1 - x0 < 1e-3:
                    continue
                w0, w1 = (tl + (th - tl) * (x - lo) / (hi - lo) for x in (x0, x1))
                f0, f1 = sup.start + np.dot(p + d * x0 - a, e), sup.start + np.dot(p + d * x1 - a, e)
                name = sup.name or sup
                out.append((name, f0, f1, w0, w1) if f0 < f1 else (name, f1, f0, w1, w0))
    return out


def _reach(line: LineString, more: float = 2.0) -> LineString:
    """The line a little longer at both ends: a beam that ends on a skewed one misses it by a
    rounding error otherwise, and the two panels beside it would merge."""
    (x1, y1), (x2, y2) = line.coords
    k = more / line.length
    return LineString([(x1 - k * (x2 - x1), y1 - k * (y2 - y1)), (x2 + k * (x2 - x1), y2 + k * (y2 - y1))])


def slab_strips(building) -> tuple[dict[str, list], list[str]]:
    """For every slab: [(support, from, to, depth, depth)], and warnings about lost area."""
    out, warnings = defaultdict(list), []
    levels = defaultdict(list)
    for f in building.frames.values():
        if f.kind == "beam" and f.level:
            levels[round(f.i[2])] += [Support(f.name, p[:2], q[:2], s) for p, q, s, _ in f.pieces]
    for w in building.walls.values():
        levels[round(w.z1)].append(Support("wall:" + w.name, w.a, w.b))
    for slab in building.slabs.values():
        if slab.opening:
            continue
        shape = Polygon(slab.outline).buffer(0)
        holes = building.cut_outs(slab)
        if holes:
            shape = shape.difference(unary_union([Polygon(h).buffer(0) for h in holes])).buffer(0)
        if shape.area < 1e4:                 # the whole slab is an opening
            continue
        supports = levels[round(building.level(slab.story))]
        lines = [LineString([s.a, s.b]) for s in supports]
        tree = STRtree(lines) if lines else None
        near = [_reach(lines[k]) for k in tree.query(shape.buffer(TOL))] if tree is not None else []
        rings = [shape] if shape.geom_type == "Polygon" else list(shape.geoms)
        edges = [LineString(r.exterior.coords) for r in rings] + [
            LineString(h.coords) for r in rings for h in r.interiors]
        cells = [c for c in polygonize(union_all(near + edges, grid_size=TOL))
                 if c.area > 1e4 and shape.contains(c.representative_point())]
        taken = 0.0
        for cell in cells:
            around = [supports[k] for k in tree.query(cell.buffer(TOL * 2))] if tree is not None else []
            strips = panel_strips(cell, around, slab.one_way, slab.span_angle, building.bare_edges_carry)
            area = sum((t1 + t2) / 2 * (b - a) for _, a, b, t1, t2 in strips)
            if area > 0 and abs(area / cell.area - 1) > 1e-4:     # a concave panel: keep the total
                strips = [(n, a, b, t1 * cell.area / area, t2 * cell.area / area) for n, a, b, t1, t2 in strips]
            if area > 0:
                taken += cell.area
                out[slab.name] += strips
        if abs(taken / shape.area - 1) > 1e-3:
            warnings.append(f"slab {slab.name}: {(1 - taken / shape.area) * 100:.1f} % of its area reaches no "
                            "beam or wall and its load is lost")
    return dict(out), warnings


def point_in(slab, x: float, y: float) -> bool:
    return Polygon(slab.outline).covers(Point(x, y))
