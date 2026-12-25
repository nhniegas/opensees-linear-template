"""From the building to nodes and elements: frames split where others meet them, rigid end
zones, output stations, and walls meshed into shells."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from osd.loads.panels import slab_strips
from osd.model import curve
from osd.model.building import Building, Frame
from osd.model.member import Element, axes

TOL = 1.0            # mm: joints closer than this are one
LINE_TOL = 3.0       # mm: a joint this close to the line of a beam is on it (ETABS: 2.9 joined, 6.0 not)
STATION = 500.0      # largest distance between output stations of a beam
COLUMN_STATIONS = 3  # of a brace too


@dataclass
class Shell:
    wall: str
    nodes: tuple[int, int, int, int]          # counter-clockwise from the lower left corner


@dataclass
class Mesh:
    building: Building
    xyz: list[tuple[float, float, float]] = field(default_factory=list)
    elements: list[Element] = field(default_factory=list)
    shells: list[Shell] = field(default_factory=list)
    pieces: dict[str, list[int]] = field(default_factory=dict)      # frame -> its elements in order
    offsets: dict[str, tuple[float, float]] = field(default_factory=dict)
    supports: dict[int, tuple[str, ...]] = field(default_factory=dict)    # node -> held directions
    wall_grid: dict[str, np.ndarray] = field(default_factory=dict)  # wall -> node numbers [level, along]
    strips: tuple | None = None               # slab_strips, when the joints needed them
    _index: dict = field(default_factory=dict)

    def node(self, point) -> int:
        """The node at ``point``, made when it is not there."""
        cell = tuple(int(math.floor(c / TOL + 0.5)) for c in point)
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                for dz in (0, -1, 1):
                    n = self._index.get((cell[0] + dx, cell[1] + dy, cell[2] + dz))
                    if n is not None and math.dist(self.xyz[n], point) <= TOL:
                        return n
        self.xyz.append(tuple(float(c) for c in point))
        self._index[cell] = len(self.xyz) - 1
        return len(self.xyz) - 1


def _column_reach(section, column_angle: float, direction) -> float:
    """Half the column size facing a beam: the side whose axis is closer to the beam."""
    turn = math.degrees(math.atan2(direction[1], direction[0])) - column_angle
    along_2 = abs(math.cos(math.radians(turn))) >= math.sqrt(0.5) - 1e-9
    return (section.depth if along_2 else section.width) / 2


def _end_offsets(b: Building, mesh: Mesh, at_node: dict) -> None:
    """The automatic end length offsets: a beam from the column faces, a column from the
    soffit of the deepest beam at its top."""
    for f in b.frames.values():
        ends = []
        for end, other in ((f.i, f.points[1]), (f.j, f.points[-2])):        # a curved beam: along its end piece
            offset = 0.0
            here = at_node[mesh.node(end)]
            if f.truss:
                pass                                     # a truss runs from work point to work point
            elif f.kind == "beam":
                d = (other[0] - end[0], other[1] - end[1])
                for g in here:
                    if g.kind == "column" and math.dist(g.j, end) <= TOL:   # none for a column planted on it (ETABS)
                        offset = max(offset, _column_reach(b.sections[g.section], g.angle, d))
            elif f.kind == "column" and end is f.j:
                for g in here:
                    if g.kind == "beam":                 # a beam askew to the column counts less (ETABS)
                        p, q = (g.i, g.points[1]) if math.dist(g.i, end) <= TOL else (g.points[-2], g.j)
                        turn = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) - f.angle
                        askew = math.radians((turn + 45.0) % 90.0 - 45.0)
                        offset = max(offset, b.sections[g.section].depth * (
                            math.cos(askew) ** 2))
            ends.append(offset)
        mesh.offsets[f.name] = (ends[0], ends[1])


def _on_segment(p, a, b) -> float | None:
    """Distance along a-b of a point strictly inside it, or None."""
    d = np.subtract(b, a)
    length = np.linalg.norm(d)
    t = float(np.dot(np.subtract(p, a), d) / length)
    if t <= TOL or t >= length - TOL:
        return None
    return t if np.linalg.norm(np.subtract(p, a) - d * t / length) <= TOL else None


def _place(p, f: Frame) -> float:
    """Distance along a frame of the point of it closest to ``p``."""
    best = (math.inf, 0.0)
    for a, b, s, long in f.pieces:
        t = min(max(float(np.dot(np.subtract(p, a), np.subtract(b, a))) / long, 0.0), long)
        best = min(best, (float(np.linalg.norm(np.subtract(p, a) - np.subtract(b, a) * t / long)), s + t))
    return best[1]


def _bare_edge_joints(b: Building, mesh: Mesh) -> None:
    beams = defaultdict(list)
    for f in b.frames.values():
        if f.kind == "beam" and f.joined and f.level:
            beams[round(f.i[2])] += f.pieces
    lines = {z: (np.array([p[0][:2] for p in ps]), np.array([p[1][:2] for p in ps])) for z, ps in beams.items()}
    there = defaultdict(list)              # joints and crossings so far: no second one within LINE_TOL of them
    for x, y, z in [*mesh.xyz, *(p for ps in _crossings(b).values() for p in ps)]:
        there[round(z)].append((x, y))
    for name, strips in mesh.strips[0].items():
        z = b.level(b.slabs[name].story)
        if round(z) not in lines:
            continue
        start, end = lines[round(z)]
        d = end - start
        length = np.hypot(*d.T)
        for at in {p for s, *_ in strips if not isinstance(s, str) for p in (s.a, s.b)}:
            along = ((at - start) * d).sum(1) / length
            off = np.abs((at - start)[:, 0] * d[:, 1] - (at - start)[:, 1] * d[:, 0]) / length
            if ((off <= LINE_TOL) & (along > LINE_TOL) & (along < length - LINE_TOL)).any() and (     # as build_mesh cuts
                    np.hypot(*(np.array(there[round(z)]) - at).T).min() > LINE_TOL):
                mesh.node((*at, z))
                there[round(z)].append(at)


def build_mesh(b: Building) -> Mesh:
    mesh = Mesh(b)
    for f in b.frames.values():
        for p in f.points:
            mesh.node(p)
    for p in b.supports:
        mesh.node(p)
    for load in b.point_loads:
        mesh.node(load.point)
    if b.bare_edges_carry:                 # a joint where a slab edge with no beam meets a beam, as in ETABS
        mesh.strips = slab_strips(b)
        _bare_edge_joints(b, mesh)
    _mesh_walls(b, mesh)

    at_node = defaultdict(list)
    for f in b.frames.values():
        at_node[mesh.node(f.i)].append(f)
        at_node[mesh.node(f.j)].append(f)
    _end_offsets(b, mesh, at_node)

    by_level = defaultdict(list)           # joints by elevation, to split the beams
    by_plan = defaultdict(list)            # joints by plan point, to split the columns
    for n, (x, y, z) in enumerate(mesh.xyz):
        by_level[round(z)].append(n)
        by_plan[round(x / 10), round(y / 10)].append(n)
    level_xy = {z: np.array([mesh.xyz[n][:2] for n in ns]) for z, ns in by_level.items()}
    crossings = _crossings(b)
    for f in b.frames.values():
        cuts = {mesh.node(p): s for p, _, s, _ in f.pieces[1:]}
        if not f.joined or f.path and not f.level:          # an arch takes point loads and its own joints only
            for p, q, s, _ in f.pieces:
                for load in b.point_loads:
                    t = _on_segment(load.point, p, q)
                    if t is not None:
                        cuts[mesh.node(load.point)] = s + t
        elif f.level:
            z = round(f.i[2])
            for p, q, s, long in f.pieces:
                a, e = np.array(p[:2]), np.array(q[:2])
                d = (e - a) / np.linalg.norm(e - a)
                rel = level_xy[z] - a
                t = rel @ d
                off = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
                for k in np.nonzero((off <= LINE_TOL) & (t > LINE_TOL) & (t < long - LINE_TOL))[0]:
                    cuts.setdefault(by_level[z][k], s + float(t[k]))
            for p in crossings.get(f.name, ()):
                n = mesh.node(p)
                if n not in cuts:
                    cuts[n] = _place(mesh.xyz[n], f)
        elif f.kind in ("brace", "beam"):
            xyz = np.array(mesh.xyz)
            d = np.subtract(f.j, f.i) / f.length
            t = (xyz - f.i) @ d
            off = np.linalg.norm(xyz - f.i - t[:, None] * d, axis=1)
            for n in np.flatnonzero((off <= TOL) & (t > TOL) & (t < f.length - TOL)):
                cuts[int(n)] = float(t[n])
            for p in crossings.get(f.name, ()):
                n = mesh.node(p)
                cuts.setdefault(n, _place(mesh.xyz[n], f))
        elif abs(f.i[0] - f.j[0]) < TOL and abs(f.i[1] - f.j[1]) < TOL:
            for n in by_plan[round(f.i[0] / 10), round(f.i[1] / 10)]:
                t = _on_segment(mesh.xyz[n], f.i, f.j)
                if t is not None:
                    cuts[n] = t
        _split(b, mesh, f, sorted(cuts.items(), key=lambda c: c[1]))
    for point, dofs in b.supports.items():
        mesh.supports[mesh.node(point)] = tuple(dofs.split())
    for grid in mesh.wall_grid.values():          # the edge between two supported corners is held too
        for row in grid:
            ends = [mesh.supports.get(int(n)) for n in (row[0], row[-1])]
            if all(ends):
                for n in row[1:-1]:
                    mesh.supports.setdefault(int(n), tuple(d for d in ends[0] if d in ends[1]))
    return mesh


def near_misses(b: Building, reach: float = 80.0) -> list[tuple[float, str, str]]:
    """Beam ends that stop within ``reach`` mm of another beam of their level without touching it:
    (gap in mm, beam, other beam). They are not connected, here or in ETABS; most are drafting slips."""
    beams = [f for f in b.frames.values() if f.kind == "beam"]
    if not beams:
        return []
    parts = [(m, piece) for m, f in enumerate(beams) for piece in f.pieces]
    P = np.array([piece[0] for _, piece in parts], float)
    D = np.array([piece[1] for _, piece in parts], float) - P
    length = np.linalg.norm(D, axis=1)
    joined = Mesh(b)
    joints = [{joined.node(p) for p in f.points} for f in beams]
    ends = [(joined.node(f.i), joined.node(f.j)) for f in beams]
    crossings = _crossings(b)
    out = []
    for f, nodes in zip(beams, ends):
        for p, n in zip((f.i, f.j), nodes):
            if any(math.dist(p, q) < reach for q in crossings.get(f.name, ())):
                continue                                  # it overshoots the other beam, which joins them
            t = np.clip(((p - P) * D).sum(1) / length, 0.0, length)
            gap = np.linalg.norm(P + (t / length)[:, None] * D - p, axis=1)
            inside = (t > LINE_TOL) & (t < length - LINE_TOL)
            close = {}
            for k in np.nonzero(gap <= reach)[0]:
                m = parts[k][0]
                touches = gap[k] <= (LINE_TOL if inside[k] else TOL)
                close[m] = min(close.get(m, math.inf), 0.0 if touches else float(gap[k]))
            for m, g in close.items():
                if g > 0 and n not in joints[m] and beams[m] is not f:
                    out.append((round(g, 1), f.name, beams[m].name))
    return sorted(set(out))


def _crossings(b: Building) -> dict[str, list]:
    """Points where two beams of one level cross between their joints (ETABS joins them)."""
    levels = defaultdict(list)
    for f in b.frames.values():
        if f.kind == "beam" and f.joined and f.level:
            levels[round(f.i[2])] += [(f, p, q) for p, q, *_ in f.pieces]
    out = defaultdict(list)
    for beams in levels.values():
        P = np.array([p[:2] for _, p, _ in beams])
        D = np.array([q[:2] for *_, q in beams]) - P
        length = np.linalg.norm(D, axis=1)
        for m in range(len(beams)):
            cross = D[m, 0] * D[:, 1] - D[m, 1] * D[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                w = P - P[m]
                t = (w[:, 0] * D[:, 1] - w[:, 1] * D[:, 0]) / cross
                u = (w[:, 0] * D[m, 1] - w[:, 1] * D[m, 0]) / cross
            hit = (np.abs(cross) > 1e-6 * length * length[m]) & (t * length[m] > TOL) & (
                (1 - t) * length[m] > TOL) & (u * length > TOL) & ((1 - u) * length > TOL)
            for n in np.nonzero(hit)[0]:
                if beams[m][0] is beams[n][0]:
                    continue
                p = P[m] + t[n] * D[m]
                out[beams[m][0].name].append((float(p[0]), float(p[1]), beams[m][1][2]))
    for f in b.frames.values():
        if f.kind == "brace" and f.joined:
            for g in b.frames.values():
                if g.name != f.name and g.joined and not g.path and g.kind in ("beam", "brace"):
                    p = _meet(f, g)
                    if p is not None:
                        out[f.name].append(p)
                        if g.kind == "beam":
                            out[g.name].append(p)
    return out


def _meet(f: Frame, g: Frame) -> tuple | None:
    """The point inside both members where a brace crosses another, or None."""
    p, q = np.array(f.i, float), np.array(g.i, float)
    d, e = np.subtract(f.j, p), np.subtract(g.j, q)
    n = np.cross(d, e)
    size = float(n @ n)
    if size < 1e-12 * float(d @ d) * float(e @ e):
        return None
    t, u = float(np.cross(q - p, e) @ n) / size, float(np.cross(q - p, d) @ n) / size
    if abs(float((q - p) @ n)) / math.sqrt(size) > TOL:
        return None
    for share, long in ((t, f.length), (u, g.length)):
        if share * long <= TOL or (1 - share) * long <= TOL:
            return None
    return tuple(float(c) for c in p + t * d)


def _split(b: Building, mesh: Mesh, f: Frame, cuts) -> None:
    section, material = b.sections[f.section], b.materials[b.sections[f.section].material]
    mods = f.mods
    # a release sits at the face of the support, and the offset up to it is rigid whatever the rigid zone factor (ETABS too)
    ri, rj = (o if "M3" in r.split() else f.rigid_zone * o
              for o, r in zip(mesh.offsets[f.name], (f.release_i, f.release_j)))
    face_i, face_j = mesh.offsets[f.name]
    points = [(mesh.node(f.i), 0.0), *cuts, (mesh.node(f.j), f.length)]
    turns = [(s, long, axes(p, q, f.angle)) for p, q, s, long in f.pieces]
    tangents = curve.tangents(f.points) if f.path else []
    mesh.pieces[f.name] = []
    for k, ((na, sa), (nb, sb)) in enumerate(zip(points, points[1:])):
        L = sb - sa
        n = max(n for n, (s, *_) in enumerate(turns) if s <= sa + TOL / 100)
        s, long, R = turns[n]
        tangent = None
        if tangents:
            t0, t1 = tangents[n], tangents[n + 1]
            tangent = (*(t0 + (t1 - t0) * (x - s) / long for x in (sa, sb)), f.angle)
        # an end offset may reach past the first piece: each piece takes its part
        r1 = min(max(ri - sa, 0.0), 0.95 * L)
        r2 = min(max(rj - (f.length - sb), 0.0), 0.95 * L - r1)
        lo, hi = max(face_i, sa) - sa, min(f.length - face_j, sb) - sa
        if hi - lo < 1.0:
            stations = np.array([])
        elif f.kind != "beam":
            stations = np.linspace(lo, hi, COLUMN_STATIONS)
        else:
            stations = np.linspace(lo, hi, max(1, math.ceil((hi - lo) / STATION - 0.01)) + 1)
        mesh.pieces[f.name].append(len(mesh.elements))
        mesh.elements.append(Element(
            f.name, na, nb, L, R, material.E, material.Gs, section.area * mods.get("A", 1.0),
            section.j * mods.get("J", 1.0), section.i33 * mods.get("I33", 1.0),
            section.i22 * mods.get("I22", 1.0), section.shear_areas[0] * mods.get("V2", 1.0),
            section.shear_areas[1] * mods.get("V3", 1.0), r1, r2,
            f.release_i if k == 0 else "", f.release_j if k == len(points) - 2 else "", sa, stations, tangent))


def _mesh_walls(b: Building, mesh: Mesh) -> None:
    """Rectangular shells no larger than ``wall_mesh``, with a line of nodes at every joint
    and wall end on the panel so that beams, columns and other walls connect."""
    if not b.walls:
        return
    joints = np.array(mesh.xyz)
    ends = np.array([(*p, z) for w in b.walls.values() for p in (w.a, w.b) for z in (w.z0, w.z1)])
    points = np.vstack([joints, ends]) if len(joints) else ends
    for w in b.walls.values():
        a, d = np.array(w.a), np.subtract(w.b, w.a)
        length = np.linalg.norm(d)
        d = d / length
        rel = points[:, :2] - a
        t = rel @ d
        on = (np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) <= TOL) & (t > -TOL) & (t < length + TOL) & (
            points[:, 2] > w.z0 - TOL) & (points[:, 2] < w.z1 + TOL)
        along = _divide([0.0, length, *t[on]], b.wall_mesh)
        up = _divide([w.z0, w.z1, *points[on, 2]], b.wall_mesh)
        grid = np.array([[mesh.node((*(a + d * s), z)) for s in along] for z in up])
        mesh.wall_grid[w.name] = grid
        for m in range(len(up) - 1):
            for n in range(len(along) - 1):
                mesh.shells.append(Shell(w.name, (int(grid[m, n]), int(grid[m, n + 1]),
                                                  int(grid[m + 1, n + 1]), int(grid[m + 1, n]))))


def _divide(values, largest: float) -> list[float]:
    fixed = []
    for v in sorted(values):
        if not fixed or v - fixed[-1] > TOL:
            fixed.append(float(v))
    out = [fixed[0]]
    for lo, hi in zip(fixed, fixed[1:]):
        out += list(np.linspace(lo, hi, max(1, math.ceil((hi - lo) / largest - 1e-6)) + 1)[1:])
    return out
