"""Members, walls and slabs as solids, at their true sizes and places."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from osd.model.building import Building, Frame
from osd.model.curve import tangents
from osd.model.member import axes
from osd.steel.shapes import COLD

ROUND = 20           # sides that stand for a circle


@dataclass
class Solid:
    """Triangles of one member; ``edges`` are the lines that outline it."""

    name: str
    kind: str                    # column, beam, wall, slab
    group: str                   # its section, or the thickness of a wall or slab
    points: np.ndarray
    triangles: np.ndarray
    edges: np.ndarray


CAPS = {"I": [[0, 1, 10], [0, 10, 11], [2, 3, 8], [2, 8, 9], [4, 5, 6], [4, 6, 7]], "L": [[0, 1, 2], [0, 2, 5], [2, 3, 4], [2, 4, 5]],
        "C": [[0, 1, 6], [0, 6, 7], [1, 2, 5], [1, 5, 6], [2, 3, 4], [2, 4, 5]]}
CAPS["2L"] = CAPS["L"] + [[6, 7, 8], [6, 8, 9], [6, 9, 11], [9, 10, 11]]


def _cap(n: int, kind: str = "") -> np.ndarray:
    """Triangles over the end of a section; of steel shapes in the order of ``Shape.outline``."""
    if kind in CAPS:
        return np.array(CAPS[kind])
    if kind in COLD:                                      # a bent sheet: one side forth, the other back
        k = np.arange(n // 2 - 1)
        return np.concatenate([np.stack([k, k + 1, n - 2 - k], 1), np.stack([k, n - 2 - k, n - 1 - k], 1)])
    return np.array([[0, a, a + 1] for a in range(1, n - 1)])


def _prism(ring: np.ndarray, along: np.ndarray, kind: str = ""):
    """A closed prism from its first end (n, 3) and the vector to the other end."""
    n = len(ring)
    k, m = np.arange(n), (np.arange(n) + 1) % n
    sides = np.concatenate([np.stack([k, m, m + n], 1), np.stack([k, m + n, k + n], 1)])
    cap = _cap(n, kind)
    caps = np.concatenate([cap[:, ::-1], cap + n])
    edges = np.concatenate([np.stack([k, m], 1), np.stack([k + n, m + n], 1)] +
                           ([np.stack([k, k + n], 1)] if n != ROUND else []))
    return np.concatenate([ring, ring + along]), np.concatenate([sides, caps]), edges


def _sweep(rings: np.ndarray, kind: str = ""):
    """A solid through (joints, n, 3) rings, with the lines along it for a section with corners."""
    m, n = rings.shape[:2]
    k = np.arange(n)
    at = np.arange(m - 1)[:, None] * n
    a, b = (at + k).ravel(), (at + (k + 1) % n).ravel()
    sides = np.concatenate([np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1)])
    end = (m - 1) * n
    cap = _cap(n, kind)
    caps = np.concatenate([cap[:, ::-1], cap + end])
    edges = [np.stack([k + q, (k + 1) % n + q], 1) for q in (0, end)] + ([np.stack([a, a + n], 1)] if n != ROUND else [])
    return rings.reshape(-1, 3), np.concatenate([sides, caps]), np.concatenate(edges)


def section_ring(b: Building, f: Frame) -> np.ndarray:
    """Corners of the section in local (2, 3) about the line of the joints."""
    s = b.sections[f.section]
    if s.steel and s.shape.outline:
        ring = np.array(s.shape.outline)
    elif s.circular:
        t = np.linspace(0, 2 * np.pi, ROUND, endpoint=False)
        ring = np.stack([np.cos(t), np.sin(t)], 1) * s.depth / 2
    else:
        ring = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [s.depth / 2, s.width / 2]
    if f.kind == "beam" and f.cardinal == 8:            # hangs from the level of the floor
        ring = ring - [ring[:, 0].max(), 0.0]
    return ring


def turned(f: Frame) -> list[np.ndarray]:
    """The local axes of a member at each of its joints."""
    return [axes(np.zeros(3), t, f.angle) for t in tangents(f.points)]


def member(b: Building, f: Frame) -> Solid:
    s = b.sections[f.section]
    kind = s.shape.kind if s.steel else ""
    if f.path:
        ring = section_ring(b, f)
        return Solid(f.name, f.kind, f.section, *_sweep(np.array([np.array(p) + ring @ R[1:] for p, R in zip(f.points, turned(f))]), kind))
    R = axes(f.i, f.j, f.angle)
    ring = np.array(f.i) + section_ring(b, f) @ R[1:]
    return Solid(f.name, f.kind, f.section, *_prism(ring, np.subtract(f.j, f.i), kind))


def wall(w) -> Solid:
    a, c = np.array([*w.a, w.z0]), np.array([*w.b, w.z0])
    side = np.array([-(c - a)[1], (c - a)[0], 0.0])
    side *= w.thickness / 2 / np.linalg.norm(side)
    return Solid(w.name, "wall", f"{w.thickness:.0f} mm",
                 *_prism(np.array([a + side, a - side, c - side, c + side]), np.array([0.0, 0.0, w.z1 - w.z0])))


def slab_shape(b: Building, slab):
    """The plan of a slab without the openings of its floor (shapely)."""
    import shapely

    shape = shapely.make_valid(shapely.Polygon(slab.outline))
    holes = [shapely.Polygon(h).buffer(0) for h in b.cut_outs(slab)]
    return shape.difference(shapely.union_all(holes)) if holes else shape


def slab(b: Building, s) -> Solid | None:
    """The slab as a flat surface at its floor level; its thickness is not drawn."""
    import shapely

    shape, z = slab_shape(b, s), b.level(s.story)
    faces = [np.array(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(shape).geoms]
    if not faces:
        return None
    points, edges = [np.concatenate(faces)], []
    n = len(points[0])
    for part in shapely.get_parts(shape):
        for ring in [part.exterior, *part.interiors] if part.geom_type == "Polygon" else []:
            r = np.array(ring.coords)[:-1]
            k = np.arange(len(r)) + n
            edges.append(np.stack([k, np.roll(k, -1)], 1))
            points.append(r)
            n += len(r)
    xy = np.concatenate(points)
    return Solid(s.name, "slab", f"{s.thickness:.0f} mm", np.column_stack([xy, np.full(len(xy), z)]),
                 np.arange(3 * len(faces)).reshape(-1, 3), np.concatenate(edges))


def solids(b: Building, slabs: bool = True) -> list[Solid]:
    out = [member(b, f) for f in b.frames.values()] + [wall(w) for w in b.walls.values()]
    if slabs:
        out += [x for s in b.slabs.values() if not s.opening and (x := slab(b, s)) is not None]
    return out


def plan_ring(b: Building, f: Frame) -> np.ndarray:
    """A column cut, or a beam seen from above, as a polygon in plan."""
    R = axes(f.i, f.j, f.angle)
    if f.kind == "column":
        return np.array(f.i[:2]) + (section_ring(b, f) @ R[1:])[:, :2]
    if f.path:
        half = b.sections[f.section].width / 2
        sides = [np.array(p[:2]) + s * half * R[2, :2] for s in (1, -1) for p, R in list(zip(f.points, turned(f)))[::s]]
        return np.array(sides)
    a, c, half = np.array(f.i[:2]), np.array(f.j[:2]), R[2, :2] * b.sections[f.section].width / 2
    return np.array([a + half, a - half, c - half, c + half])
