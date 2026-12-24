"""Members, walls and slabs as solids, at their true sizes and places."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from osd.model.building import Building, Frame
from osd.model.member import axes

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


def _prism(ring: np.ndarray, along: np.ndarray):
    """A closed prism from its first end (n, 3) and the vector to the other end."""
    n = len(ring)
    k, m = np.arange(n), (np.arange(n) + 1) % n
    sides = np.concatenate([np.stack([k, m, m + n], 1), np.stack([k, m + n, k + n], 1)])
    caps = np.array([[0, a + 1, a] for a in range(1, n - 1)] + [[n, n + a, n + a + 1] for a in range(1, n - 1)])
    edges = np.concatenate([np.stack([k, m], 1), np.stack([k + n, m + n], 1)] +
                           ([np.stack([k, k + n], 1)] if n <= 4 else []))
    return np.concatenate([ring, ring + along]), np.concatenate([sides, caps]), edges


def section_ring(b: Building, f: Frame) -> np.ndarray:
    """Corners of the section in local (2, 3) about the line of the joints."""
    s = b.sections[f.section]
    if s.circular:
        t = np.linspace(0, 2 * np.pi, ROUND, endpoint=False)
        ring = np.stack([np.cos(t), np.sin(t)], 1) * s.depth / 2
    else:
        ring = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [s.depth / 2, s.width / 2]
    if f.kind == "beam" and f.cardinal == 8:            # hangs from the level of the floor
        ring = ring - [s.depth / 2, 0.0]
    return ring


def member(b: Building, f: Frame) -> Solid:
    R = axes(f.i, f.j, f.angle)
    ring = np.array(f.i) + section_ring(b, f) @ R[1:]
    return Solid(f.name, f.kind, f.section, *_prism(ring, np.subtract(f.j, f.i)))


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
    holes = [shapely.Polygon(s.outline).buffer(0) for s in b.slabs.values() if s.opening and s.story == slab.story]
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
    a, c, half = np.array(f.i[:2]), np.array(f.j[:2]), R[2, :2] * b.sections[f.section].width / 2
    return np.array([a + half, a - half, c - half, c + half])
