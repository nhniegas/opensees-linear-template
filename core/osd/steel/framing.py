"""What holds the steel members of a building: where their flanges and columns are braced, and which ends are free."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from osd.model.member import axes

ALONG = 0.5                 # a beam holds a column sideways along a direction when it lies within 60 degrees of it
ACROSS = 0.5                # a beam holds a flange when it meets it at 30 degrees or more
COVERED = 0.95              # share of a beam under the slab for the slab to hold its top flange


@dataclass
class Bracing:
    """Unbraced lengths in mm. ``x``: buckling about the strong axis, ``y``: about the weak axis and by twisting.
    ``top``, ``bottom``: places along the member where that flange cannot move sideways (the ends included)."""

    x: float
    y: float
    top: list[float]
    bottom: list[float]
    top_held: bool = False                         # by the slab, all along
    free: tuple[bool, bool] = (False, False)       # nothing holds this end sideways
    K: tuple[float, float] = (1.0, 1.0)
    loaded: bool = True                            # load between its ends (Cm = 1.0)
    notes: list[str] = field(default_factory=list)


class Framing:
    def __init__(self, analysis):
        self.a, self.b, self.mesh = analysis, analysis.building, analysis.mesh
        self.at = defaultdict(set)                                 # node -> members whose joint it is, with all joints of each
        self.nodes: dict[str, list[tuple[int, float]]] = {}
        for name, ks in self.mesh.pieces.items():
            own = [self.mesh.elements[k] for k in ks]
            self.nodes[name] = [(own[0].ni, 0.0), *((e.nj, e.start + e.L) for e in own)]
            for n, _ in self.nodes[name]:
                self.at[n].add(name)
        self.walls = {int(n) for grid in self.mesh.wall_grid.values() for row in grid for n in row}
        self._floors: dict[str, object] = {}
        self.above = {self.nodes[f.name][0][0]: f.name for f in self.b.frames.values() if f.kind == "column"}
        self.below = {self.nodes[f.name][-1][0]: f.name for f in self.b.frames.values() if f.kind == "column"}

    # ---- the floor ----
    def floor(self, story: str):
        """The slabs of a story in plan, prepared shape."""
        import shapely

        if story not in self._floors:
            from osd.viz.geometry import slab_shape

            own = [slab_shape(self.b, s).buffer(20.0) for s in self.b.slabs.values() if s.story == story and not s.opening]
            self._floors[story] = shapely.union_all(own) if own else None
        return self._floors[story]

    def under_slab(self, f) -> bool:
        """Whether the slab lies along the whole beam (NSCP leaves to the engineer whether it holds the flange)."""
        import shapely

        floor = self.floor(f.story)
        if floor is None or not f.level or abs(f.i[2] - self.b.level(f.story)) > 1.0:
            return False
        line = shapely.LineString([p[:2] for p in f.points])
        return floor.intersection(line).length >= COVERED * line.length

    def _slab_at(self, node: int) -> bool:
        import shapely

        x, y, z = self.mesh.xyz[node]
        for s in self.b.stories:
            if abs(s.elevation - z) < 1.0:
                floor = self.floor(s.name)
                return floor is not None and floor.intersects(shapely.Point(x, y))
        return False

    # ---- directions ----
    def direction(self, name: str, node: int) -> np.ndarray:
        f = self.b.frames[name]
        at = next(s for n, s in self.nodes[name] if n == node)
        return np.array(f.at(min(max(at, 1.0), f.length - 1.0))[1])

    def _beams_at(self, node: int, without: str = "") -> list[str]:
        return [n for n in self.at[node] if n != without and self.b.frames[n].kind == "beam"]

    def _fixed(self, node: int) -> bool:
        return node in self.mesh.supports or node in self.walls

    # ---- beams ----
    def crossed(self, name: str) -> list[float]:
        """Places inside a beam where another beam, a column, a wall or a support holds it."""
        out = []
        for node, s in self.nodes[name][1:-1]:
            u = self.direction(name, node)
            others = [g for g in self.at[node] if g != name and self.b.frames[g].kind != "brace"]     # a brace lies in the plane
            if self._fixed(node) or any(self.b.frames[g].kind == "column" or np.linalg.norm(
                    np.cross(u, self.direction(g, node))) >= ACROSS for g in others):
                out.append(s)
        return out

    def end_alone(self, name: str, end: int) -> bool:
        """Whether nothing is at this end (0 or 1) of the member."""
        node = self.nodes[name][-end][0] if end else self.nodes[name][0][0]
        return not self._fixed(node) and self.at[node] == {name}

    def cut_in_line(self, name: str) -> str:
        """The beam that only continues this one, with nothing else at the joint: the two are one beam in truth."""
        for end in (0, -1) if not self.b.frames[name].truss else ():
            node = self.nodes[name][end][0]
            others = {g for g in self.at[node] - {name} if self.b.frames[g].kind != "brace"}
            if self._fixed(node) or len(others) != 1:
                continue
            g = next(iter(others))
            if self.b.frames[g].kind == "beam" and node in (self.nodes[g][0][0], self.nodes[g][-1][0]) and np.linalg.norm(
                    np.cross(self.direction(name, node), self.direction(g, node))) < ACROSS:
                return g
        return ""

    def carried_end(self, name: str, end: int, shear: float) -> bool:
        """Whether something holds this end up: a column, a wall, a support, a beam that runs through; or, among beams that
        end at one joint, the shear under full load. ``shear``: V2 there (ETABS sign)."""
        node = self.nodes[name][-end][0] if end else self.nodes[name][0][0]
        if self.end_alone(name, end):
            return False
        if self._fixed(node) or any(self.b.frames[g].kind == "column" for g in self.at[node]):
            return True
        if any(node not in (self.nodes[g][0][0], self.nodes[g][-1][0]) for g in self._beams_at(node, name)):
            return True
        return shear > 0 if end else shear < 0

    # ---- trusses ----
    def _holds_chord(self, node: int, u: np.ndarray, truss: str) -> bool:
        """Whether a joint of a chord is kept from moving out of the plane of its truss."""
        across = np.array([-u[1], u[0]]) / max(np.hypot(u[0], u[1]), 1e-9)
        others = [g for g in self.at[node] if self.b.frames[g].truss != truss]
        return self._fixed(node) or any(self.b.frames[g].kind == "column" or abs(float(
            self.direction(g, node)[:2] @ across)) >= ACROSS for g in others)

    def chord(self, f, slab_holds: bool) -> Bracing:
        """In the plane of the truss a chord buckles between its joints, out of it between the members of others that meet it
        at 30 degrees or more. Its line runs over the ridge."""
        own = [self.b.frames[n] for n in self.b.trusses[f.truss].members[f.part]]
        base, places, start = 0.0, [0.0], 0.0
        for g in own:
            if g.name == f.name:
                start = base
            places += [base + s for n, s in self.nodes[g.name] if self._holds_chord(n, self.direction(g.name, n), f.truss)]
            base += g.length
        places = sorted({round(p, 3) for p in [*places, base]})
        end = start + f.length
        near = [(a, b) for a, b in zip(places, places[1:]) if b > start + 1.0 and a < end - 1.0]
        inside = [a - start for a, _ in near] + [near[-1][1] - start]
        panels = _widest([s for _, s in self.nodes[f.name]])
        held = f.part == "top" and slab_holds and self.under_slab(f)
        loose = [self.nodes[g.name][k][0] for g, k in ((own[0], 0), (own[-1], -1))]
        loose = [n for n in loose if not self._holds_chord(n, self.direction(own[0].name if n == loose[0] else own[-1].name, n), f.truss)]
        notes = ["nothing in the model holds the end of this chord sideways: taken as held there"] if loose else []
        return Bracing(panels, panels if held else max(b - a for a, b in near), inside, inside, held, notes=notes)

    def beam(self, f, slab_holds: bool) -> Bracing:
        inside = [0.0, *self.crossed(f.name), f.length]
        held = slab_holds and self.under_slab(f)
        free = self.end_alone(f.name, 0), self.end_alone(f.name, 1)
        return Bracing(f.length, _widest(inside), inside, inside, held, free, (2.0, 2.0) if any(free) else (1.0, 1.0))

    # ---- columns ----
    def _held(self, node: int, along: np.ndarray, column: str) -> bool:
        if self._fixed(node) or self._slab_at(node):
            return True
        return any(abs(float(np.dot(self.direction(g, node)[:2], along[:2]))) >= ALONG for g in self._beams_at(node, column))

    def column(self, f) -> Bracing:
        """The line of columns over each other is followed to the floors that hold it."""
        line = [f.name]
        while (g := self.below.get(self.nodes[line[0]][0][0])) and g not in line:
            line.insert(0, g)
        while (g := self.above.get(self.nodes[line[-1]][-1][0])) and g not in line:
            line.append(g)
        R = axes(f.i, f.j, f.angle)
        joints, base, start = [], 0.0, 0.0
        for name in line:
            if name == f.name:
                start = base
            joints += [(n, base + s) for n, s in self.nodes[name][0 if not joints else 1:]]
            base += self.b.frames[name].length
        end = start + f.length
        lengths, K, own, notes = [], [], [], []
        for along in (R[1], R[2]):                       # x: it moves along its depth; y: along its width
            held = [s for n, s in joints if self._held(n, along, "")]
            low = max((s for s in held if s <= start + 1.0), default=None)
            high = min((s for s in held if s >= end - 1.0), default=None)
            K.append(2.0 if low is None or high is None else 1.0)
            places = [s for s in held if start + 1.0 < s < end - 1.0]
            lo, hi = 0.0 if low is None else low, base if high is None else high
            lengths.append(_widest([lo, *places, hi]))
            own = [lo - start, *(s - start for s in places), hi - start]
        if 2.0 in K:
            notes.append("an end of this column is held by nothing sideways: K = 2.0")
        loaded = any(q.frame == f.name for q in self.b.line_loads)
        return Bracing(lengths[0], lengths[1], own, own, False, (False, False), tuple(K), loaded, notes)

    # ---- braces ----
    def brace(self, f) -> Bracing:
        """Between its joints. Another brace that crosses it holds it in their plane, not out of it."""
        inside = [0.0, *(s for _, s in self.nodes[f.name][1:-1]), f.length]
        return Bracing(_widest(inside), f.length, [0.0, f.length], [0.0, f.length])

    def of(self, f, slab_holds: bool) -> Bracing:
        return self.chord(f, slab_holds) if f.chord else self.beam(f, slab_holds) if f.kind == "beam" else self.brace(f) if f.kind == "brace" else self.column(f)


def _widest(places) -> float:
    return max(b - a for a, b in zip(places, places[1:]))


__all__ = ["Bracing", "Framing"]
