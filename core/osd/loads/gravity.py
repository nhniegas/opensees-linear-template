"""Every load pattern as forces on the nodes and as line loads on the elements."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from osd.loads.panels import slab_strips
from osd.model.building import G
from osd.model.mesh import Mesh


class PatternLoads:
    """``nodal[pattern]``: (nodes, 6) global forces. ``pieces[pattern][element]``: line loads
    in the local axes, ([(a, b, qa, qb)], ...) along 1, 2, 3."""

    def __init__(self, mesh: Mesh):
        self.mesh = mesh
        b = mesh.building
        self.warnings: list[str] = []
        self.global_z: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
        self.sideways: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))   # and its local direction
        self.direct: dict[str, np.ndarray] = {}
        self.lumped: dict[str, np.ndarray] = {}      # vertical load of each pattern as mass sees it
        self.weights: dict[str, np.ndarray] = {}
        self._own: list[tuple] = []
        self.shell_weight: dict[str, np.ndarray] = {}
        dead = [p.name for p in b.patterns.values() if p.self_weight]
        for name in dead:
            self._self_weight(name, b.patterns[name].self_weight)
        strips, self.warnings = getattr(mesh, "strips", None) or slab_strips(b)
        self.warnings = list(self.warnings)
        self._adrift: dict[str, float] = {}       # slab edge corners with no joint: load that moved to the nearest one
        self.strips = strips
        for slab in b.slabs.values():
            if slab.opening:
                continue
            loads = dict(slab.loads)
            for name in dead:
                loads[name] = loads.get(name, 0.0) + (b.patterns[name].self_weight * slab.thickness
                                                      * b.materials[slab.material].weight)
            for name, q in loads.items():
                if q:
                    for support, a, e, t1, t2 in strips.get(slab.name, ()):
                        self._line(name, support, a, e, q * t1, q * t2, z=b.level(slab.story))
        for load in b.line_loads:
            end = b.frames[load.frame].length if load.b is None else load.b
            self._line(load.pattern, load.frame, load.a, end, load.wa, load.wb, load.direction)
        for name, load in self._adrift.items():
            self.warnings.append(f"{name}: {load / 1e3:.0f} kN of slab edges without a beam has no joint at the corner of the "
                                 "slab and goes to the nearest one")
        for name in b.patterns:
            self._lump(name)
        for pattern, frame, a, e, w in self._own:
            self._line(pattern, frame, a, e, w, w)
        for load in b.point_loads:
            self._direct(load.pattern)[mesh.node(load.point)] += load.force
        self.pieces, self.nodal = {}, {}
        for name in b.patterns:
            self._finish(name)

    def _direct(self, pattern: str) -> np.ndarray:
        return self.direct.setdefault(pattern, np.zeros((len(self.mesh.xyz), 6)))

    def _line(self, pattern: str, support: str, a: float, b: float, wa: float, wb: float,
              direction: str = "down", z: float = 0.0) -> None:
        """A line load along a frame, or a downward one along the top of a wall."""
        if not isinstance(support, str):           # a slab edge with no beam: to the joints at its ends
            total, moment = (wa + wb) / 2 * (b - a), (b - a) * (wa * (2 * a + b) + wb * (a + 2 * b)) / 6
            far = moment / math.dist(support.a, support.b)
            for at, load in ((support.a, total - far), (support.b, far)):
                n, off = self._nearest(at, z)
                self._direct(pattern)[n, 2] -= load
                if off > 50.0:
                    self._adrift[pattern] = self._adrift.get(pattern, 0.0) + load
            return
        if support.startswith("wall:"):
            self._on_wall(pattern, support[5:], a, b, wa, wb)
            return
        for k in self.mesh.pieces[support]:
            e = self.mesh.elements[k]
            lo, hi = max(a, e.start), min(b, e.start + e.L)
            if hi - lo > 1e-6:
                w0, w1 = (wa + (wb - wa) * (x - a) / (b - a) for x in (lo, hi))
                line = (lo - e.start, hi - e.start, w0, w1)
                if direction == "down":
                    self.global_z[pattern][k].append(line)
                else:
                    along = {"X": e.R[:, 0], "Y": e.R[:, 1], "2": np.eye(3)[1], "3": np.eye(3)[2]}[direction]
                    self.sideways[pattern][k].append((*line, along))

    def _nearest(self, at: tuple[float, float], z: float) -> tuple[int, float]:
        """The joint of the level closest to a point in plan, and how far it is."""
        xyz = np.array(self.mesh.xyz)
        off = np.hypot(xyz[:, 0] - at[0], xyz[:, 1] - at[1]) + 1e3 * np.abs(xyz[:, 2] - z)
        return int(np.argmin(off)), float(off.min())

    def _on_wall(self, pattern: str, wall: str, a: float, b: float, wa: float, wb: float) -> None:
        top = self.mesh.wall_grid[wall][-1]
        xy = np.array([self.mesh.xyz[n][:2] for n in top])
        s = np.linalg.norm(xy - xy[0], axis=1)
        out = self._direct(pattern)
        for n0, n1, s0, s1 in zip(top, top[1:], s, s[1:]):
            lo, hi = max(a, s0), min(b, s1)
            if hi - lo <= 1e-6:
                continue
            w0, w1 = (wa + (wb - wa) * (x - a) / (b - a) for x in (lo, hi))
            total = (w0 + w1) / 2 * (hi - lo)
            centre = lo + (hi - lo) * (w0 + 2 * w1) / (3 * (w0 + w1)) if w0 + w1 else lo
            share = (centre - s0) / (s1 - s0)
            out[n0, 2] -= total * (1 - share)
            out[n1, 2] -= total * share

    def _lump(self, pattern: str) -> None:
        """ETABS lumps the load a member carries by statics on each element, and the member's own
        weight half to each end of the whole member (wherever other beams cut it): see ``_self_weight``."""
        out = np.zeros(len(self.mesh.xyz))
        down = {k: list(lines) for k, lines in self.global_z.get(pattern, {}).items()}
        for k, lines in self.sideways.get(pattern, {}).items():       # a local load can have a vertical part
            for a, b, wa, wb, along in lines:
                c = -float(along @ self.mesh.elements[k].R[:, 2])
                if abs(c) > 1e-9:
                    down.setdefault(k, []).append((a, b, wa * c, wb * c))
        for k, lines in down.items():
            e = self.mesh.elements[k]
            for a, b, wa, wb in lines:
                total = (wa + wb) / 2 * (b - a)
                centre = a + (b - a) * (wa + 2 * wb) / (3 * (wa + wb)) if wa + wb else a
                out[e.ni] += total * (1 - centre / e.L)
                out[e.nj] += total * centre / e.L
        self.lumped[pattern] = self.lumped.get(pattern, 0.0) + out

    def mass(self, source: dict[str, float]) -> np.ndarray:
        """Tonnes at each node from the patterns of the mass source."""
        out = np.zeros(len(self.mesh.xyz))
        for name, factor in source.items():
            out += factor * (self.lumped[name] + self.weights.get(name, 0.0)
                             - self.direct.get(name, np.zeros((len(out), 6)))[:, 2])
        return self._to_stories(np.maximum(out, 0.0)) / G

    def _to_stories(self, load: np.ndarray) -> np.ndarray:
        """Wall joints between two stories give their mass to the joints above and below, the joints of an
        arch or a truss to its two ends."""
        out = load.copy()
        z = np.array(self.mesh.xyz)[:, 2]
        b = self.mesh.building
        for f in b.frames.values():
            if f.curved == "elevation":
                own = [self.mesh.elements[k] for k in self.mesh.pieces[f.name]]
                for e in own[1:]:
                    share = e.start / f.length
                    out[own[0].ni] += (1 - share) * load[e.ni]
                    out[own[-1].nj] += share * load[e.ni]
                    out[e.ni] = 0.0
        self._trusses_to_ends(out, z)
        levels = np.array([b.base, *[s.elevation for s in b.stories]])
        done = set()
        for grid in self.mesh.wall_grid.values():
            floor = [int(np.abs(levels - z[n]).min() < 1.0) for n in grid[:, 0]]
            at = [k for k, f in enumerate(floor) if f]
            for low, high in zip(at, at[1:]):
                for k in range(low + 1, high):
                    share = (z[grid[k, 0]] - z[grid[low, 0]]) / (z[grid[high, 0]] - z[grid[low, 0]])
                    for c, n in enumerate(grid[k]):
                        if n not in done:
                            done.add(n)
                            out[grid[low, c]] += (1 - share) * load[n]
                            out[grid[high, c]] += share * load[n]
                            out[n] = 0.0
        return out

    def _trusses_to_ends(self, out: np.ndarray, z: np.ndarray) -> None:
        """A truss with a chord in a rigid floor sways with it: its other joints give their mass to its bearing points.
        A truss carried by another one comes first. A truss under no rigid floor keeps its mass at its joints: the bracing of
        the roof takes the earthquake force from there to the columns."""
        b = self.mesh.building
        floors = [b.level(s) for s in b.diaphragms if any(q.name == s for q in b.stories)]
        waiting = {}
        for t in b.trusses.values():
            if not any(p is not None and abs(p[2] - f) < 1.0 for chord in t.joints.values() for p in chord for f in floors):
                continue
            i, j = (self.mesh.node(p) for p in t.ends)
            a, e = np.array(t.ends[0][:2]), np.array(t.ends[1][:2])
            own = {n for name in t.names for k in self.mesh.pieces[name] for n in (self.mesh.elements[k].ni, self.mesh.elements[k].nj)}
            own = [n for n in own - {i, j} if not any(abs(z[n] - f) < 1.0 for f in floors)]
            waiting[t.name] = (i, j, own, [float((np.array(self.mesh.xyz[n][:2]) - a) @ (e - a)) / t.span ** 2 for n in own])
        columns = {self.mesh.node(p) for f in b.frames.values() if f.kind == "column" for p in (f.i, f.j)}
        while waiting:
            ends = {n for i, j, *_ in waiting.values() for n in (i, j)} - columns
            free = [t for t, (*_, own, _) in waiting.items() if not ends.intersection(own)] or list(waiting)[:1]
            for t in free:
                i, j, own, shares = waiting.pop(t)
                for n, share in zip(own, shares):
                    if n not in columns:
                        out[i] += (1 - share) * out[n]
                        out[j] += share * out[n]
                        out[n] = 0.0

    def _self_weight(self, pattern: str, factor: float) -> None:
        b = self.mesh.building
        for f in b.frames.values():
            section = b.sections[f.section]
            w = factor * section.line_weight(b.materials[section.material]) * f.mods.get("W", 1.0)
            # beams weigh between the column faces, columns over their full height (as ETABS)
            i, j = self.mesh.offsets[f.name] if f.kind == "beam" else (0.0, 0.0)
            self._own.append((pattern, f.name, i, f.length - j, w))
            own = [self.mesh.elements[k] for k in self.mesh.pieces[f.name]]
            weights = self.weights.setdefault(pattern, np.zeros(len(self.mesh.xyz)))
            # half to each end; a curved member piece by piece, as its weight is not on the line between its ends
            for part in [[e] for e in own] if f.path else [own]:
                lo, hi = max(part[0].start, i), min(part[-1].start + part[-1].L, f.length - j)
                half = w * max(hi - lo, 0.0) / 2
                weights[part[0].ni] += half
                weights[part[-1].nj] += half
        for k, shell in enumerate(self.mesh.shells):
            wall = b.walls[shell.wall]
            p = np.array([self.mesh.xyz[n] for n in shell.nodes])
            area = np.linalg.norm(p[1] - p[0]) * np.linalg.norm(p[3] - p[0])
            weight = factor * area * wall.thickness * b.materials[wall.material].weight
            for n in shell.nodes:
                self._direct(pattern)[n, 2] -= weight / 4
            self.shell_weight.setdefault(pattern, np.zeros(len(self.mesh.shells)))[k] = weight

    def _finish(self, pattern: str) -> None:
        nodal = np.array(self.direct.get(pattern, np.zeros((len(self.mesh.xyz), 6))), dtype=float)
        pieces = {}
        down, side = self.global_z.get(pattern, {}), self.sideways.get(pattern, {})
        for k in [*down, *(k for k in side if k not in down)]:
            e = self.mesh.elements[k]
            lines = [(*x, -e.R[:, 2]) for x in down.get(k, ())] + side.get(k, [])   # with the local components
            local = tuple([(a, b, wa * v[d], wb * v[d]) for a, b, wa, wb, v in lines if abs(v[d]) > 1e-9]
                          for d in range(3))
            pieces[k] = local
            f = e.joint_forces(local)
            nodal[e.ni] += f[:6]
            nodal[e.nj] += f[6:]
        self.pieces[pattern], self.nodal[pattern] = pieces, nodal

    def combine(self, factors: dict[str, float]) -> np.ndarray:
        out = np.zeros((len(self.mesh.xyz), 6))
        for name, factor in factors.items():
            out += factor * self.nodal[name]
        return out
