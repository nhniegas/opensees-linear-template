"""Every load pattern as forces on the nodes and as line loads on the elements."""
from __future__ import annotations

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
        self.direct: dict[str, np.ndarray] = {}
        self.lumped: dict[str, np.ndarray] = {}      # vertical load of each pattern as mass sees it
        self.weights: dict[str, np.ndarray] = {}
        self._own: list[tuple] = []
        self.shell_weight: dict[str, np.ndarray] = {}
        dead = [p.name for p in b.patterns.values() if p.self_weight]
        for name in dead:
            self._self_weight(name, b.patterns[name].self_weight)
        strips, self.warnings = slab_strips(b)
        self.strips = strips
        for slab in b.slabs.values():
            loads = dict(slab.loads)
            for name in dead:
                loads[name] = loads.get(name, 0.0) + (b.patterns[name].self_weight * slab.thickness
                                                      * b.materials[slab.material].weight)
            for name, q in loads.items():
                if q:
                    for support, a, e, t1, t2 in strips.get(slab.name, ()):
                        self._line(name, support, a, e, q * t1, q * t2)
        for load in b.line_loads:
            end = b.frames[load.frame].length if load.b is None else load.b
            self._line(load.pattern, load.frame, load.a, end, load.wa, load.wb)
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

    def _line(self, pattern: str, support: str, a: float, b: float, wa: float, wb: float) -> None:
        """A downward line load along a frame or the top of a wall."""
        if support.startswith("wall:"):
            self._on_wall(pattern, support[5:], a, b, wa, wb)
            return
        for k in self.mesh.pieces[support]:
            e = self.mesh.elements[k]
            lo, hi = max(a, e.start), min(b, e.start + e.L)
            if hi - lo > 1e-6:
                w0, w1 = (wa + (wb - wa) * (x - a) / (b - a) for x in (lo, hi))
                self.global_z[pattern][k].append((lo - e.start, hi - e.start, w0, w1))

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
        weight half to each end of the whole member (wherever other beams cut it)."""
        out = np.zeros(len(self.mesh.xyz))
        for k, lines in self.global_z.get(pattern, {}).items():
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
        """Wall joints between two stories give their mass to the joints above and below."""
        out = load.copy()
        z = np.array(self.mesh.xyz)[:, 2]
        b = self.mesh.building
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

    def _self_weight(self, pattern: str, factor: float) -> None:
        b = self.mesh.building
        for f in b.frames.values():
            section = b.sections[f.section]
            w = factor * section.area * b.materials[section.material].weight * f.mods.get("W", 1.0)
            # beams weigh between the column faces, columns over their full height (as ETABS)
            i, j = self.mesh.offsets[f.name] if f.kind == "beam" else (0.0, 0.0)
            self._own.append((pattern, f.name, i, f.length - j, w))
            half = w * (f.length - i - j) / 2
            ks = self.mesh.pieces[f.name]
            weights = self.weights.setdefault(pattern, np.zeros(len(self.mesh.xyz)))
            weights[self.mesh.elements[ks[0]].ni] += half
            weights[self.mesh.elements[ks[-1]].nj] += half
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
        for k, lines in self.global_z.get(pattern, {}).items():
            e = self.mesh.elements[k]
            down = -e.R[:, 2]                      # the local components of a unit load downward
            local = tuple([(a, b, wa * c, wb * c) for a, b, wa, wb in lines] if abs(c) > 1e-9 else []
                          for c in down)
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
