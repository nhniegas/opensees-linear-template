"""The OpenSees model: nodes, members, shells, rigid diaphragms and P-Delta, and its solutions.

The model is linear. P-Delta is the constant geometric stiffness of the gravity loads
(ETABS: preset P-Delta, iterative), as a horizontal spring of stiffness -P/h between the ends
of every column and wall strip. One factorization then serves every load case and the modes.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import openseespy.opensees as ops

from osd.model.mesh import Mesh

FEW_MASSES = 40           # up to this many modes in all, they are solved exactly from the flexibility


@dataclass
class Floor:
    """A rigid diaphragm: its nodes and the node at its centre of mass."""

    story: str
    name: str
    master: int
    nodes: np.ndarray
    x: float
    y: float
    z: float
    mass: float
    inertia: float
    width: tuple[float, float] = (0.0, 0.0)      # plan size along X and Y
    centre: tuple[float, float] = (0.0, 0.0)     # middle of the plan


@dataclass
class Modes:
    omega2: np.ndarray
    shapes: np.ndarray                           # (modes, nodes, 6), mass-normalized
    participation: np.ndarray                    # (modes, 3): X, Y, RZ about the centre of mass
    total: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def periods(self) -> np.ndarray:
        return 2 * np.pi / np.sqrt(self.omega2)

    @property
    def mass_ratio(self) -> np.ndarray:
        return self.participation ** 2 / self.total


def _on_slab(outlines, xy: np.ndarray) -> np.ndarray:
    """Which joints lie in or on the edge of a slab."""
    import shapely

    area = shapely.union_all([shapely.make_valid(shapely.Polygon(o)).buffer(2.0) for o in outlines])
    shapely.prepare(area)
    return shapely.contains_xy(area, xy[:, 0], xy[:, 1])


class Engine:
    # of the OpenSees shells, ASDShellQ4 is the closest to the ETABS one (benchmark wall1)
    shell_element = "ASDShellQ4"
    anchor = 20.0                                # stiffness of the beam anchorage in a wall, times the beam EI
    sections = 1_000_000                         # member section tags start here, clear of the walls

    def __init__(self, mesh: Mesh, mass: np.ndarray):
        """``mass``: tonnes at each node (from the mass source)."""
        self.mesh, self.b = mesh, mesh.building
        self.xyz = np.array(mesh.xyz)
        self.node_mass = mass.copy()
        self.floors = self._floors()
        self.springs: list[tuple] = []       # lower node, upper node, P / h (across: P / L and the axis of a member that is not upright)
        self.buckling = float("inf")         # the P-Delta loads times this buckle the structure, by its first-order forces
        self.built = False

    # ---- diaphragms ----
    def _floors(self) -> list[Floor]:
        out, used = [], len(self.xyz)
        framed = {n for e in self.mesh.elements for n in (e.ni, e.nj)
                  if abs(self.xyz[e.ni, 2] - self.xyz[e.nj, 2]) < 1.0}
        for story in self.b.stories:
            name = self.b.diaphragms.get(story.name)
            if not name:
                continue
            nodes = np.nonzero(np.abs(self.xyz[:, 2] - story.elevation) < 1.0)[0]
            outlines = [s.outline for s in self.b.slabs.values()
                        if s.story == story.name and not s.opening and s.diaphragm == name]
            if self.b.loose_joints and outlines:
                # a column that passes a slab with no beam or slab corner at it is not held there either
                corner = np.concatenate([np.array(o, float) for o in outlines])
                met = np.array([n in framed or np.abs(corner - self.xyz[n, :2]).sum(1).min() < 2.0 for n in nodes])
                nodes = nodes[_on_slab(outlines, self.xyz[nodes, :2]) & met]
            if len(nodes) < 2:
                continue
            m, xy = self.node_mass[nodes], self.xyz[nodes, :2]
            total = m.sum()
            x, y = (m @ xy) / total if total > 0 else xy.mean(axis=0)
            inertia = float(m @ ((xy - (x, y)) ** 2).sum(axis=1))
            extent = np.concatenate([xy, *[np.array(o, float) for o in outlines]])
            low, high = extent.min(axis=0), extent.max(axis=0)
            out.append(Floor(story.name, name, used, nodes, float(x), float(y), story.elevation, float(total),
                             inertia, (float(high[0] - low[0]), float(high[1] - low[1])),
                             (float(high[0] + low[0]) / 2, float(high[1] + low[1]) / 2)))
            used += 1
        return out

    # ---- the OpenSees domain ----
    def build(self) -> None:
        ops.wipe()
        self.log = os.path.join(tempfile.gettempdir(), f"osd_opensees_{os.getpid()}.txt")
        ops.logFile(self.log, "-noEcho")
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        on_floor = np.zeros(len(self.xyz), bool)
        for floor in self.floors:
            on_floor[floor.nodes] = True
        for n, p in enumerate(self.xyz.tolist()):
            ops.node(n + 1, *p)
            if self.node_mass[n] > 0 and not on_floor[n]:
                m = float(self.node_mass[n])
                ops.mass(n + 1, m, m, 0.0, 0.0, 0.0, 0.0)
        self.fixed = np.zeros((len(self.xyz), 6), bool)
        for n, dofs in self.mesh.supports.items():
            flags = [int(d in dofs) for d in ("UX", "UY", "UZ", "RX", "RY", "RZ")]
            self.fixed[n] = flags
            ops.fix(n + 1, *flags)
        self.transf = 0
        for k, e in enumerate(self.mesh.elements):
            self._member(k + 1, e)
        self._shells(len(self.mesh.elements) + 1)
        self._anchors()
        for floor in self.floors:
            tag = floor.master + 1
            ops.node(tag, floor.x, floor.y, floor.z)
            ops.fix(tag, 0, 0, 1, 1, 1, 0)
            ops.mass(tag, floor.mass, floor.mass, 0.0, 0.0, 0.0, floor.inertia)
            free = [int(n) + 1 for n in floor.nodes]
            ops.rigidDiaphragm(3, tag, *free)
        first = len(self.mesh.elements) + len(self.mesh.shells) + 1
        for k, (low, high, rate, *axis) in enumerate(self.springs):
            ops.uniaxialMaterial("Elastic", first + k, -rate)
            turn = ("-dir", 2, 3, "-orient", *axis[0][0].tolist(), *axis[0][1].tolist()) if axis else ("-dir", 1, 2)
            ops.element("zeroLength", first + k, low + 1, high + 1, "-mat", first + k, first + k, *turn)
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear", False, False, True)      # factor once
        ops.analysis("Static", "-noWarnings")
        self.built, self.solved = True, 0
        self.last = np.zeros((len(self.xyz) + len(self.floors), 6))
        self.shell_forces = self.last_shell = np.zeros((len(self.mesh.shells), 4, 6))

    def _member(self, tag: int, e) -> None:
        self.transf += 1
        # OpenSees local axes: x along the member, y = ETABS 2, z = ETABS 3
        rigid = []
        if e.ri or e.rj:
            rigid = ["-jntOffset", *(e.R[0] * e.ri).tolist(), *(-e.R[0] * e.rj).tolist()]
        ops.geomTransf("Linear", self.transf, *e.R[2].tolist(), *rigid)
        stretch = e.flex / e.L                    # axial and torsion act over the whole length
        A, J = e.A * stretch, e.J * stretch
        i, j = e.ni + 1, e.nj + 1
        if not (e.rel_i or e.rel_j):
            # not ElasticTimoshenkoBeam: it silently ignores -jntOffset, so the rigid zones vanish
            ops.section("Elastic", self.sections + tag, e.E, A, e.I33, e.I22, e.Gs, J, e.As2 / A, e.As3 / A)
            ops.beamIntegration("Legendre", tag, self.sections + tag, 3)
            ops.element("elasticForceBeamColumn", tag, i, j, self.transf, tag)
            return
        ei, ej = e.rel_i.split(), e.rel_j.split()
        if "T" in ei + ej:
            J *= 1e-9
        codes, inertia = [], []
        for name, I, As in (("M2", e.I22, e.As3), ("M3", e.I33, e.As2)):
            code = (name in ei) + 2 * (name in ej)
            codes.append(code)
            # with one end released, this inertia gives the stiffness of the shear-flexible member
            alpha = 3 * e.E * I / (e.Gs * As * e.flex ** 2)
            if code == 0 and (e.rel_i or e.rel_j):
                alpha *= 4                         # both ends held: the lateral stiffness
            inertia.append(I / (1 + alpha))
        ops.element("elasticBeamColumn", tag, i, j, A, e.E, e.Gs, J, *inertia, self.transf,
                    "-releasez", codes[1], "-releasey", codes[0])

    def _shells(self, tag: int) -> None:
        self.shell_tags = {}
        sections = {}
        for k, shell in enumerate(self.mesh.shells):
            wall = self.b.walls[shell.wall]
            m, mat = wall.mods, self.b.materials[wall.material]
            key = (wall.material, wall.thickness, tuple(sorted(m.items())))
            if key not in sections:
                s = len(sections) + 1
                sections[key] = s
                self._shell_section(s, mat, wall.thickness, m)
            ops.element(self.shell_element, tag + k, *(n + 1 for n in shell.nodes), sections[key])
            self.shell_tags[k] = tag + k

    def _anchors(self) -> None:
        """A beam that frames into a wall in its plane is anchored in it: a stiff member without axial
        stiffness from the beam end to the next wall joint turns the beam end with the wall panel.
        (The drilling stiffness of the shells alone lets the beam end turn almost freely.)"""
        links = {}
        beams = [e for e in self.mesh.elements if abs(e.R[0, 2]) < 0.1]
        ends = [(n, e) for e in beams for n in (e.ni, e.nj)]
        for grid in self.mesh.wall_grid.values():
            place = {int(n): (k, c) for (k, c), n in np.ndenumerate(grid)}
            d = self.xyz[grid[0, -1]] - self.xyz[grid[0, 0]]
            d = d / np.linalg.norm(d)
            for n, e in ends:
                if n in place and abs(e.R[0] @ d) > 0.5:
                    k, c = place[n]
                    for side in (c - 1, c + 1):
                        if 0 <= side < grid.shape[1]:
                            links[n, int(grid[k, side])] = e
        first = 2_000_000
        for k, ((n, m), e) in enumerate(sorted(links.items(), key=lambda v: v[0])):
            axis = self.xyz[m] - self.xyz[n]
            length = np.linalg.norm(axis)
            normal = np.cross(axis / length, [0, 0, 1.0])       # bending in the plane of the wall
            self.transf += 1
            ops.geomTransf("Linear", self.transf, *normal.tolist())
            ops.element("elasticBeamColumn", first + k, n + 1, m + 1, 1.0, 1.0, 1.0, 1.0, 1.0,
                        self.anchor * e.E * e.I33, self.transf, "-releasez", 2, "-releasey", 0)

    @staticmethod
    def _shell_section(s: int, mat, t: float, m: dict) -> None:
        """A wall section with the six ETABS modifiers, in three equal layers.

        OpenSees counts a layer at its middle, so the core gives only in-plane stiffness and the
        outer layers all of the bending: outer = 1.125 m, core = 3 f - 2.25 m, for each of the two
        directions and the shear. (nDMaterial ElasticOrthotropicPlaneStress with
        PlateFromPlaneStress crashes OpenSees 3.8; ElasticOrthotropic in LayeredShell works.)"""
        pairs = [(m.get(f, 1.0), m.get(b, 1.0)) for f, b in (("f11", "m11"), ("f22", "m22"), ("f12", "m12"))]
        layers = []
        for k, layer in enumerate(("outer", "core")):
            e1, e2, g = (max(1.125 * b if layer == "outer" else 3 * f - 2.25 * b, 1e-4) for f, b in pairs)
            nu = mat.nu * np.sqrt(e1 / e2)
            tag = 10 * s + k
            ops.nDMaterial("ElasticOrthotropic", tag, mat.E * e1, mat.E * e2, mat.E * e2, nu, 0.0, 0.0,
                           mat.Gs * g, mat.Gs, mat.Gs)
            layers.append(tag)
        outer, core = layers
        ops.section("LayeredShell", s, 3, outer, t / 3, core, t / 3, outer, t / 3)

    # ---- solutions ----
    def solve(self, forces: np.ndarray, floor_forces: np.ndarray | None = None) -> np.ndarray:
        """Displacements (nodes + floors, 6) under nodal forces and floor (Fx, Fy, Mz)."""
        if not self.built:
            self.build()
        self.solved += 1
        t = self.solved
        ops.timeSeries("Constant", t)
        ops.pattern("Plain", t, t)
        for n in np.nonzero(np.abs(forces).max(axis=1) > 1e-9)[0]:
            ops.load(int(n) + 1, *forces[n].tolist())
        if floor_forces is not None:
            for floor, (fx, fy, mz) in zip(self.floors, floor_forces):
                ops.load(floor.master + 1, float(fx), float(fy), 0.0, 0.0, 0.0, float(mz))
        if ops.analyze(1) != 0:
            raise RuntimeError("OpenSees could not solve the model: look for unsupported or loose parts "
                               f"(osd check). Log: {self.log}")
        total = np.array([ops.nodeDisp(n + 1) for n in range(len(self.last))])
        out, self.last = total - self.last, total
        if self.shell_tags:                      # nodal forces of the shells, (shells, 4, 6)
            now = np.array([ops.eleForce(t) for t in self.shell_tags.values()]).reshape(-1, 4, 6)
            self.shell_forces, self.last_shell = now - self.last_shell, now
        return out

    def modes(self, count: int = 12) -> Modes:
        if not self.built:
            self.build()
        on = np.concatenate([f.nodes for f in self.floors]) if self.floors else np.array([], int)
        loose = [(n, d) for n in range(len(self.xyz)) if self.node_mass[n] > 0 and n not in set(on.tolist())
                 for d in (0, 1) if not self.fixed[n, d]]
        limit = 3 * len(self.floors) + len(loose)
        found = None
        if limit > FEW_MASSES and count <= limit // 2:       # ARPACK stops when most of the modes are asked for
            try:
                found = np.array(ops.eigen("-genBandArpack", count))
            except ops.OpenSeesError:
                pass
        if found is None or len(found) < count:
            values, shapes = self._modes_by_flexibility(min(count, limit), loose)
        else:
            values = found
            shapes = np.array([[ops.nodeEigenvector(n + 1, k + 1) for n in range(len(self.last))]
                               for k in range(count)])
        m = np.zeros((len(self.last), 3))                    # X, Y mass and rotational inertia
        on_floor = np.concatenate([f.nodes for f in self.floors]) if self.floors else np.array([], int)
        m[:len(self.xyz), 0] = m[:len(self.xyz), 1] = self.node_mass
        m[on_floor] = 0.0
        for f in self.floors:
            m[f.master] = f.mass, f.mass, f.inertia
        free = np.ones((len(self.last), 6), bool)
        free[:len(self.xyz)] = ~self.fixed
        m[:, 0] *= free[:, 0]
        m[:, 1] *= free[:, 1]
        index = (0, 1, 5)
        norm = np.array([sum((s[:, d] ** 2 * m[:, c]).sum() for c, d in enumerate(index)) for s in shapes])
        shapes = shapes / np.sqrt(norm)[:, None, None]
        part = np.array([[(s[:, d] * m[:, c]).sum() for c, d in enumerate(index)] for s in shapes])
        self.mass_matrix = m
        full = self.node_mass.sum()                          # ETABS counts the mass on supports too
        total = np.array([full, full, max(m[:, 2].sum(), 1e-9)])
        return Modes(values, shapes, part, total)

    def _modes_by_flexibility(self, count: int, loose) -> tuple[np.ndarray, np.ndarray]:
        """All the modes of a model with few masses (ARPACK cannot return the last ones): the
        displacements under a unit force on each mass give the flexibility, a small exact problem."""
        dofs = [(f.master, d, m) for f in self.floors for d, m in ((0, f.mass), (1, f.mass), (5, f.inertia))]
        dofs += [(n, d, self.node_mass[n]) for n, d in loose]
        n = len(self.xyz)
        response = []
        for node, d, _ in dofs:
            load = np.zeros((len(self.last), 6))
            load[node, d] = 1e6
            response.append(self.solve(load[:n], load[n:][:, [0, 1, 5]]) / 1e6)
        response = np.array(response)
        nodes, dirs, mass = (np.array(v) for v in zip(*dofs))
        root = np.sqrt(mass)
        flex = response[:, nodes, dirs]
        inverse, vectors = np.linalg.eigh((flex + flex.T) / 2 * np.outer(root, root))
        order = [k for k in np.argsort(inverse)[::-1][:count] if inverse[k] > 1e-12 * inverse.max()]     # a floor without mass has no mode
        values = 1.0 / inverse[order]
        shapes = np.array([np.einsum("d,dnj->nj", vectors[:, k] * root, response) * w
                           for k, w in zip(order, values)])
        return values, shapes

    # ---- P-Delta ----
    def set_pdelta(self, loads: np.ndarray, forces_of, tolerance: float = 1e-3, most: int = 6) -> int:
        """Find the P/h springs of the gravity loads ``loads`` by iteration. ``forces_of(U)``
        gives the axial force (tension positive) of every element at its lower end."""
        previous = None
        for step in range(most):
            self.build()
            u = self.solve(loads)
            axial = forces_of(u)
            springs = []
            for k, e in enumerate(self.mesh.elements):
                rise = e.R[0, 2] * e.L
                if self.mesh.building.frames[e.frame].kind != "brace" and abs(e.R[0, 2]) > 0.7:
                    low, high = (e.ni, e.nj) if rise > 0 else (e.nj, e.ni)
                    springs.append((low, high, -axial[k] / abs(rise)))
                else:                                   # chords, arches and braces: across the member, either way
                    springs.append((e.ni, e.nj, -axial[k] / e.L, e.R))
            springs += self._wall_springs()
            self.springs = [s for s in springs if abs(s[2]) > 1e-9]
            if previous is None:
                self.buckling = self._buckling()
                if self.buckling <= 1.0:
                    raise RuntimeError(self._buckled())
            now = np.array([s[2] for s in springs])
            self.built = False
            if previous is not None and np.abs(now - previous).max() <= tolerance * max(np.abs(now).max(), 1e-9):
                return step + 1
            previous = now
        return most

    def _buckling(self) -> float:
        """The factor on the P-Delta loads at which the structure buckles, from the springs of their first-order forces, with the
        model as built: without springs."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import ArpackError, LinearOperator, eigs

        own = [s for s in self.springs if abs(s[2]) > 1e-6]
        if not own or max(s[2] for s in own) <= 0:
            return float("inf")
        rows, columns, values = [], [], []
        for k, (low, high, rate, *axis) in enumerate(own):
            for q, way in enumerate(axis[0][1:] if axis else np.eye(3)[:2]):
                rows += [2 * k + q] * 6
                columns += [3 * high + d for d in range(3)] + [3 * low + d for d in range(3)]
                values += [*way, *(-way)]
        n = len(self.xyz)
        across = coo_matrix((values, (rows, columns)), (2 * len(own), 3 * n)).tocsr()
        rate = np.repeat([s[2] for s in own], 2)

        def once(v):
            load = np.zeros((n, 6))
            load[:, :3] = (across.T @ (rate * np.real(v).ravel())).reshape(n, 3)
            top = max(np.abs(load).max(), 1e-30)
            u = self.solve(load * (1e6 / top))                # small loads would be left out
            self.shape = u[:n]
            return across @ u[:n, :3].ravel() * (top / 1e6)
        size = 2 * len(own)
        start = np.random.default_rng(1).normal(size=size)
        try:
            if size < 12:
                found = np.linalg.eigvals(np.array([once(v) for v in np.eye(size)]).T)
            else:
                found, shapes = eigs(LinearOperator((size, size), once, dtype=float), k=1, which="LR", v0=start, tol=1e-3, ncv=min(size, 20))
                once(shapes[:, 0])
        except ArpackError:
            return float("nan")
        top = float(np.real(found).max())
        return 1.0 / top if top > 0 else float("inf")

    def _buckled(self) -> str:
        move = np.abs(self.shape[:, :3])
        n, way = np.unravel_index(move.argmax(), move.shape)
        names = sorted({e.frame for e in self.mesh.elements if n in (e.ni, e.nj)})
        return (f"The structure buckles under {self.buckling:.2f} of its P-Delta loads: it moves in {'XYZ'[way]} most, at "
                f"{', '.join(names[:5])}. Look for a frame, a roof or a chord that nothing braces (osd check)")

    def _wall_springs(self) -> list[tuple[int, int, float]]:
        out = []
        for k, tag in self.shell_tags.items():
            f = np.array(ops.eleForce(tag)).reshape(4, 6)      # forces on the element at its nodes
            a, b, c, d = self.mesh.shells[k].nodes
            h = self.xyz[d][2] - self.xyz[a][2]
            for low, high, p in ((a, d, (f[0, 2] - f[3, 2]) / 2), (b, c, (f[1, 2] - f[2, 2]) / 2)):
                out.append((low, high, p / h))
        return out

    def reactions(self) -> np.ndarray:
        """Reactions of the total of the cases solved so far, (nodes, 6), at the supports only
        (elsewhere OpenSees reports the forces of the rigid floors)."""
        ops.reactions()
        out = np.zeros((len(self.xyz), 6))
        for n in np.nonzero(self.fixed.any(axis=1))[0]:
            out[n] = ops.nodeReaction(int(n) + 1)
        return out * self.fixed

    def modal_reactions(self, shape: np.ndarray, omega2: float) -> np.ndarray:
        """Support reactions of a mode shape: the static solution under its inertia forces."""
        load = np.zeros((len(self.last), 6))
        load[:, [0, 1, 5]] = shape[:, [0, 1, 5]] * self.mass_matrix * omega2
        n = len(self.xyz)
        before = self.reactions()
        self.solve(load[:n], load[n:][:, [0, 1, 5]])
        return self.reactions() - before
