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


class Engine:
    sections = 1_000_000                         # member section tags start here, clear of the walls

    def __init__(self, mesh: Mesh, mass: np.ndarray):
        """``mass``: tonnes at each node (from the mass source)."""
        self.mesh, self.b = mesh, mesh.building
        self.xyz = np.array(mesh.xyz)
        self.node_mass = mass.copy()
        self.floors = self._floors()
        self.springs: list[tuple[int, int, float]] = []       # lower node, upper node, P / h
        self.built = False

    # ---- diaphragms ----
    def _floors(self) -> list[Floor]:
        out, used = [], len(self.xyz)
        for story in self.b.stories:
            name = self.b.diaphragms.get(story.name)
            if not name:
                continue
            nodes = np.nonzero(np.abs(self.xyz[:, 2] - story.elevation) < 1.0)[0]
            if len(nodes) < 2:
                continue
            m, xy = self.node_mass[nodes], self.xyz[nodes, :2]
            total = m.sum()
            x, y = (m @ xy) / total if total > 0 else xy.mean(axis=0)
            inertia = float(m @ ((xy - (x, y)) ** 2).sum(axis=1))
            low, high = xy.min(axis=0), xy.max(axis=0)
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
        for point, dofs in self.b.supports.items():
            flags = [int(d in dofs.split()) for d in ("UX", "UY", "UZ", "RX", "RY", "RZ")]
            n = self.mesh.node(point)
            self.fixed[n] = flags
            ops.fix(n + 1, *flags)
        self.transf = 0
        for k, e in enumerate(self.mesh.elements):
            self._member(k + 1, e)
        self._shells(len(self.mesh.elements) + 1)
        for floor in self.floors:
            tag = floor.master + 1
            ops.node(tag, floor.x, floor.y, floor.z)
            ops.fix(tag, 0, 0, 1, 1, 1, 0)
            ops.mass(tag, floor.mass, floor.mass, 0.0, 0.0, 0.0, floor.inertia)
            free = [int(n) + 1 for n in floor.nodes]
            ops.rigidDiaphragm(3, tag, *free)
        first = len(self.mesh.elements) + len(self.mesh.shells) + 1
        for k, (low, high, rate) in enumerate(self.springs):
            ops.uniaxialMaterial("Elastic", first + k, -rate)
            ops.element("zeroLength", first + k, low + 1, high + 1, "-mat", first + k, first + k, "-dir", 1, 2)
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear", False, False, True)      # factor once
        ops.analysis("Static", "-noWarnings")
        self.built, self.solved = True, 0
        self.last = np.zeros((len(self.xyz) + len(self.floors), 6))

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
            ops.element("ShellDKGQ", tag + k, *(n + 1 for n in shell.nodes), sections[key])
            self.shell_tags[k] = tag + k

    @staticmethod
    def _shell_section(s: int, mat, t: float, m: dict) -> None:
        """In-plane stiffness by direction (f11, f22, f12); plate stiffness from m22."""
        f1, f2, f12 = (m.get(k, 1.0) for k in ("f11", "f22", "f12"))
        plate = m.get("m22", 1.0)
        if f1 == f2 == f12:
            ops.section("ElasticMembranePlateSection", s, mat.E * f2, mat.nu, t, 0.0, plate / f2)
            return
        # ETABS scales the entries of D = E/(1-nu2) [1 nu; nu 1]: f11 on the first, f22 on the second
        nu12 = mat.nu * np.sqrt(f1 * f2) / f2       # nu12 E2 = nu21 E1
        nu21 = mat.nu * np.sqrt(f1 * f2) / f1
        ops.nDMaterial("ElasticOrthotropicPlaneStress", 10 * s, mat.E * f1, mat.E * f2, nu12, nu21, mat.Gs * f12, 0.0)
        ops.nDMaterial("PlateFromPlaneStress", 10 * s + 1, 10 * s, mat.Gs)
        # five layers whose outer ones are thinned would change the plate; its stiffness follows f here
        ops.section("LayeredShell", s, 5, *(v for _ in range(5) for v in (10 * s + 1, t / 5)))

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
        return out

    def modes(self, count: int = 12) -> Modes:
        if not self.built:
            self.build()
        limit = 3 * len(self.floors) + 2 * int((self.node_mass > 0).sum())
        count = min(count, max(limit - 1, 1))
        values = np.array(ops.eigen("-genBandArpack", count))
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
                if abs(e.R[0, 2]) > 0.7:
                    low, high = (e.ni, e.nj) if rise > 0 else (e.nj, e.ni)
                    springs.append((low, high, -axial[k] / abs(rise)))
            springs += self._wall_springs()
            self.springs = [s for s in springs if abs(s[2]) > 1e-9]
            now = np.array([s[2] for s in springs])
            self.built = False
            if previous is not None and np.abs(now - previous).max() <= tolerance * max(np.abs(now).max(), 1e-9):
                return step + 1
            previous = now
        return most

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
