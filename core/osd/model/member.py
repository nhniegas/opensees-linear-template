"""Stiffness, fixed-end forces and internal forces of one straight prismatic member.

Includes shear deformation, rigid end zones and end releases, as ETABS does. Local degrees
of freedom at each end: u1 u2 u3 r1 r2 r3. Loads are force per length along local 1, 2, 3 as
pieces (a, b, qa, qb), measured from joint I.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_GX, _GW = np.polynomial.legendre.leggauss(4)     # exact for the polynomials met here


def axes(i, j, angle: float = 0.0) -> np.ndarray:
    """Rows: local 1, 2, 3 in global axes (ETABS defaults, turned by ``angle`` about 1)."""
    e1 = np.asarray(j, float) - np.asarray(i, float)
    e1 /= np.linalg.norm(e1)
    if abs(e1[2]) > 0.999999:                      # vertical: 2 along +X
        e2 = np.array([1.0, 0.0, 0.0])
    else:                                          # else 2 lies in the vertical plane, upward
        e2 = np.array([0.0, 0.0, 1.0]) - e1[2] * e1
        e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    if angle:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        e2, e3 = c * e2 + s * e3, -s * e2 + c * e3
    return np.array([e1, e2, e3])


def bending(EI: float, GAs: float, L: float) -> np.ndarray:
    """4 x 4 stiffness for (v1, t1, v2, t2), t = dv/dx, with shear deformation."""
    phi = 12 * EI / (GAs * L * L) if GAs else 0.0
    c = EI / (L ** 3 * (1 + phi))
    return c * np.array([[12, 6 * L, -12, 6 * L],
                         [6 * L, (4 + phi) * L * L, -6 * L, (2 - phi) * L * L],
                         [-12, -6 * L, 12, -6 * L],
                         [6 * L, (2 - phi) * L * L, -6 * L, (4 + phi) * L * L]])


def fixed_end(EI: float, GAs: float, L: float, pieces) -> np.ndarray:
    """End forces (V1, M1, V2, M2) holding a loaded fixed-fixed span; loads along +v."""
    r1 = r2 = t1 = t2 = 0.0
    for a, b, qa, qb in pieces:
        if b - a <= 1e-9:
            continue
        x = (a + b) / 2 + (b - a) / 2 * _GX
        w = (b - a) / 2 * _GW * (qa + (qb - qa) * (x - a) / (b - a))
        r1 += np.sum(w * (L - x)) / L
        r2 += np.sum(w * x) / L
        # end slopes of the simple span under point loads w at x (positive along +v)
        t1 += np.sum(w * x * (L - x) * (2 * L - x)) / (6 * L * EI)
        t2 -= np.sum(w * x * (L - x) * (L + x)) / (6 * L * EI)
    s = 1.0 / (GAs * L) if GAs else 0.0
    f = np.array([[L / (3 * EI) + s, -L / (6 * EI) + s], [-L / (6 * EI) + s, L / (3 * EI) + s]])
    m1, m2 = np.linalg.solve(f, [-t1, -t2])
    v = (m1 + m2) / L
    return np.array([-r1 + v, m1, -r2 - v, m2])


def release(k: np.ndarray, f0: np.ndarray, dofs) -> tuple[np.ndarray, np.ndarray]:
    """Condense the released degrees of freedom out of ``k`` and the fixed-end forces."""
    for d in dofs:
        if k[d, d] <= 1e-9 * max(1.0, abs(k).max()):
            k[d, :] = k[:, d] = 0.0
            f0[d] = 0.0
            continue
        row = k[d, :].copy()
        f0 = f0 - row * (f0[d] / row[d])
        k = k - np.outer(row, row) / row[d]
        k[d, :] = k[:, d] = 0.0
        f0[d] = 0.0
    return k, f0


@dataclass
class Element:
    """A member piece between two nodes. ``ri``, ``rj``: rigid lengths; ``clear_*``: face to face."""

    frame: str
    ni: int
    nj: int
    L: float
    R: np.ndarray                     # 3 x 3 local axes
    E: float
    Gs: float
    A: float
    J: float
    I33: float
    I22: float
    As2: float
    As3: float
    ri: float = 0.0
    rj: float = 0.0
    rel_i: str = ""
    rel_j: str = ""
    start: float = 0.0                # distance of node I from joint I of the frame
    stations: np.ndarray | None = None  # from node I
    tangent: tuple | None = None      # of a curved beam: its direction at both nodes (global), and its angle

    @property
    def flex(self) -> float:
        return self.L - self.ri - self.rj

    def released(self) -> list[int]:
        order = {"T": 3, "M2": 4, "M3": 5}
        return [order[r] for r in self.rel_i.split()] + [6 + order[r] for r in self.rel_j.split()]

    def rigid(self) -> np.ndarray:
        """12 x 12: end displacements of the flexible part from those of the joints."""
        T = np.eye(12)
        for base, arm in ((0, self.ri), (6, -self.rj)):    # u2 = v + r3 x, u3 = w - r2 x
            T[base + 1, base + 5] = arm
            T[base + 2, base + 4] = -arm
        return T

    def stiffness(self, loads=((), (), ())) -> tuple[np.ndarray, np.ndarray]:
        """Local 12 x 12 of the flexible part and its fixed-end forces, releases condensed.

        ``loads``: pieces along local 1, 2, 3 measured from joint I. Axial and torsion act
        over the whole length (the rigid zones only stiffen bending and shear)."""
        L = self.flex
        k, f0 = np.zeros((12, 12)), np.zeros(12)
        ea, gj = self.E * self.A / self.L, self.Gs * self.J / self.L
        k[0, 0] = k[6, 6] = ea
        k[0, 6] = k[6, 0] = -ea
        k[3, 3] = k[9, 9] = gj
        k[3, 9] = k[9, 3] = -gj
        inside = [[(max(a, self.ri) - self.ri, min(b, self.L - self.rj) - self.ri,
                    qa + (qb - qa) * (max(a, self.ri) - a) / (b - a),
                    qa + (qb - qa) * (min(b, self.L - self.rj) - a) / (b - a))
                   for a, b, qa, qb in pieces if b > a and min(b, self.L - self.rj) > max(a, self.ri)]
                  for pieces in loads]
        for a, b, qa, qb in loads[0]:              # axial load: the whole length is elastic
            total = (qa + qb) / 2 * (b - a)
            centre = a + (b - a) * (qa + 2 * qb) / (3 * (qa + qb)) if qa + qb else (a + b) / 2
            f0[0] -= total * (1 - centre / self.L)
            f0[6] -= total * centre / self.L
        for EI, GAs, pieces, index, sign in (
                (self.E * self.I33, self.Gs * self.As2, inside[1], (1, 5, 7, 11), (1, 1, 1, 1)),
                (self.E * self.I22, self.Gs * self.As3, inside[2], (2, 4, 8, 10), (1, -1, 1, -1))):
            s = np.array(sign, float)
            k[np.ix_(index, index)] += bending(EI, GAs, L) * np.outer(s, s)
            if pieces:
                f0[list(index)] += fixed_end(EI, GAs, L, pieces) * s
        return release(k, f0, self.released())

    def joint_forces(self, loads) -> np.ndarray:
        """Forces the loads put on the two joints, global axes (12): minus the fixed-end forces."""
        _, f0 = self.stiffness(loads)
        out = -self.rigid().T @ f0
        for direction, pieces in enumerate(loads):       # the part on the rigid zones
            if direction == 0:
                continue
            for a, b, qa, qb in pieces:
                if b <= a:
                    continue
                for lo, hi, base, origin in ((max(a, 0.0), min(b, self.ri), 0, 0.0),
                                             (max(a, self.L - self.rj), min(b, self.L), 6, self.L)):
                    if hi <= lo:
                        continue
                    ql, qh = (qa + (qb - qa) * (x - a) / (b - a) for x in (lo, hi))
                    total = (ql + qh) / 2 * (hi - lo)
                    centre = lo + (hi - lo) * (ql + 2 * qh) / (3 * (ql + qh)) if ql + qh else lo
                    out[base + direction] += total
                    arm = centre - origin
                    if direction == 1:
                        out[base + 5] += total * arm
                    elif direction == 2:
                        out[base + 4] -= total * arm
        return self.to_global(out)

    def to_global(self, local: np.ndarray) -> np.ndarray:
        return np.concatenate([self.R.T @ local[k:k + 3] for k in range(0, 12, 3)])

    def turn(self) -> np.ndarray:
        """12 x 12: local displacements from global."""
        T = np.zeros((12, 12))
        for k in range(0, 12, 3):
            T[k:k + 3, k:k + 3] = self.R
        return T

    def recovery(self) -> np.ndarray:
        """(stations, 6, 12): P V2 V3 T M2 M3 at each station from the global joint displacements."""
        k, _ = self.stiffness()
        ends = k[:6] @ self.rigid() @ self.turn()          # forces on end I of the flexible part
        out = np.zeros((len(self.stations), 6, 12))
        for n, x in enumerate(self.stations - self.ri):
            out[n, 0], out[n, 1], out[n, 2], out[n, 3] = -ends[0], -ends[1], -ends[2], -ends[3]
            out[n, 4] = ends[4] + x * ends[2]
            out[n, 5] = -ends[5] + x * ends[1]
        turn = self.to_tangent()
        return out if turn is None else np.einsum("sij,sjk->sik", turn, out)

    def to_tangent(self) -> np.ndarray | None:
        """(stations, 6, 6): forces along the tangent of a curved beam from those along its straight piece.
        Without it the end moment of a piece of 5 degrees is off by 4 % of the torsion."""
        if self.tangent is None:
            return None
        t0, t1, angle = self.tangent
        out = np.zeros((len(self.stations), 6, 6))
        flip = np.diag([1.0, -1.0, 1.0])                   # M2 is taken with the other sign than T and M3
        for n, x in enumerate(self.stations):
            Q = axes(np.zeros(3), t0 + (t1 - t0) * x / self.L, angle) @ self.R.T
            out[n, :3, :3], out[n, 3:, 3:] = Q, flip @ Q @ flip
        return out

    def loaded(self, loads) -> np.ndarray:
        """(stations, 6): the internal forces with both joints held."""
        _, f0 = self.stiffness(loads)
        out = np.zeros((len(self.stations), 6))
        for n, x in enumerate(self.stations):
            force, first = np.zeros(3), np.zeros(3)        # load to the left of x, its moment
            for d, pieces in enumerate(loads):
                for a, b, qa, qb in pieces:
                    lo, hi = max(a, self.ri if d else 0.0), min(b, x)
                    if hi <= lo:
                        continue
                    ql, qh = (qa + (qb - qa) * (s - a) / (b - a) for s in (lo, hi))
                    force[d] += (ql + qh) / 2 * (hi - lo)
                    first[d] += (hi - lo) * (ql * (x - (lo + hi) / 2)
                                            + (qh - ql) * (x - lo - 2 * (hi - lo) / 3) / 2)
            s = x - self.ri
            out[n] = (-f0[0] - force[0], -f0[1] - force[1], -f0[2] - force[2], -f0[3],
                      f0[4] + s * f0[2] + first[2], -f0[5] + s * f0[1] + first[1])
        turn = self.to_tangent()
        return out if turn is None else np.einsum("sij,sj->si", turn, out)
