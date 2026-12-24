"""Wall pier forces: a cut through the shells just above the bottom and just below the top of
each story, summed about the centroid of the pier there (as ETABS)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from osd.model.mesh import Mesh

FORCES = ("P", "V2", "V3", "T", "M2", "M3")


@dataclass
class Cut:
    pier: str
    story: str
    location: str                     # "Bottom" or "Top"
    shells: list[int]
    corners: list[tuple[int, ...]]    # of each shell, the corners on the cut
    centre: np.ndarray
    axes: np.ndarray                  # rows: 1 up, 2 along the pier, 3 normal
    z: float


def pier_axis(legs) -> np.ndarray:
    """Unit vector along the pier: the direction of its longest leg, pointing to +X (or +Y)."""
    a, b = max(legs, key=lambda leg: np.linalg.norm(np.subtract(leg[1], leg[0])))
    d = np.subtract(b, a) / np.linalg.norm(np.subtract(b, a))
    return -d if d[0] < -1e-6 or (abs(d[0]) <= 1e-6 and d[1] < 0) else d


def cuts(mesh: Mesh) -> list[Cut]:
    b = mesh.building
    groups = defaultdict(list)
    for w in b.walls.values():
        groups[w.pier, w.story].append(w)
    shells = defaultdict(list)
    for k, s in enumerate(mesh.shells):
        shells[s.wall].append(k)
    xyz = np.array(mesh.xyz)
    out = []
    for (pier, story), walls in groups.items():
        d = pier_axis([(w.a, w.b) for w in walls])
        axes = np.array([[0, 0, 1.0], [d[0], d[1], 0], np.cross([0, 0, 1.0], [d[0], d[1], 0])])
        area = np.array([np.linalg.norm(np.subtract(w.b, w.a)) * w.thickness for w in walls])
        middle = np.array([np.add(w.a, w.b) / 2 for w in walls])
        centre = (area @ middle) / area.sum()
        for location, z, corner in (("Top", max(w.z1 for w in walls), (3, 2)),
                                    ("Bottom", min(w.z0 for w in walls), (0, 1))):
            chosen = [k for w in walls for k in shells[w.name]
                      if abs(xyz[mesh.shells[k].nodes[corner[0]]][2] - z) < 1.0]
            out.append(Cut(pier, story, location, chosen, [corner] * len(chosen), centre, axes, z))
    return out


def pier_forces(mesh: Mesh, cut_list: list[Cut], shell_forces: np.ndarray) -> np.ndarray:
    """(cuts, 6): P V2 V3 T M2 M3 from (shells, 4, 6) nodal forces on the elements (global)."""
    xyz = np.array(mesh.xyz)
    out = np.zeros((len(cut_list), 6))
    for n, c in enumerate(cut_list):
        F, M = np.zeros(3), np.zeros(3)
        for k, corner in zip(c.shells, c.corners):
            for m in corner:
                f = shell_forces[k, m]
                arm = xyz[mesh.shells[k].nodes[m]] - [c.centre[0], c.centre[1], c.z]
                F += f[:3]
                M += f[3:] + np.cross(arm, f[:3])
        # the shells sit above a bottom cut (their nodes there are the start of the member) and
        # below a top cut (the end): signs as for a column
        F, M = c.axes @ F, c.axes @ M
        sign = -1.0 if c.location == "Bottom" else 1.0
        out[n] = (sign * F[0], sign * F[1], sign * F[2], sign * M[0], -sign * M[1], sign * M[2])
    return out
