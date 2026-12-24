"""Story drifts, displacements, shears, stiffness and gravity load, measured as ETABS does.

The drift of a story is the largest over its joints that have a joint straight below; the
"average" is the middle of the largest and the smallest, which on a rigid floor is the drift of
the centre line between its two ends.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TOLERANCE = 1.0      # mm, for joints at one level or one above the other


@dataclass
class StoryLevel:
    name: str
    top: float
    bottom: float
    joints: np.ndarray           # at the top of the story
    below: np.ndarray            # the joint straight below each, or -1

    @property
    def height(self) -> float:
        return self.top - self.bottom


def story_levels(building, xyz: np.ndarray) -> list[StoryLevel]:
    """The stories from the top down."""
    out, bottom = [], building.base
    for s in building.stories:
        joints = np.flatnonzero(np.abs(xyz[:, 2] - s.elevation) < TOLERANCE)
        under = {tuple(np.round(xyz[n, :2] / TOLERANCE)): n
                 for n in np.flatnonzero(np.abs(xyz[:, 2] - bottom) < TOLERANCE)}
        out.append(StoryLevel(s.name, s.elevation, bottom, joints, np.array(
            [under.get(tuple(np.round(xyz[n, :2] / TOLERANCE)), -1) for n in joints], int)))
        bottom = s.elevation
    return out[::-1]


def _spread(values: np.ndarray) -> tuple[float, float]:
    """Largest and middle of the absolute values."""
    v = np.abs(values)
    return (float(v.max()), float(v.max() + v.min()) / 2) if len(v) else (0.0, 0.0)


class StoryResults:
    def __init__(self, analysis):
        self.a = analysis
        self.levels = story_levels(analysis.building, np.array(analysis.mesh.xyz))
        self.order = [s.name for s in self.levels]
        self.floor_z = np.array([f.z for f in analysis.engine.floors])

    def static_seismic(self) -> dict[str, str]:
        """The strength patterns with one eccentricity, and their direction."""
        s = self.a.settings
        return {n: d for n, (d, sign, capped) in s.seismic_cases.items() if capped and sign} if s.seismic else {}

    def drifts(self) -> list[tuple]:
        """(story, case, direction, maximum, average) in the direction of each static case, mm."""
        out = []
        for case, direction in self.static_seismic().items():
            k, U = "XY".index(direction), self.a.case(case).U
            for s in self.levels:
                own = s.below >= 0
                if own.any():
                    out.append((s.name, case, direction, *_spread(U[s.joints[own], k] - U[s.below[own], k])))
        return out

    def displacements(self) -> list[tuple]:
        """The same for the displacement of the levels that have a rigid diaphragm."""
        out = []
        for case, direction in self.static_seismic().items():
            k, U = "XY".index(direction), self.a.case(case).U
            out += [(f.story, case, direction, *_spread(U[f.nodes, k])) for f in self.a.engine.floors]
        return out

    def shear(self, case: str, story: StoryLevel) -> np.ndarray:
        """(X, Y) force applied at and above the story."""
        return self.a.case(case).floor_forces[self.floor_z >= story.top - TOLERANCE, :2].sum(axis=0)

    def stiffness(self) -> list[tuple]:
        """(story, case, direction, story shear / average drift), N/mm."""
        by_name = {s.name: s for s in self.levels}
        return [(story, case, d, abs(self.shear(case, by_name[story])["XY".index(d)]) / average if average else 0.0)
                for story, case, d, _, average in self.drifts()]

    def masses(self) -> list[tuple[str, float]]:
        z = np.array(self.a.mesh.xyz)[:, 2]
        return [(s.name, float(self.a.engine.node_mass[np.abs(z - s.top) < TOLERANCE].sum())) for s in self.levels]

    def axial(self, patterns: list[str]) -> dict[str, float]:
        """Gravity load carried across the bottom of each story by its columns and walls, N."""
        out = dict.fromkeys(self.order, 0.0)
        story_of = {f.name: f.story for f in self.a.building.frames.values() if f.kind == "column"}
        bottom: dict[int, str] = {}
        index = self.a.station_index
        first = np.flatnonzero(np.r_[True, np.diff(index) != 0])
        for row in first:
            e = self.a.mesh.elements[index[row]]
            if e.frame in story_of and e.start < TOLERANCE:
                bottom[int(row)] = story_of[e.frame]
        for name in patterns:
            c = self.a.case(name)
            for row, story in bottom.items():
                out[story] -= c.F[row, 0]
            for cut, forces in zip(self.a.piers, c.W if c.W is not None else []):
                if cut.location == "Bottom":
                    out[cut.story] -= forces[0]
        return {k: abs(v) for k, v in out.items()}


def corner_table(connector, combos: list[str], levels: list[StoryLevel]) -> pd.DataFrame:
    """The ETABS table ``Joint Drifts`` of the combinations: drift over height at every joint
    with a joint straight below. Spectrum drifts are combined mode by mode."""
    top = np.concatenate([s.joints[s.below >= 0] for s in levels])
    story = np.concatenate([[s.name] * int((s.below >= 0).sum()) for s in levels])
    parts = []
    for combo in combos:
        for name, kind, step, D in connector.results(combo, "D"):
            parts.append(pd.DataFrame({"Story": story, "UniqueName": [str(n + 1) for n in top], "OutputCase": name,
                                       "StepType": kind, "StepNumber": step, "DriftX": np.abs(D[:, 0]),
                                       "DriftY": np.abs(D[:, 1])}))
    return pd.concat(parts, ignore_index=True)


def centre_table(connector, combos: list[str]) -> pd.DataFrame:
    """The ETABS table ``Diaphragm Center Of Mass Displacements`` of the combinations."""
    floors, rows = connector.a.engine.floors, []
    n = len(connector.mesh.xyz)
    for combo in combos:
        for name, kind, step, U in connector.results(combo, "U"):
            rows += [{"Story": f.story, "Diaphragm": f.name, "OutputCase": name, "StepType": f"{kind} {step}",
                      "UX": U[n + k, 0], "UY": U[n + k, 1], "Z": f.z} for k, f in enumerate(floors)]
    return pd.DataFrame(rows)
