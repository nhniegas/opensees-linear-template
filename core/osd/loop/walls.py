"""The tables sdt reads for its wall design, from an OpenSees analysis."""
from __future__ import annotations

import math
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from osd.loop.sizes import WALL, wall_name
from osd.results.connector import ModelTables

FORCES = ["P", "V2", "V3", "T", "M2", "M3"]


def wall_panels(b) -> list:
    """The wall panels of the building as sdt plans them."""
    from etabs_api.workflows.wall_piers import Panel

    return [Panel(w.name, w.story, *w.a, *w.b, w.thickness, wall_name(w.thickness, w.material))
            for w in b.walls.values()]


def label_legs(b) -> list:
    """Name the piers as sdt names the legs of the walls (W1A, W1B, ...): its wall design reads the
    forces leg by leg. Returns the walls it planned."""
    from etabs_api.workflows.wall_piers import plan_walls

    walls = plan_walls(wall_panels(b), [s.name for s in b.stories])
    for wall in walls:
        for legs in wall.legs.values():
            for leg in legs:
                for panel in leg.panels:
                    b.walls[panel.name].pier = leg.label
    return walls


class WallTables(ModelTables):
    """``ModelTables`` with the pier tables and the calls of the wall design."""

    def __init__(self, analysis, *args):
        super().__init__(analysis, *args)
        node = self.mesh.node
        corners = {w.name: [str(node((*p, z)) + 1) for p, z in ((w.a, w.z0), (w.b, w.z0), (w.b, w.z1), (w.a, w.z1))]
                   for w in self.b.walls.values()}
        sections = {w.name: wall_name(w.thickness, w.material) for w in self.b.walls.values()}
        area, floors = self.sap_model.AreaObj, dict(self.floor_points)
        area.GetPoints = lambda name, *_: (len({**floors, **corners}[name]), {**floors, **corners}[name], 0)
        area.GetProperty = lambda name, *_: (sections[name], 0)
        self.sap_model.PropArea = SimpleNamespace(
            GetWall=lambda name, *_: (1, 1, name.split("_", 2)[-1], float(WALL.match(name).group(1)), 0, "", "", 0))
        self._cache["Wall Object Connectivity"] = pd.DataFrame(
            [{"UniqueName": n, "Story": self.b.walls[n].story, **{f"UniquePt{k + 1}": p for k, p in enumerate(c)}}
             for n, c in corners.items()])
        s = analysis.settings.seismic
        if s:
            self._cache["Load Pattern Definitions - Auto Seismic - UBC 97"] = pd.DataFrame({"R": [s.r]})
        self._cache["Pier Section Properties"] = self._pier_properties()

    def _read_database_table(self, name: str) -> pd.DataFrame:
        return self._pier_forces() if name == "Pier Forces" else super()._read_database_table(name)

    def _pier_properties(self) -> pd.DataFrame:
        groups = defaultdict(list)
        for w in self.b.walls.values():
            groups[w.story, w.pier].append(w)
        rows = []
        for cut in self.a.piers:
            if cut.location != "Bottom":
                continue
            own = groups[cut.story, cut.pier]
            length = [math.dist(w.a, w.b) for w in own]
            along = cut.axes[1]
            rows.append({"Story": cut.story, "Pier": cut.pier,
                         "AxisAngle": math.degrees(math.atan2(along[1], along[0])),
                         "CGBotX": cut.centre[0], "CGBotY": cut.centre[1], "WidthBot": sum(length),
                         "ThickBot": float(np.average([w.thickness for w in own], weights=length))})
        return pd.DataFrame(rows)

    def _pier_forces(self) -> pd.DataFrame:
        parts = []
        for name in [*self._cases, *self._combos]:
            for _, kind, step, values in self.results(name, "W"):
                t = pd.DataFrame([{"Story": c.story, "Pier": c.pier, "Location": c.location} for c in self.a.piers])
                t["OutputCase"] = name
                t["StepType"] = f"{kind or ''}{f' {step}' if step else ''}".strip()
                t[FORCES] = np.asarray(values, float)
                parts.append(t)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["Story", "Pier", "Location", "OutputCase", "StepType", *FORCES])
