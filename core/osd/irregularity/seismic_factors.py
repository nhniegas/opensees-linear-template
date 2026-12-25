"""Ax and rho: the torsion amplification (NSCP 208.5.1.4) and the redundancy factor (208.6.1)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from osd.results.story import StoryResults

PLUS = (("EQXPE", "X"), ("EQYPE", "Y"))


def torsion_amplification(analysis) -> dict[str, dict[str, float]]:
    """Ax over 1.0, direction -> story -> factor, for ``Settings.amplify``. It is read from an
    analysis with the 5 % eccentricity itself, not from one that already has Ax in it."""
    from etabs_api.workflows.seismic_factors import level_ax

    out: dict[str, dict[str, float]] = {}
    for (story, direction), ax in level_ax(StoryResults(analysis).displacements()).items():
        if ax > 1.0 + 1e-9:
            out.setdefault(direction, {})[story] = ax
    return out


def redundancy(analysis, system: str = "C1", family: str = "") -> dict:
    """rho in X and Y (sdt ``Rho``) from the static cases with + eccentricity. ``system``: the
    key of NSCP Table 208-11A or B in sdt ("C1": special concrete moment frame, "SC1": of steel)."""
    from etabs_api.workflows import seismic_factors as sf
    from etabs_api.workflows.concrete_quantities import FloorShell, footprint

    b, s = analysis.building, analysis.settings
    stories = StoryResults(analysis)
    top = {x.name: x.top for x in stories.levels}
    base = top.get(s.seismic.bottom, b.base)
    checked = sf.lower_two_thirds({n: z for n, z in top.items() if z > base + 1.0}, base)
    area = 0.0
    for story in reversed([x.name for x in stories.levels if x.top > base + 1.0]):
        own = [FloorShell(x.name, story, list(x.outline), x.thickness, x.opening)
               for x in b.slabs.values() if x.story == story]
        if own:
            area = footprint(own, [])
            break

    columns = {f.name: f for f in b.frames.values() if f.kind == "column"}
    at_top = {(f.story, analysis.mesh.node(f.j)): f.name for f in columns.values()}
    beams: dict[str, list[tuple[str, str]]] = {}
    for f in b.frames.values():
        ends = [at_top.get((f.story, analysis.mesh.node(p))) for p in (f.i, f.j)]
        if f.kind == "beam" and not f.truss and all(ends):
            beams.setdefault(f.story, []).append(tuple(ends))
    braces = {f.name: f for f in b.frames.values() if f.kind == "brace" and not f.truss}
    frame_of = np.array([e.frame for e in analysis.mesh.elements], dtype=object)[analysis.station_index]
    rows = {n: np.flatnonzero(frame_of == n) for n in (*columns, *braces)}
    length: dict[tuple[str, str], float] = {}
    for w in b.walls.values():
        key = (w.story, w.pier)
        length[key] = max(length.get(key, 0.0), math.dist(w.a, w.b) / 1000.0)

    out = {}
    for case, direction in PLUS:
        if case not in analysis.names():
            continue
        c, k = analysis.case(case), "XY".index(direction)
        shear = {}
        for name, f in columns.items():
            t = math.radians(f.angle)
            v2, v3 = c.F[rows[name], 1], c.F[rows[name], 2]
            along = v2 * math.cos(t) - v3 * math.sin(t) if k == 0 else v2 * math.sin(t) + v3 * math.cos(t)
            shear[name] = float(np.abs(along).max())
        level = {n: float(np.abs(c.F[rows[n], 0]).max()) * abs(f.j[k] - f.i[k]) / f.length for n, f in braces.items()}
        walls = {(cut.story, cut.pier): abs(float(w[1])) for cut, w in zip(analysis.piers, c.W)
                 if cut.location == "Bottom" and (abs(cut.axes[1][0]) > 0.7071) == (k == 0)}
        best = sf.Rho(direction, area=area)
        for story in checked:
            floor = next(x for x in stories.levels if x.name == story)
            carried = sum(v for n, v in shear.items() if columns[n].story == story) + \
                sum(v for (at, _), v in walls.items() if at == story) + \
                sum(v for n, v in level.items() if braces[n].story == story)
            total = max(abs(stories.shear(case, floor)[k]), carried)
            joints = {n: columns[n].j[:2] for n in columns if columns[n].story == story}
            ratio, where = sf.story_ratio(shear, sf.frame_bays(joints, beams.get(story, []), k == 0), total)
            if ratio > best.r_max:
                best.r_max, best.story, best.element = ratio, story, f"columns {where}"
            for n, v in level.items():                   # 208.6.1: the level force in one brace
                if braces[n].story == story and v / total > best.r_max:
                    best.r_max, best.story, best.element = v / total, story, f"brace {n}"
            for (at, pier), v in walls.items():
                ratio = sf.wall_ratio(v, length[at, pier], total) if at == story else 0.0
                if ratio > best.r_max:
                    best.r_max, best.story, best.element = ratio, story, f"wall {pier}"
        best.rho, best.computed, best.notes, best.over_smrf = sf.rho_value(
            best.r_max, area, SimpleNamespace(key="C1" if system == "SC1" else system,       # 1.25 for special moment frames of steel too
                                               family=family), s.seismic.zone_factor)
        out[direction] = best
    return out
