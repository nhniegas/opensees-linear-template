"""Drift, shear and displacement over the height of the building."""
from __future__ import annotations

import numpy as np
import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.results.story import StoryResults
from osd.viz import style


def drift_limit(period: float) -> float:
    """Of the inelastic drift over the story height (NSCP 208.6.5.1)."""
    from design.criteria.code_config import NSCP

    s = NSCP.seismic
    return s.drift_limit_short if period < s.drift_period else s.drift_limit_long


def _groups(analysis) -> dict[str, dict[str, list[str]]]:
    """Which cases stand for "static", "spectrum" and "wind" in X and Y: for strength and for drift."""
    s, names = analysis.settings, set(analysis.names())
    out = {"strength": {}, "drift": {}}
    for use, capped in (("strength", True), ("drift", False)):
        static = {n: d for n, (d, _, c) in s.seismic_cases.items() if c == capped and n in names} if s.seismic else {}
        spectra = {n: d for n, (d, _) in s.spectra.items() if n.endswith("D") != capped and n in names}
        for d in "XY":
            out[use][d] = {"Static seismic": [n for n, x in static.items() if x == d],
                           "Response spectrum": [n for n, x in spectra.items() if x == d]}
    return out


def story_table(analysis) -> pd.DataFrame:
    """One row per story, direction and kind of load: the largest story shear (kN), drift over
    height and displacement of the centre of mass (mm). ``Inelastic`` is 0.7 R times the seismic
    drift (NSCP 208.6.4.2) of the drift cases, as modelled, before the load combinations."""
    stories, a = StoryResults(analysis), analysis
    groups, levels = _groups(a), stories.levels
    top = np.concatenate([np.full(int((s.below >= 0).sum()), k) for k, s in enumerate(levels)])
    floors = {f.story: (len(a.mesh.xyz) + k, f) for k, f in enumerate(a.engine.floors)}
    r = a.settings.seismic.r if a.settings.seismic else 1.0
    wind = [c for c in a.cases if a.settings.wind and c.name in a.settings.wind_cases]
    rows = []

    def shears(case, k):
        """Along direction ``k`` at every level."""
        if case.story is not None:
            v = dict(zip([f.z for f in a.engine.floors], case.story[:, k]))
            return [next((v[z] for z in sorted(v) if z >= s.top - 1.0), 0.0) for s in levels]
        if case.floor_forces is None:
            return [0.0] * len(levels)
        return [case.floor_forces[stories.floor_z >= s.top - 1.0, k].sum() for s in levels]

    for k, d in enumerate("XY"):
        loads = {n: ([c for c in a.cases if c.name in groups["strength"][d][n]],
                     [c for c in a.cases if c.name in groups["drift"][d][n]]) for n in groups["strength"][d]}
        loads["Wind"] = (wind, wind)
        for load, (strength, drift) in loads.items():
            if not strength and not drift:
                continue
            V = np.max([np.abs(shears(c, k)) for c in strength], axis=0) if strength else np.zeros(len(levels))
            D = np.max([np.abs(c.D[:, k]) for c in drift or strength], axis=0)
            for n, s in enumerate(levels):
                ratio = float(D[top == n].max(initial=0.0))
                at = floors.get(s.name)
                U = max(abs(c.U[at[0], k]) for c in drift or strength) if at else np.nan
                rows.append({"Story": s.name, "Elevation": s.top, "Bottom": s.bottom, "Direction": d, "Load": load,
                             "Shear_kN": V[n] / 1e3, "Drift": ratio, "Displacement_mm": U,
                             "Inelastic": 0.7 * r * ratio if load != "Wind" else np.nan})
    return pd.DataFrame(rows)


def _limits(analysis) -> dict[str, float]:
    """The seismic drift limit of each direction, from the period of its drift case."""
    drift = {d: f.period for n, f in analysis.statics.items() for d in [f.direction]
             if not analysis.settings.seismic_cases[n][2]}
    return {d: drift_limit(t) for d, t in drift.items()}


COLOURS = dict(zip(("Static seismic", "Response spectrum", "Wind"), style.SERIES))


def _panels(analysis, table, column, title, subtitle, axis_name, loads, path, limits=None, factor=1.0, steps=False,
            limit_text="Limit {:g}"):
    from matplotlib.ticker import MaxNLocator

    data = table[table["Load"].isin(loads) & (table[column].fillna(0) > 0)]
    if data.empty:
        return None
    levels = [(analysis.building.base, "Base")] + [(s.elevation, s.name) for s in analysis.building.stories]
    height = min(max(0.42 * len(levels) + 1.9, 4.0), 9.0)
    fig = style.figure(9.0, height, title, subtitle)
    most = factor * max(data[column].max(), *(limits or {"X": 0}).values())
    seen, room = [], fig.top - 0.62 / height
    for n, d in enumerate("XY"):
        ax = fig.add_axes((0.085 + 0.375 * n, 0.62 / height, 0.335, room - 0.30 / height))
        for load in loads:
            q = data[(data["Load"] == load) & (data["Direction"] == d)].sort_values("Elevation")
            if q.empty:
                continue
            seen += [load] if load not in seen else []
            z, v = q["Elevation"].to_numpy(), factor * q[column].to_numpy()
            if steps:                                            # a shear holds over the height of its story
                ax.plot(np.repeat(v, 2), np.column_stack([q["Bottom"], z]).ravel(), color=COLOURS[load], lw=2,
                        solid_joinstyle="round")
            else:
                ax.plot(v, z, color=COLOURS[load], lw=2, marker="o", ms=6.5, mec=style.SURFACE, mew=1.4)
        if limits and d in limits:
            ax.axvline(factor * limits[d], color=style.MUTED, lw=1.5, ls=(0, (4, 2.7)))
            ax.annotate(limit_text.format(factor * limits[d]), (factor * limits[d], 1.0),
                        (-4, -1), xycoords=("data", "axes fraction"), textcoords="offset points", ha="right",
                        va="top", size=8.5, color=style.MUTED, rotation=90)
        ax.set_xlim(0, 1.08 * most)
        ax.set_ylim(levels[0][0], levels[-1][0] + 0.02 * (levels[-1][0] - levels[0][0]))
        ax.set_yticks([z for z, _ in levels], [t for _, t in levels] if n == 0 else [""] * len(levels))
        style.plain(ax, "both")
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.6g}")
        ax.set_xlabel(axis_name, size=8.5, color=style.MUTED)
        ax.set_title(f"Direction {d}", size=9.5, color=style.INK, loc="left")
    entries = [(load, COLOURS[load], "line") for load in seen]
    if len(entries) > 1:
        style.key(fig, entries, loc="upper left", bbox_to_anchor=(0.81, room))
    return style.save(fig, path)


def drift_plot(analysis, path, table=None):
    """Inelastic seismic drift of each story against the NSCP limit."""
    if not analysis.settings.seismic:
        return None
    table = story_table(analysis) if table is None else table
    limits = _limits(analysis)
    return _panels(analysis, table, "Inelastic", "Seismic story drift",
                   "Inelastic drift 0.7 R times the elastic one, over the story height (NSCP 208.6.4.2, 208.6.5.1).\n"
                   "Largest joint of each story, stiffness as modelled, lateral load alone.", "Drift, % of story height",
                   ["Static seismic", "Response spectrum"], path, limits, 100.0, limit_text="Limit {:g} %")


def wind_drift_plot(analysis, path, table=None, denominator: float = 400.0):
    table = story_table(analysis) if table is None else table
    limit = 1 / denominator
    return _panels(analysis, table, "Drift", "Wind story drift", "Drift over the story height, largest joint of each "
                   f"story, at the full wind of the analysis. Limit 1/{denominator:g}, a project choice.",
                   "Drift, % of story height", ["Wind"], path, {"X": limit, "Y": limit}, 100.0, limit_text="Limit {:g} %")


def shear_plot(analysis, path, table=None):
    table = story_table(analysis) if table is None else table
    return _panels(analysis, table, "Shear_kN", "Story shear", "Largest of the cases of each kind, unfactored.",
                   "Story shear, kN", list(COLOURS), path, steps=True)


def displacement_plot(analysis, path, table=None):
    table = story_table(analysis) if table is None else table
    return _panels(analysis, table, "Displacement_mm", "Floor displacement",
                   "Elastic displacement of the centre of mass; seismic from the drift cases.", "Displacement, mm",
                   list(COLOURS), path)
