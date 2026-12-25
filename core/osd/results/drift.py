"""Story drift under the NSCP drift combinations at three stiffness levels.

The checks and limits are those of sdt (``drift_check``): Delta_M = 0.7 R Delta_S against 0.025 h
or 0.020 h (NSCP 208.6.4.2, 208.6.5.1), wind against a project limit. The static drift patterns
use the computed period (NSCP 208.6.5.2). NSCP 208.6.5.2 also lets the drift forces go below the
minimums of Equations 208-10 and 208-11; as ETABS and sdt, that is not used here.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import pandas as pd

from osd.analysis.run import Settings, analyze
from osd.design.members import DesignOptions, connect
from osd.loads.lateral import LATERAL_WIND
from osd.results.story import StoryResults, centre_table, corner_table

CORNERS, CENTRE = "corners", "center"


@dataclass
class DriftOptions:
    reference: str = CORNERS               # the four outer column joints, or CENTRE of mass
    wind_denominator: float = 400.0
    service_factor: float | None = None    # NSCP 406.6.3.2.2: 1.4
    seismic: str = "both"


def with_inertia(b, beam: float, column: float, at_least_modelled: bool):
    """A copy of the building with these cracked inertias of its concrete beams and columns. Steel does not crack."""
    out = copy.copy(b)
    out.frames = {}
    for f in b.frames.values():
        if b.sections[f.section].steel:
            out.frames[f.name] = f
            continue
        wanted, mods = column if f.kind == "column" else beam, {**b.default_mods.get(f.kind, {}), **f.mods}
        for k in ("I22", "I33"):
            mods[k] = max(wanted, min(mods.get(k, 1.0), 1.0)) if at_least_modelled else wanted
        out.frames[f.name] = replace(f, mods=mods)
    return out


def no_drift(analysis) -> str:
    """Why this building has no story drift to check, or nothing."""
    b, s = analysis.building, analysis.settings
    if not any(f.kind == "column" for f in b.frames.values()):
        return "it has no columns (a roof on its supports)"
    if s.seismic is None and not any(n in analysis.names() for n in LATERAL_WIND) and s.wind is None:
        return "it has no earthquake and no wind sideways"
    return ""


def check_drift(analysis, options: DriftOptions, design: DesignOptions, log=lambda text: None):
    """sdt's ``DriftReport`` from OpenSees results. None: there is no story drift (``no_drift``)."""
    from etabs_api.workflows import drift_check as dc
    from etabs_api.workflows import model_check as mc

    if no_drift(analysis):
        return None

    s = analysis.settings
    only = {n: c for n, c in s.seismic_cases.items() if not c[2]}
    spectra = {n: c for n, c in s.spectra.items() if n.endswith("D")}
    settings: Settings = replace(s, seismic_cases=only, spectra=spectra)
    report = dc.DriftReport(model_path=analysis.building.title, reference=options.reference, wind_denominator=options.wind_denominator,
                            seismic=options.seismic)
    r = s.seismic.r if s.seismic else 1.0                  # without an earthquake: wind only
    for level in dc.stiffness_levels(options.service_factor):
        if level.as_modelled:
            a = analysis
        else:
            log(f"{level.name}: beams {level.beam:.2f} Ig, columns {level.column:.2f} Ig")
            a = analyze(with_inertia(analysis.building, level.beam, level.column, level.at_least_modelled), settings)
        c = connect(a, design)
        combos = [n for n in dc.select_combinations([x.name for x in c.combinations if not x.envelope],
                                                    options.seismic)]
        levels = StoryResults(a).levels
        if options.reference == CORNERS:
            corners = dc.outer_corners(c.get_data("Point Object Connectivity"),
                                       c.get_data("Column Object Connectivity"))
            moved = corner_table(c, combos, levels)
            drifts, by_story = dc.corner_drifts(moved, corners), dc.corner_story_drifts(moved, corners)
        else:
            moved = centre_table(c, combos)
            base = a.building.base
            drifts, by_story = dc.center_drifts(moved, base), dc.center_story_drifts(moved, base)
        periods = {n: a.statics[n].period for n in only if n in a.statics}
        table = pd.DataFrame([{"Name": n, "TUsed": t, "R": r} for n, t in periods.items()])
        types = {n: int(c.sap_model.LoadPatterns.GetLoadType(n)[0]) for n in c.patterns}
        # the case is the last word of a combination name, but for "... WX reversed"
        case_of = {n: (n.split()[-2], True) for n in combos if n.endswith(" reversed")}
        report.levels.append((level, dc.level_findings(drifts, table, types, options.wind_denominator, case_of),
                              periods))
        report.stories[level.name] = dc.story_table(by_story, [x.name for x in levels],
                                                    lambda n: str(n).startswith("WDRIFT"), r)
        report.story_drifts[level.name] = {k: (v, k[0].startswith("WDRIFT")) for k, v in by_story.items()}
        report.level_periods[level.name], report.level_r[level.name] = periods, r
    b = analysis.building
    effective = {(f.kind, f.mods.get("I33", b.default_mods.get(f.kind, {}).get("I33", 1.0)))
                 for f in b.frames.values() if not b.sections[f.section].steel}
    effective |= {(f"steel {f.kind}", f.mods.get("I33", 1.0)) for f in b.frames.values() if b.sections[f.section].steel and not f.truss}
    report.modelled = ", ".join(f"{kind}s I {value:g}" for kind, value in sorted(effective))
    report.modifiers = [mc.Finding("Modifiers", mc.INFO, f"Effective I as modelled: {report.modelled}",
                                   "NSCP 208.6.2 item 1, 406.6.3.1.1")]
    return report


def drift_text(report) -> str:
    """The text of the report; nothing was changed in a model, so sdt's closing line is left out."""
    return "\n".join(x for x in report.text().splitlines() if not x.startswith("Model restored"))
