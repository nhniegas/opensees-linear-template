"""Beam, column and joint design of an analysed building, by the copied sdt code.

The analysis results are served as ETABS tables (``osd.results.connector``); the design rules,
code values and target ratios are those of sdt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.results.connector import ModelTables


@dataclass
class DesignOptions:
    """The answers sdt asks for in its windows. Bars and covers in mm."""

    smrf: bool = True
    gravity_combo: str = "ULS 101 1.2 DL + 1.6 LL + 0.5 Lr"
    seismic: str = "Both"                    # "Static", "Spectrum" or "Both" in the design combinations
    beam_bars: dict = field(default_factory=lambda: {"dm": 28.0, "ds": 12.0, "dw": 12.0, "fyw": 414.0, "cc": 40.0})
    column_bars: dict = field(default_factory=lambda: {"dmain": 25.0, "dties": 12.0, "cover": 40.0})
    long_limit: int = 480
    carrier_depth: bool = True
    compatibility_torsion: bool = True
    office_bar_spacing: bool = True
    continuous_bars: bool = True
    bottom_cover: str = "none"
    reduce_live: bool = True
    pattern_factor: float | None = 0.75
    rho: float = 1.0
    full_live: tuple[str, ...] = ()          # live patterns with f1 = 1.0 (NSCP 203.3.1)


@dataclass
class MemberDesign:
    tables: dict[str, pd.DataFrame]
    notes: list[str]
    beams: pd.DataFrame | None = None
    columns: pd.DataFrame | None = None
    column_groups: list = field(default_factory=list)
    joints: pd.DataFrame | None = None
    options: DesignOptions | None = None
    slabs: object = None                               # osd.design.panels: SlabDesign and WallDesign
    wall_design: object = None
    slab_marks: list = field(default_factory=list)     # the same, as the drawings take them
    slab_panels: list = field(default_factory=list)
    walls: list = field(default_factory=list)


def pattern_kinds(analysis) -> dict[str, str]:
    """Every load pattern of the run with its ETABS type."""
    kinds = {name: p.kind for name, p in analysis.building.patterns.items()}
    if analysis.settings.seismic:
        for name, (_, _, capped) in analysis.settings.seismic_cases.items():
            kinds[name] = "Seismic" if capped else "Seismic (Drift)"
    if analysis.settings.wind:
        kinds.update({name: "Wind" for name in analysis.settings.wind_cases})
    return kinds


def combinations(analysis, options: DesignOptions) -> list:
    """The NSCP load combinations of the run. One with a case that was not run is left out."""
    from etabs_api.workflows.load_combinations import build_combinations

    s = analysis.settings.seismic
    built = build_combinations(pattern_kinds(analysis), s.ca if s else 0.0, s.importance if s else 1.0,
                               rho=options.rho, full_live=options.full_live)
    known, kept = set(analysis.names()), []
    for c in built:
        if c.envelope:
            c.combos = [(n, f) for n, f in c.combos if n in known]
        if (c.cases or c.combos) and all(n in known for n, _ in [*c.cases, *c.combos]):
            kept.append(c)
            known.add(c.name)
    return kept


def strength_combinations(combos: list, seismic: str = "Both") -> list[str]:
    skip = {"Static": " RSA", "Spectrum": " EQ"}.get(seismic)
    return [c.name for c in combos if c.design and not (skip and skip in c.name)]


def connect(analysis, options: DesignOptions, model_path: str = "model") -> ModelTables:
    return ModelTables(analysis, combinations(analysis, options), pattern_kinds(analysis), model_path)


def extract(connector: ModelTables, options: DesignOptions) -> tuple[dict[str, pd.DataFrame], list[str]]:
    from design.concrete.workflow import extract as sdt_extract
    from etabs_api.workflows.analysis_forces import ForceOptions

    return sdt_extract(connector, strength_combinations(connector.combinations, options.seismic),
                       ForceOptions(reduce_live=options.reduce_live, pattern_factor=options.pattern_factor))


def design_beams(tables: dict, options: DesignOptions, progress=None, load_path=None) -> pd.DataFrame:
    from design.concrete.beams.design import design_beams as sdt_beams

    return sdt_beams(tables, options.smrf, options.gravity_combo, options.beam_bars,
                     long_limit_divisor=options.long_limit, progress=progress, carrier_depth=options.carrier_depth,
                     compatibility_torsion=options.compatibility_torsion,
                     office_bar_spacing=options.office_bar_spacing, load_path=load_path)


def design_columns(tables: dict, beams: pd.DataFrame, options: DesignOptions, progress=None):
    from design.concrete.columns.design import design_columns as sdt_columns

    return sdt_columns(tables, beams, options.smrf, **options.column_bars, progress=progress,
                       continuous_vertical_bars=options.continuous_bars, bottom_story_cover=options.bottom_cover)


def design_members(analysis, options: DesignOptions, progress=None) -> MemberDesign:
    tables, notes = extract(connect(analysis, options), options)
    out = MemberDesign(tables, notes, options=options)
    out.beams = design_beams(tables, options, progress)
    out.columns, out.column_groups, out.joints = design_columns(tables, out.beams, options, progress)
    return out
