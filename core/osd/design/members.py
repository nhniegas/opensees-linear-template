"""Beam, column and joint design of an analysed building, by the copied sdt code.

The analysis results are served as ETABS tables (``osd.results.connector``); the design rules,
code values and target ratios are those of sdt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.design.curved import TABLE as CURVED
from osd.design.curved import curved_table, finish_beams, joint_tables, plain_names
from osd.loads.lateral import LATERAL_WIND, ROOF_WIND
from osd.results.connector import ModelTables
from osd.steel.members import SteelOptions, design_steel, without_steel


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
    # what sdt also asks; as given here nothing is left out
    check_top_level: bool | str = True       # strong column, joint shear and Ve there; "joints": only Ve kept
    check_foundation_level: bool = True      # the same at the columns of the lowest story
    base_moment: float | dict | None = None  # kN-m that a footing can hold, for Ve: one number, or by column; None: the column's full Mpr
    earth_cover_stories: tuple[str, ...] = ()   # levels whose beams get 75 mm cover
    exempt_short_spans: bool = False         # girders with a clear span under 4d without the SMRF rules
    girder_continuity: bool = False          # support bars matched with the next girder in line
    deflection_flanges: bool = False         # deflection of T- and L-beams, with the slab
    deflection_stages: dict | None = None    # {months_before_partitions: 3, dead_share_before: 0.8}
    steel: dict | None = None                # the fields of osd.steel.members.SteelOptions
    system: str = ""                         # row of NSCP Table 208-11; a job takes it from criteria.yaml

    def __post_init__(self):
        if self.check_top_level not in (True, False, "joints"):
            raise ValueError(f"check_top_level is true, false or joints, not {self.check_top_level!r}")
        by_column = isinstance(self.base_moment, dict)
        if by_column:                       # a column left empty has its full Mpr
            self.base_moment = {str(name): m for name, m in self.base_moment.items() if m is not None} or None
        given = [] if self.base_moment is None else self.base_moment.values() if by_column else [self.base_moment]
        if any(isinstance(m, bool) or not isinstance(m, (int, float)) or not 0 <= m < math.inf for m in given):
            raise ValueError("base_moment is the moment that a footing can hold in kN-m, 0 or more: one number, or one by column")
        self.stages()
        SteelOptions.read(self.steel)

    def stages(self):
        """When the partitions are built, as sdt takes it."""
        from design.concrete.beams.deflection import DeflectionStages

        given = self.deflection_stages or {}
        wrong = set(given) - {"months_before_partitions", "dead_share_before"}
        if wrong:
            raise ValueError(f"deflection_stages: unknown {', '.join(sorted(wrong))}")
        stages = DeflectionStages(**{k: float(v) for k, v in given.items()})
        if stages.months_before_partitions < 0 or not 0 <= stages.dead_share_before <= 1:
            raise ValueError("deflection_stages: months from 0, and a share of the dead load from 0 to 1")
        return stages

    def choices(self) -> list[tuple[str, str, str]]:
        """The answers that leave a check out or change its rule: for the report. Empty when there are none."""
        out = []
        reference = "NSCP 418.7.3, 418.7.6, 418.8 (ACI 18.7.3, 18.7.6, 18.8)"
        if self.smrf and self.check_top_level is not True:
            out.append(("Topmost level", "Strong column and joint shear not checked" + (
                "" if self.check_top_level else "; the columns are designed for the analysis shear"), reference))
        if self.smrf and not self.check_foundation_level:
            out.append(("Columns of the lowest story", "Strong column and joint shear not checked; designed for the analysis shear",
                        reference))
        if self.smrf and self.check_foundation_level and self.base_moment is not None:
            given = self.base_moment
            most = ", ".join(f"{m:g} kN-m at {name}" for name, m in given.items()) if isinstance(given, dict) else f"{given:g} kN-m"
            out.append(("Foot of the columns on footings", f"Moment there for the column shear Ve taken as at most {most}, in place of the "
                        "full Mpr of the column", "NSCP 418.7.6.1.1 (ACI 18.7.6.1.1)"))
        if self.smrf and self.exempt_short_spans:
            out.append(("Girders with a clear span under 4d", "Designed without the special moment frame rules",
                        "NSCP 418.6.2.1(a) (ACI 18.6.2.1(a))"))
        if self.compatibility_torsion:
            out.append(("Beam torsion", "Limited to phi Tcr where it redistributes after cracking; the adjoining members are to carry the difference",
                        "NSCP 422.7.3.2, 422.7.3.3 (ACI 22.7.3.2, 22.7.3.3)"))
        if self.stages().active:
            out.append(("Long-term deflection", self.stages().describe(), "NSCP 424.2.4.1 (ACI 24.2.4.1)"))
        return out


@dataclass
class MemberDesign:
    tables: dict[str, pd.DataFrame]
    notes: list[str]
    beams: pd.DataFrame | None = None
    columns: pd.DataFrame | None = None
    column_groups: list = field(default_factory=list)
    joints: pd.DataFrame | None = None
    steel: object = None                               # osd.steel.members.SteelDesign, when there are steel members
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


def with_roof_wind(built: list, known: set[str]) -> list:
    """The combinations with the wind on the roof, up (``WUP``) and down (``WDOWN``), each in its own direction only. The wind
    along X and Y blows both ways: each of its combinations is there without the roof, with it up and with it down. With no
    ``WX`` or ``WY`` the roof has combinations of its own. The wind drift combinations stay as they are."""
    from etabs_api.workflows.load_combinations import WIND_DRIFT_SET, Combination

    roof, lateral = [n for n in ROOF_WIND if n in known], [n for n in LATERAL_WIND if n in known]
    if not roof:
        return built
    out, made = [], {}
    for c in built:
        if c.envelope:
            c.combos = [(n, f) for name, f in c.combos for n in (name, *made.get(name, ()))]
        out.append(c)
        blown = [(n, f) for n, f in c.cases if n in LATERAL_WIND]
        if c.envelope or not blown or c.name.startswith(WIND_DRIFT_SET):
            continue
        (case, factor), rest = blown[0], [x for x in c.cases if x[0] not in LATERAL_WIND]
        for r in roof:
            if case in lateral:
                name, cases = f"{c.name} + {c.name.split()[-2]} {r}", [*c.cases, (r, abs(factor))]
            elif not lateral and case == LATERAL_WIND[0] and factor > 0:
                name, cases = c.name.removesuffix(case) + r, [*rest, (r, factor)]
            else:
                continue
            out.append(Combination(name, False, cases, list(c.combos), c.design))
            made.setdefault(c.name, []).append(name)
    return out


def combinations(analysis, options: DesignOptions) -> list:
    """The NSCP load combinations of the run. One with a case that was not run is left out."""
    from etabs_api.workflows.load_combinations import build_combinations

    s = analysis.settings.seismic
    built = build_combinations(pattern_kinds(analysis), s.ca if s else 0.0, s.importance if s else 1.0,
                               rho=options.rho, full_live=options.full_live)
    known, kept = set(analysis.names()), []
    for c in with_roof_wind(built, known):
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

    tables, notes = sdt_extract(connector, strength_combinations(connector.combinations, options.seismic),
                                ForceOptions(reduce_live=options.reduce_live, pattern_factor=options.pattern_factor))
    return finish_tables(connector, tables), notes


def finish_tables(connector: ModelTables, tables: dict) -> dict:
    """The tables of sdt with the curved beams added and the steel members taken out."""
    tables = without_steel(tables, connector.b)
    curved = curved_table(connector)
    if curved is not None:
        tables[CURVED] = curved
    return tables


def steel_design(connector: ModelTables, options: DesignOptions, tables: dict):
    """The steel members of the model to NSCP chapter 5, or None."""
    less = tables.get("LIVE LOAD REDUCTION") if options.reduce_live else None
    factors = {} if less is None or not len(less) else dict(zip(
        less["UniqueName"].astype(str), pd.to_numeric(less["Factor on reducible live"], errors="coerce").fillna(1.0)))
    return design_steel(connector.a, connector, strength_combinations(connector.combinations, options.seismic),
                        SteelOptions.read(options.steel), options.pattern_factor, factors, options.system, options.rho)


def _kind(tables: dict, kind: str) -> int:
    """Concrete members of a kind: sdt stops on a building that has none, one of steel beams on concrete columns too."""
    return int(tables["FRAME DATA"]["DesignType"].astype(str).str.casefold().eq(kind).sum())


NO_BEAMS = ["UniqueName", "Story", "SectProp", "Face", "Design_Status", "SupportStatus"]
NO_COLUMNS = ["UniqueName", "Story", "Section", "Column_Design_Status", "Design_Status_Reason"]


def design_beams(tables: dict, options: DesignOptions, progress=None, load_path=None) -> pd.DataFrame:
    from design.concrete.beams.design import design_beams as sdt_beams

    if not _kind(tables, "beam"):
        return pd.DataFrame(columns=NO_BEAMS)
    unknown = set(options.earth_cover_stories) - set(tables["FRAME DATA"]["Story"].astype(str))
    if unknown:
        raise ValueError(f"earth_cover_stories: no members at {', '.join(sorted(unknown))}")
    def design(tables, compatibility, continuity, path):
        return sdt_beams(tables, options.smrf, options.gravity_combo, options.beam_bars,
                         long_limit_divisor=options.long_limit, progress=progress, carrier_depth=options.carrier_depth,
                         compatibility_torsion=compatibility, office_bar_spacing=options.office_bar_spacing, load_path=path,
                         earth_cover_stories=options.earth_cover_stories, exempt_short_spans=options.exempt_short_spans,
                         deflection_stages=options.stages(), deflection_flanges=options.deflection_flanges,
                         girder_continuity=continuity)

    if CURVED in tables and load_path is None:
        from design.concrete.beams.design import load_path_pushes

        load_path = load_path_pushes(tables, options.gravity_combo)
    results = design(tables, options.compatibility_torsion, options.girder_continuity, load_path)
    return finish_beams(results, tables, lambda t: design(t, False, False, load_path), options, load_path)


def design_columns(tables: dict, beams: pd.DataFrame, options: DesignOptions, progress=None):
    from design.concrete.columns.design import design_columns as sdt_columns

    if not _kind(tables, "column"):
        return pd.DataFrame(columns=NO_COLUMNS), pd.DataFrame(), pd.DataFrame()
    if not len(beams):                      # sdt asks for a beam table: one of a member that is nowhere in the model
        beams = pd.DataFrame([{"UniqueName": "(no concrete beam)", "Face": "TOP", "Design_Status": "OK", "Width": 300.0,
                               "Depth": 500.0, "dm": 20.0, "f'c": 28.0, "fy": 414.0}])
    given, beams_there = joint_tables(tables, beams)
    out = sdt_columns(given, beams_there, options.smrf, **options.column_bars, progress=progress,
                      continuous_vertical_bars=options.continuous_bars, bottom_story_cover=options.bottom_cover,
                      check_top_level=options.check_top_level, check_foundation_level=options.check_foundation_level,
                      base_moment=options.base_moment)
    if options.smrf and isinstance(options.base_moment, dict):
        nowhere = set(options.base_moment) - set(out[0].attrs["base_moments"])
        if nowhere:
            raise ValueError(f"base_moment: no column {', '.join(sorted(nowhere))} on a support with no beam there")
    if given is tables:
        return out
    return tuple(plain_names(t) for t in out)


def design_members(analysis, options: DesignOptions, progress=None) -> MemberDesign:
    connector = connect(analysis, options)
    tables, notes = extract(connector, options)
    out = MemberDesign(tables, notes, options=options)
    out.beams = design_beams(tables, options, progress)
    out.columns, out.column_groups, out.joints = design_columns(tables, out.beams, options, progress)
    out.steel = steel_design(connector, options, tables)
    return out
