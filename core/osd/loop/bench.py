"""The sdt design loop on OpenSees: ``OpenSeesBench`` answers what the ETABS ``Workbench`` answered.

One iteration rebuilds the model with the current sizes, analyses it (the spectrum scaled again to the
static base shear), and designs through the copied sdt code. The rules that choose the sizes are
sdt's and are not touched here.
"""
from __future__ import annotations

import os
from dataclasses import replace

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from etabs_api.workflows import design_loop as dl
from etabs_api.workflows.sections import parse_section

from osd.analysis.run import analyze
from osd.design.curved import TABLE as CURVED
from osd.design.curved import joint_tables, plain_names
from osd.design.members import DesignOptions, combinations, connect, finish_tables, pattern_kinds, strength_combinations
from osd.design.members import design_beams as members_design_beams
from osd.design.members import design_columns as members_design_columns
from osd.design.members import steel_design
from osd.loop.settings import LoopOptions, loop_settings
from osd.loop.sizes import build_with, define_section
from osd.loop.walls import WallTables, label_legs, wall_panels
from osd.results.drift import DriftOptions, check_drift


class OpenSeesBench(dl.Workbench):
    """``build``: ``build(sizes) -> Building`` of the job. ``sizes``: the sizes to start from (those
    of the file when left out). ``combos``: the strength combinations, when not all of them."""

    def __init__(self, build, settings, design: DesignOptions | None = None, drift: DriftOptions | None = None,
                 options: LoopOptions | None = None, log_path: str = os.devnull, sizes: dict[str, str] | None = None,
                 combos: list[str] | None = None, progress=None, verbose: bool = True):
        self.build, self.run_settings = build, settings
        self.design, self.drift = design or DesignOptions(), drift or DriftOptions()
        self.options = options or LoopOptions(loop_defaults())
        self.settings = loop_settings(self.options, self.design, self.drift, combos or [])
        self.chosen = list(combos) if combos else None
        self.log_path, self.verbose = str(log_path), verbose
        self.progress = progress or (lambda text: None)
        self.sizes = dict(sizes or {})
        self.tables, self.column_geometry, self.foundation_columns = {}, {}, set()
        self.stage = self.last = ""
        self.connector = self.model = self.analysis = None
        self.wall_inputs, self.walls = {}, []
        self._rebuild()
        self.solve()

    # ---- model ----
    def _rebuild(self) -> None:
        said = getattr(self, "_told", set())

        def once(text: str) -> None:
            if text not in said:
                said.add(text)
                self.log("  " + text)

        self._told = said
        self.building = build_with(self.build, self.sizes, once)
        if self.building.walls:                   # also without wall design: rho reads the piers
            label_legs(self.building)
        self.stale = True

    def solve(self) -> None:
        """Analyse the model as it is now, and serve its results to sdt."""
        self.analysis = analyze(self.building, self.run_settings)
        make = self._wall_tables if self.settings.design_walls and self.building.walls else connect
        self.connector = make(self.analysis, self.design)
        self.model = self.connector.sap_model
        built = strength_combinations(combinations(self.analysis, self.design), self.design.seismic)
        missing = sorted(set(self.chosen or ()) - set(built))
        if missing:
            raise ValueError("Combinations that the model does not have: " + ", ".join(missing))
        self.settings.combos = self.chosen or built
        self.stale = False

    @staticmethod
    def _wall_tables(analysis, design: DesignOptions) -> WallTables:
        return WallTables(analysis, combinations(analysis, design), pattern_kinds(analysis))

    def change_settings(self, settings=None, design: DesignOptions | None = None) -> None:
        """Other analysis settings (Ax) or design options (rho) for the iterations that follow."""
        self.run_settings = settings or self.run_settings
        if design is not None:
            self.design = design
        self.stale = True

    # ---- steps of the loop ----
    def analyze(self):
        self.show("Analysis and response spectrum scaling")
        if self.stale:
            self.solve()
        a = self.analysis
        for name, scale in a.scales.items():
            direction = self.run_settings.spectra[name][0]
            static = [f for n, f in a.statics.items() if f.direction == direction
                      and self.run_settings.seismic_cases[n][2] != name.endswith("D")]
            text = f"static {static[0].base_shear / 1e3:,.0f} kN, " if static else ""
            self.log(f"  {direction}: {text}{name} scale {scale:,.1f} mm/s2 per g")
        periods = {f.direction: f.period for f in a.statics.values()}
        if periods:
            self.log("  periods: " + ", ".join(f"{d} {t:.3f} s" for d, t in periods.items()))
        return a

    def sections(self) -> dict:
        """As sdt reads them, with the sizes given since the last analysis."""
        found = super().sections()
        if self.stale:
            for name, f in self.building.frames.items():
                if name in found:
                    found[name] = parse_section(f.section) or found[name]
        return found

    def drift_excess(self) -> dict:
        from etabs_api.workflows.drift_check import drift_excess

        report = self.drift_report()
        return {} if report is None else drift_excess(report)

    def drift_report(self):
        """The drift of the current sizes at every stiffness level. None: the building has no story drift."""
        if self.stale:
            self.solve()
        return check_drift(self.analysis, self.drift, self.design, lambda text: self.show("Drift check", text))

    def design_walls(self) -> list:
        if not self.building.walls:
            return []
        from etabs_api.workflows.wall_design import ORDINARY, SPECIAL, design_walls, wall_names
        from etabs_api.workflows.wall_piers import plan_walls

        if self.stale:
            self.solve()
        self.walls = plan_walls(wall_panels(self.building), [s.name for s in self.building.stories])
        ordinary = {str(n) for n in self.options.values["walls"]["ordinary"] or ()}
        kinds = {name: ORDINARY if name.split()[0] in ordinary else SPECIAL for name in wall_names(self.walls)}
        designs, self.wall_inputs = design_walls(self.connector, self.walls, kinds, self.settings.wall_values,
                                                 self.settings.combos, lambda text: self.show("Wall design", text))
        return designs

    # ---- curved beams and steel members: as ``osd design`` does them ----
    def extract(self) -> None:
        super().extract()
        self.tables = finish_tables(self.connector, self.tables)

    def concrete(self, kind: str) -> bool:
        return any(f.kind == kind and not self.building.sections[f.section].steel for f in self.building.frames.values())

    def design_steel(self):
        """The steel members with the sizes and forces of now, or None."""
        if self.stale:
            self.solve()
        if self.design.reduce_live and "LIVE LOAD REDUCTION" not in self.tables:
            self.extract()                                      # the areas the members carry do not change with their sizes
        return steel_design(self.connector, self.design, self.tables)

    def design_beams(self):
        if CURVED not in self.tables and self.concrete("beam"):
            return super().design_beams()
        if not self.concrete("beam"):
            return members_design_beams(self.tables, self.design)
        return members_design_beams(self.tables, self.design, lambda text: self.show("Beam design", str(text)), self.load_path())

    def design_columns(self, beams):
        if not (self.concrete("beam") and self.concrete("column")):
            report, self.column_groups, _ = members_design_columns(self.tables, beams, self.design)
            self.column_geometry = report.attrs.get("slenderness_geometry", {})
            self.foundation_columns = set(report.attrs.get("foundation_columns", []))
            self.no_capacity_shear = self.foundation_columns | set(report.attrs.get("top_columns", []))
            self.clear_heights = dict(report.attrs.get("clear_heights", {}))
            self.beam_moment_limits = dict(report.attrs.get("beam_moment_limits", {}))
            self.joint_ratios = dict(report.attrs.get("joint_ratios", {}))
            return report
        mine = self.tables
        self.tables, beams = joint_tables(mine, beams)
        try:
            report = super().design_columns(beams)
        finally:
            curved, self.tables = self.tables is not mine, mine
        if not curved:
            return report
        self.column_groups = plain_names(self.column_groups)
        return plain_names(report)

    # ---- new sizes ----
    def apply(self, actions: dict, current: dict, grown: set[str]) -> list:
        self.show("Resizing", f"{len(actions)} members to change")
        changes = []
        for name, (section, reason) in sorted(actions.items()):
            old = current[name]
            if section == old:
                self.log(f"  {name}: {old.name} - {reason}")
                continue
            try:
                define_section(self.building, section.name)
            except ValueError as error:
                self.log(f"  {name}: could not create {section.name} ({error})")
                continue
            was = self.building.frames[name].section
            changes.append(dl.Change(name, was, section.name, reason))
            self.sizes[name] = section.name
            if section.area > old.area:
                grown.add(name)
            self.log(f"  {name}: {was} -> {section.name}  ({reason})")
        if changes:
            self._rebuild()
        return changes

    def apply_wall_thickness(self, actions: dict) -> list:
        from osd.loop.sizes import wall_name

        changes = []
        for (label, story), (thickness, reason, panels) in sorted(actions.items()):
            for panel in panels:
                wall = self.building.walls[panel]
                new = wall_name(thickness, wall.material)
                changes.append(dl.Change(panel, wall_name(wall.thickness, wall.material), new, reason))
                self.sizes[panel] = new
            self.log(f"  {label} {story}: {thickness:.0f} mm  ({reason})")
        if changes:
            self._rebuild()
        return changes

    def without_shrinking(self) -> None:
        """From here on no member gets smaller (used when the loads went up after it converged)."""
        self.settings = replace(self.settings, downsize_ratio=0.0)


def loop_defaults() -> dict:
    from osd.loop.settings import read_options

    return read_options().values
