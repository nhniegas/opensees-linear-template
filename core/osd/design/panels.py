"""Slab and wall design by the copied sdt code: slabs from their loads, walls from the pier forces."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path

DEAD, LIVE = ("Dead", "Super Dead"), ("Live", "Reducible Live", "Roof Live")
WALLS = {"fy": 414.0, "cover": 40.0, "bar_v": 16.0, "bar_h": 12.0, "module": 50.0, "decides": "displacement",
         "ordinary": ()}


@dataclass
class SlabDesign:
    designs: list = field(default_factory=list)       # sdt PanelDesign
    marks: list = field(default_factory=list)
    options: object = None
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)


@dataclass
class WallDesign:
    designs: list = field(default_factory=list)       # (wall, special, legs, sdt StoryDesign)
    inputs: dict = field(default_factory=dict)
    walls: list = field(default_factory=list)
    schedule: list[dict] = field(default_factory=list)
    table: pd.DataFrame = field(default_factory=pd.DataFrame)


    @property
    def failing(self) -> list[str]:
        """``W1 2F: reason`` for each story of a wall that does not pass."""
        return [f"W{w.number} {d.story}: " + ("; ".join(d.problems) or f"P-M ratio {d.pm_ratio:.2f}")
                for w, _, _, d in self.designs if not d.passed]

    def entries(self, values: dict) -> list[dict]:
        """The walls as sdt's wall schedule takes them, the top story first."""
        from design.concrete.walls import WallSection
        from etabs_api.workflows.wall_design import leg_shapes

        out: dict[int, dict] = {}
        for wall, _, legs, d in self.designs:
            shapes, ends = leg_shapes(legs), [q for q in d.boundary if q["needed"]]
            section = WallSection(shapes, values["fc"], values["fy"], values["cover"], values["bar_v"],
                                  d.vertical_spacing, d.curtains)
            spacing = sorted({s for _, s, _ in d.horizontal.values()})
            out.setdefault(wall.number, {"name": f"W{wall.number}", "stories": []})["stories"].insert(0, {
                "story": d.story, "legs": shapes, "section": section, "boundary": d.boundary,
                "thickness": ", ".join(f"{t}" for t in sorted({round(q.thickness) for q in legs})) + " mm",
                "vertical": f"{d.curtains} x {values['bar_v']:g}mm @ {d.vertical_spacing:g}",
                "horizontal": "; ".join(f"{d.curtains} x {values['bar_h']:g}mm @ {s:g}" for s in spacing),
                "elements": ", ".join(f"{q['length']:.0f} mm" for q in ends) or "none"})
        return [out[n] for n in sorted(out)]


def _as_concrete(b, story: str, section) -> tuple[float, float]:
    """(depth, f'c) of the concrete beam with a slab on both sides that is as stiff as a steel beam alone: sdt takes the
    beams for its alpha_f (NSCP 408.10.2.7) as concrete. The steel beam is not composite."""
    from design.concrete.slabs.ddm import flanged_inertia

    slab = next((s for s in b.slabs.values() if s.story == story and not s.opening), None)
    if slab is None:
        return section.depth, 28.0
    m = b.materials[slab.material]
    wanted, low, high = b.materials[section.material].E * section.i33 / m.E, slab.thickness, 5000.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if flanged_inertia(section.width, middle, slab.thickness, 2) < wanted else (low, middle)
    return high, m.fc


def slab_model(b) -> tuple[list, list, list[str]]:
    """The slabs and the beam and wall lines under them, as sdt reads them from ETABS."""
    from design.concrete.slabs.panels import SlabArea, Support

    areas, notes = [], []
    openings = [s for s in b.slabs.values() if s.opening]
    for s in b.slabs.values():
        if s.opening:
            continue
        service = {kinds: 1e3 * sum(p for n, p in s.loads.items() if b.patterns[n].kind in kinds)     # kPa
                   for kinds in (DEAD, LIVE)}
        areas.append(SlabArea(s.name, s.story, b.level(s.story), [tuple(p) for p in s.outline], s.thickness, "",
                              b.materials[s.material].fc, service[DEAD], service[LIVE], "slab loads"))
    holes = len(openings) + sum(len(s.holes) for s in b.slabs.values())
    if holes:
        notes.append(f"{holes} openings are not taken off the panels: detail the slab around them")
    supports = []
    for f in b.frames.values():
        if f.kind == "beam" and f.level:
            q = b.sections[f.section]
            depth, fc = (q.depth, b.materials[q.material].fc) if not q.steel else _as_concrete(b, f.story, q)
            supports += [Support(f.name, f.story, f.i[2], a[:2], c[:2], q.width, depth, "beam", fc) for a, c, *_ in f.pieces]
    for w in b.walls.values():
        supports.append(Support(w.name, w.story, w.z1, tuple(w.a), tuple(w.b), w.thickness, w.z1 - w.z0, "wall",
                                b.materials[w.material].fc))
    return areas, supports, notes


def design_slabs(b, options: dict | None = None) -> SlabDesign:
    """``options``: fields of sdt ``SlabOptions`` (fy, bar, max_spacing, ...), ``max_marks``, ``tolerance``."""
    from design.concrete.slabs.design import SlabOptions
    from design.concrete.slabs.design import design_floor
    from design.concrete.slabs.panels import make_panels
    from design.concrete.slabs.schedule import assign_marks, panel_table

    given = dict(options or {})
    marks = {k: given.pop(k) for k in ("max_marks", "tolerance") if k in given}
    out = SlabDesign(options=SlabOptions(**given))
    areas, supports, out.notes = slab_model(b)
    if areas:
        out.designs = design_floor(make_panels(areas, supports), out.options)
        out.marks = assign_marks(out.designs, out.options.bar, *([marks["max_marks"]] if "max_marks" in marks else []),
                                 **({"tolerance": marks["tolerance"]} if "tolerance" in marks else {}))
        out.table = panel_table(out.designs)
    return out


def plan_panels(design: SlabDesign) -> list[dict]:
    """The panels as the framing plans take them, for the slab marks."""
    from etabs_api.workflows.slab_design import free_end

    return [{"story": d.panel.story, "z": d.panel.z, "centre": list(d.panel.centre), "span": [d.panel.lx, d.panel.ly],
             "angle": d.panel.angle, "mark": d.mark, "kind": d.kind, "short": d.short_dir, "free": free_end(d),
             "passed": d.passed} for d in design.designs]


def add_panels(design, analysis, options, slabs: dict | None = None, walls: dict | None = None, progress=None):
    """Put the slab and wall design on the ``MemberDesign``, where the report and the drawings read them."""
    design.slabs = design_slabs(analysis.building, slabs)
    design.slab_marks, design.slab_panels = design.slabs.marks, plan_panels(design.slabs)
    design.wall_design = design_walls(analysis, options, walls, progress)
    design.walls = design.wall_design.schedule
    return design


def design_walls(analysis, options, given: dict | None = None, progress=None) -> WallDesign:
    """Name the piers with ``osd.loop.walls.label_legs`` before the analysis.
    ``options``: the ``DesignOptions`` that make the combinations; ``given``: changes to ``WALLS``."""
    from etabs_api.workflows import wall_design as wd
    from etabs_api.workflows.wall_piers import plan_walls

    from osd.design.members import combinations, pattern_kinds, strength_combinations
    from osd.loop.walls import WallTables, wall_panels

    b = analysis.building
    values = {**WALLS, "fc": max((b.materials[w.material].fc for w in b.walls.values()), default=28.0), **(given or {})}
    ordinary = {str(n) for n in values.pop("ordinary") or ()}
    out = WallDesign()
    if not b.walls:
        return out
    out.walls = plan_walls(wall_panels(b), [s.name for s in b.stories])
    legs = {leg.label for w in out.walls for story in w.legs.values() for leg in story}
    if not legs <= {c.pier for c in analysis.piers}:
        raise ValueError("The piers were not named by osd.loop.walls.label_legs before the analysis")
    combos = combinations(analysis, options)
    tables = WallTables(analysis, combos, pattern_kinds(analysis))
    kinds = {n: wd.ORDINARY if n.split()[0] in ordinary else wd.SPECIAL for n in wd.wall_names(out.walls)}
    out.designs, out.inputs = wd.design_walls(tables, out.walls, kinds, values,
                                              strength_combinations(combos, options.seismic), progress)
    out.schedule = out.entries(values)
    out.table = wd.results_table(out.designs, values["bar_v"], values["bar_h"])
    return out
