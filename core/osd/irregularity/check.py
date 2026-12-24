"""Structural irregularities of NSCP 2015 Tables 208-9 and 208-10, and the P-delta ratio.

The arithmetic is sdt's; the inputs come from OpenSees. The clauses cited here were read in
NSCP 2015 Vol. 1 (PDF pages 260 to 263 and 272); sdt cites the UBC 97 tables they came from.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from osd.analysis.run import analyze
from osd.results.story import StoryResults

GRAVITY = ("Dead", "Super Dead", "Live", "Reducible Live")
CLAUSES = {
    ("Vertical irregularities", "1"): "NSCP Table 208-9 type 1 (UBC 97 Table 16-L)",
    ("Vertical irregularities", "2"): "NSCP Table 208-9 type 2 (UBC 97 Table 16-L)",
    ("Vertical irregularities", "3"): "NSCP Table 208-9 type 3 (UBC 97 Table 16-L)",
    ("Vertical irregularities", "4"): "NSCP Table 208-9 type 4 (UBC 97 Table 16-L)",
    ("Vertical irregularities", "5"): "NSCP Table 208-9 type 5, 208.4.9.1 (UBC 97 Table 16-L)",
    ("Plan irregularities", "1"): "NSCP Table 208-10 type 1, 208.5.1.4 (UBC 97 Table 16-M)",
    ("Plan irregularities", "2"): "NSCP Table 208-10 type 2 (UBC 97 Table 16-M)",
    ("Plan irregularities", "3"): "NSCP Table 208-10 type 3 (UBC 97 Table 16-M)",
    ("Plan irregularities", "4"): "NSCP Table 208-10 type 4 (UBC 97 Table 16-M)",
    ("Plan irregularities", "5"): "NSCP Table 208-10 type 5 (UBC 97 Table 16-M)",
    ("P-delta", "P"): "NSCP 208.6.3 (UBC 97 1630.1.3)",
}
WORDING = (("UBC 1629.9.1", "NSCP 208.4.9.1"), ("UBC 1630.8.2", "NSCP 208.5.1.5.1"), ("(UBC 1630.7)", "(NSCP 208.5.1.4)"),
           ("Ax is reported here; it is not applied to the seismic patterns of the model.",
            "The template applies it: see the seismic factors."),
           ("In seismic zones 3 and 4, P-delta", "In Seismic Zone 4, P-delta"))
DRIFT_STEP = 1.3          # NSCP 208.4.5.2, the exception to types 1 and 2


@dataclass
class Irregularity:
    report: object                              # sdt's IrregularityReport
    irregular: list[str] = field(default_factory=list)
    to_judge: list[str] = field(default_factory=list)
    consequences: list[str] = field(default_factory=list)
    ax: dict[tuple[str, str], float] = field(default_factory=dict)

    @property
    def is_regular(self) -> bool:
        return not self.irregular

    def text(self) -> str:
        body = self.report.report().plain()
        head = body.split("What follows")[0].rstrip().rstrip("-").rstrip()
        return "\n".join([head, "", "--- What follows ---", *self.consequences, *self.report.notes, ""])


def smooth_drift(drifts: list[tuple], heights: dict[str, float], stories: list[str]) -> bool:
    """The exception of NSCP 208.4.5.2: no story drift ratio over 1.3 times that of the story
    above, the top two stories left out."""
    ratio = {(s, case): average / heights[s] for s, case, _, _, average in drifts}
    cases = {case for _, case in ratio}
    return len(stories) > 2 and all(
        ratio[low, c] <= DRIFT_STEP * ratio[up, c] for c in cases
        for up, low in zip(stories[1:], stories[2:]) if (low, c) in ratio and (up, c) in ratio)


def stability_rows(analysis, stories: StoryResults) -> list[tuple]:
    """First-order drifts: the static cases again with P-Delta off."""
    s = analysis.settings
    own = {n: c for n, c in s.seismic_cases.items() if c[1] and c[2]}
    first = StoryResults(analyze(analysis.building, replace(s, pdelta=False, spectra={}, wind=None, seismic_cases=own)))
    axial = stories.axial([n for n, p in analysis.building.patterns.items() if p.kind in GRAVITY])
    level = {x.name: x for x in first.levels}
    return [(story, case, d, axial[story], first.shear(case, level[story])["XY".index(d)], average, level[story].height)
            for story, case, d, _, average in first.drifts()]


def consequences(items, count: int, height_m: float) -> list[str]:
    """What the irregularities ask for, by the NSCP clauses."""
    found = [i for i in items if i.irregular and i.group != "P-delta"]
    if not found:
        return ["No irregularity among the types computed. The types left to the engineer still decide.",
                "Spectrum scaling: a regular structure may go down to 90 % of the static base shear "
                "(NSCP 208.5.3.5.4); 100 % is used until the judged types are confirmed."]
    names = ", ".join(("vertical" if i.group.startswith("Vertical") else "plan") + f" type {i.name[0]}" for i in found)
    small = count <= 5 and height_m <= 20.0 + 1e-6
    out = [f"The structure is irregular ({names}).",
           f"Static procedure: {'allowed' if small else 'not allowed'} for an irregular structure of {count} stories, "
           f"{height_m:.1f} m (NSCP 208.4.8.2 item 3: at most five stories or 20 m).",
           "Spectrum scaling: 100 % of the static base shear (NSCP 208.5.3.5.4)."]
    if any(i.group.startswith("Vertical") and i.name[0] in "123" for i in found):
        out.append("Vertical types 1, 2 and 3: the dynamic procedure is to be used (NSCP 208.4.8.3 item 2).")
    if any(i.group.startswith("Plan") and i.name[0] in "15" for i in found):
        out.append("Orthogonal effects are to be considered (NSCP 208.7.1): the combinations take 100 % of one "
                   "direction with 30 % of the other.")
    return out


def check_irregularity(analysis, column_report=None, log=lambda text: None) -> Irregularity:
    from etabs_api.workflows import irregularity as ir
    from etabs_api.workflows.seismic_factors import level_ax

    b, s = analysis.building, analysis.settings
    stories = StoryResults(analysis)
    order, by_name = stories.order, {x.name: x for x in stories.levels}
    masses = stories.masses()
    drifts, moved = stories.drifts(), stories.displacements()

    spans: dict[str, list] = {}
    tops = set()
    for f in b.frames.values():
        if f.kind == "column":
            spans.setdefault(f.story, []).append(f.j[:2])
            tops.add(analysis.mesh.node(f.j))
    for w in b.walls.values():
        spans.setdefault(w.story, []).extend([w.a, w.b])
    held = tops | set(analysis.mesh.supports)
    planted = sorted(f.name for f in b.frames.values() if f.kind == "column" and analysis.mesh.node(f.i) not in held)
    extents = [(n, *(max(p[k] for p in spans[n]) - min(p[k] for p in spans[n]) for k in (0, 1)))
               if spans.get(n) else (n, 0.0, 0.0) for n in order]
    outlines: dict[str, list] = {}
    for slab in b.slabs.values():
        if not slab.opening:
            outlines.setdefault(slab.story, []).append(slab.outline)
    shapes = [(n, ir.plan_shape(outlines[n])) for n in order if n in outlines]
    corners, opening = ir.plan_items([x for x in shapes if x[1] is not None])
    offset, plane, parallel = ir.judged_items(planted, len(order))

    bare = [n for n in order if n not in {f.story for f in analysis.engine.floors}]
    compared, below, minor = ir.compared_stories([m for m in masses if m[1] > 1e-9],
                                                 s.seismic.bottom if s.seismic else None)
    bare = [n for n in bare if n not in below]
    compared = [n for n in compared if n not in bare]
    minor = [n for n in minor if n not in bare]
    strengths = None
    if column_report is not None and len(column_report):
        strengths = [r for r in ir.story_strengths(column_report, order) if r[0] in compared]
    soft = ir.soft_story_item([r for r in stories.stiffness() if r[0] in compared], compared)
    heavy = ir.mass_item([m for m in masses if m[0] in compared])
    if smooth_drift(drifts, {n: by_name[n].height for n in order}, compared):
        for item in (soft, heavy):
            if item.irregular:
                item.status = ir.OK
                item.verdict = ("deemed regular by the exception of NSCP 208.4.5.2 (no drift ratio over 1.3 times that "
                                f"of the story above); by the table: {item.verdict}")
    log("First-order analysis for the P-delta ratio")
    items = [soft, heavy, ir.geometry_item([e for e in extents if e[0] in compared]), offset,
             ir.weak_story_item(strengths),
             ir.torsion_item(drifts, moved, [n for n in order if n not in bare]), corners, opening, plane, parallel,
             ir.stability_item(stability_rows(analysis, stories), bool(s.pdelta and b.pdelta),
                               s.seismic.r if s.seismic else None, True)]
    for item in items:
        item.ref = CLAUSES.get((item.group, item.name[0]), item.ref)
        for old, new in WORDING:
            item.notes = [n.replace(old, new) for n in item.notes]
    report = ir.IrregularityReport(b.title, items, list(stories.static_seismic()))
    note = ir.levels_note(below, minor, bare)
    if note:
        report.notes.append(note)
    base = by_name[s.seismic.bottom].top if s.seismic and s.seismic.bottom in by_name else b.base
    above = [x for x in stories.levels if x.top > base + 1.0]
    out = Irregularity(report, [f"{i.group}: {i.name}" for i in items if i.irregular and i.group != ir.STABILITY],
                       [i.name for i in items if i.status == ir.INFO],
                       consequences(items, len(above), (max(x.top for x in above) - base) / 1000.0), level_ax(moved))
    return out
