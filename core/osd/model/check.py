"""Checks of the model before and after the analysis: (state, text) with state OK, WARN or FAIL."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from osd.loads.gravity import PatternLoads
from osd.model.building import Building
from osd.model.mesh import build_mesh, near_misses

MODAL_MASS = 0.90                       # NSCP 208.5.3.5.2


def _column_lines(b: Building) -> list[tuple[str, str]]:
    """sdt knows a column line by the end of the name (2F-C1A and 3F-C1A are both C1A). Names it cannot read so make
    each story a column of its own in the design and the schedule."""
    from osd import paths  # noqa: F401 - puts the sdt copy on the path
    from design.concrete.columns.tables import _common_column_mark

    lines, marks = defaultdict(set), defaultdict(set)
    for f in b.frames.values():
        if f.kind == "column":
            place, mark = (round(f.i[0]), round(f.i[1])), _common_column_mark(f.name)
            lines[place].add(mark)
            marks[mark].add(place)
    out = [("WARN", f"column mark {m} is used at {len(p)} places: name the columns <story>-C<number><letter>")
           for m, p in sorted(marks.items()) if len(p) > 1]
    many = [sorted(m)[0] for m in lines.values() if len(m) > 1]
    if many:
        out.append(("WARN", f"{len(many)} column lines have a different mark at each story ({many[0]} ...): sdt reads "
                            "2F-C1A as line C1A, but not 2F-CA1"))
    return out


def check_model(b: Building) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    mesh = build_mesh(b)
    loads = PatternLoads(mesh)
    out += [("WARN", w) for w in loads.warnings]
    for gap, beam, other in near_misses(b):
        out.append(("WARN", f"beam {beam} stops {gap} mm from {other}: they are not connected"))
    out += _column_lines(b)
    used = Counter(n for e in mesh.elements for n in (e.ni, e.nj))
    walls = {int(n) for grid in mesh.wall_grid.values() for row in grid for n in row}
    held = set(mesh.supports)
    for f in b.frames.values():
        for tag, p in (("start", f.i), ("end", f.j)):
            n = mesh.node(p)
            if used[n] == 1 and n not in held and n not in walls:
                kind = "hangs free: no support or column under it" if f.kind == "column" and tag == "start" else "is free"
                state = "FAIL" if f.kind == "column" and tag == "start" else "WARN"
                if f.kind == "column" and tag == "end":
                    continue                        # a column that ends at a roof slab
                out.append((state, f"{f.kind} {f.name}: its {tag} {kind}"))
    beams = {n for e in mesh.elements for n in (e.ni, e.nj) if abs(mesh.xyz[e.ni][2] - mesh.xyz[e.nj][2]) < 1.0}
    for f in b.frames.values():
        if f.kind == "column" and mesh.node(f.i) not in held and mesh.node(f.i) not in walls:
            under = [g for g in b.frames.values() if g.kind == "column" and mesh.node(g.j) == mesh.node(f.i)]
            if not under and mesh.node(f.i) in beams:
                out.append(("WARN", f"column {f.name} is planted on a beam (NSCP 208.4.5, vertical type 4: judge it)"))
    if not held:
        out.append(("FAIL", "the model has no supports"))
    for s in b.stories:
        if any(x.story == s.name for x in b.slabs.values()) and s.name not in b.diaphragms:
            out.append(("WARN", f"story {s.name} has slabs and no rigid diaphragm"))
    if not b.mass_source:
        out.append(("WARN", "no mass source: no modal, spectrum or seismic weight"))
    if not out:
        out.append(("OK", "no loose ends, lost load or missing supports"))
    out.append(("OK", f"{len(b.frames)} frames, {len(b.walls)} wall panels, {len(b.slabs)} slabs, "
                      f"{len(mesh.xyz)} joints, {len(b.stories)} stories"))
    return out


def equilibrium(analysis) -> list[tuple[str, str, float, float]]:
    """(case, direction, applied, reaction) in N for every static case."""
    out = []
    loads = analysis.loads
    for c in analysis.cases:
        if c.kind != "LinStatic":
            continue
        name = c.name + (f" step {c.step}" if c.step else "")
        total = c.R.sum(axis=0)
        if c.name in loads.nodal and c.floor_forces is None:
            out.append((name, "Z", -float(loads.nodal[c.name][:, 2].sum()), float(total[2])))
        elif c.floor_forces is not None:
            force = c.floor_forces.sum(axis=0)
            loose = analysis.statics[c.name] if c.name in analysis.statics else None
            for k, axis in enumerate("XY"):
                applied = float(force[k])
                if loose is not None and loose.direction == axis:
                    applied += float(np.sum(loose.loose))
                out.append((name, axis, applied, float(-total[k])))
    return out


def check_results(analysis, tolerance: float = 1e-3) -> list[tuple[str, str]]:
    """Applied loads against reactions in every static case, and the modal mass."""
    out = []
    rows = equilibrium(analysis)
    big = max((abs(a) for _, _, a, _ in rows), default=0.0)
    for case, axis, applied, reaction in rows:
        if abs(applied - reaction) > tolerance * max(abs(applied), 1e-3 * big, 1.0):
            out.append(("FAIL", f"{case} {axis}: applied {applied / 1e3:,.1f} kN, reactions {reaction / 1e3:,.1f} kN"))
    if not out:
        out.append(("OK", f"loads and reactions agree in {len({r[0] for r in rows})} static cases"))
    if analysis.modes is not None:
        share = analysis.modes.mass_ratio[:, :2].sum(axis=0)
        low = share.min() < MODAL_MASS
        out.append(("FAIL" if low else "OK", f"modal mass X {share[0]:.1%}, Y {share[1]:.1%} in "
                    f"{len(analysis.modes.periods)} modes (at least 90 %: NSCP 208.5.3.5.2)"))
    return out
