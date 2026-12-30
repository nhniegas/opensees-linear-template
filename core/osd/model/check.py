"""Checks of the model before and after the analysis: (state, text) with state OK, WARN or FAIL."""
from __future__ import annotations

import copy
from collections import Counter, defaultdict

import numpy as np
import shapely

from osd.loads.gravity import PatternLoads
from osd.loads.lateral import LATERAL_WIND, ROOF_WIND
from osd.loads.panels import slab_strips
from osd.model.building import Building
from osd.model.mesh import build_mesh, near_misses

MODAL_MASS = 0.90                       # NSCP 208.5.3.5.2


def _column_lines(b: Building) -> list[tuple[str, str]]:
    """sdt knows a column line by the end of the name (2F-C1A and 3F-C1A are both C1A). Names it cannot read so make
    each story a column of its own in the design and the schedule."""
    from design.concrete.columns.tables import _common_column_mark

    from osd import paths  # noqa: F401 - puts the sdt copy on the path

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


def _stacked_slabs(b: Building) -> list[tuple[str, str]]:
    """Slabs of one floor over each other. Here both weigh and both loads act; ETABS keeps one of them
    there, and the weight and the loads of the other are lost without a message."""
    out, floors = [], defaultdict(list)
    for s in b.slabs.values():
        if not s.opening:
            shape = shapely.Polygon(s.outline).buffer(0)
            for hole in s.holes:                       # an opening of the floor cuts both slabs: no matter here
                shape = shape.difference(shapely.Polygon(hole).buffer(0))
            floors[s.story].append((s.name, shape))
    for story, shapes in floors.items():
        tree = shapely.STRtree([x for _, x in shapes])
        for i, (name, shape) in enumerate(shapes):
            for k in sorted(int(k) for k in tree.query(shape) if k > i):
                area = shape.intersection(shapes[k][1]).area / 1e6
                if area > 0.1:
                    out.append(("WARN", f"slabs {name} and {shapes[k][0]} overlap at {story} over {area:.1f} m2: the weight "
                                        "and the loads of both act here, ETABS keeps those of one"))
    return out


def _bare_edges(b: Building) -> list[tuple[str, str]]:
    """Slab edges with no beam or wall. A membrane in ETABS sends the share of such an edge to the joints at its
    ends, past the beams; here the beams around the slab take it."""
    like_etabs = copy.copy(b)
    like_etabs.bare_edges_carry = True
    area, names = defaultdict(float), defaultdict(list)
    for name, strips in slab_strips(like_etabs)[0].items():
        bare = sum((t0 + t1) / 2 * (e - a) for support, a, e, t0, t1 in strips if not isinstance(support, str)) / 1e6
        if bare > 1.0:
            story = b.slabs[name].story
            area[story] += bare
            names[story].append((bare, name))
    where = "here also: bare_edges_carry" if b.bare_edges_carry else "here the beams around take it"
    return [("WARN", f"{story}: {len(names[story])} slabs have edges with no beam, for {area[story]:.0f} m2 of load ("
                     + ", ".join(n for _, n in sorted(names[story], reverse=True)[:6])
                     + f"). ETABS sends it to the joints at the ends of the edge, past the beams; {where}")
            for story in area]


def _steel(b: Building, mesh) -> list[tuple[str, str]]:
    """What the steel design cannot see by itself."""
    from types import SimpleNamespace

    from osd.steel.framing import Framing

    own = [f for f in b.frames.values() if b.sections[f.section].steel]
    if not own:
        return []
    framing, out, seen = Framing(SimpleNamespace(building=b, mesh=mesh)), [], set()
    for f in own:
        other = framing.cut_in_line(f.name) if f.kind == "beam" else ""
        if other and frozenset((f.name, other)) not in seen:
            seen.add(frozenset((f.name, other)))
            out.append(("FAIL", f"steel beams {f.name} and {other} only continue each other: make them one beam, or its unbraced length, "
                                "span and deflection come out too short"))
    rigid = [f.name for f in own if f.kind == "beam" and any(
        "M3" not in r and any(b.frames[g].kind == "column" for g in framing.at[framing.nodes[f.name][-k][0]])
        for k, r in enumerate((f.release_i, f.release_j)))]
    mixed = [n for n in rigid if any(b.frames[g].kind == "column" and not b.sections[b.frames[g].section].steel
                                     for end in (0, -1) for g in framing.at[framing.nodes[n][end][0]])]
    if mixed:
        out.append(("WARN", f"{len(mixed)} steel beams have a moment connection to a concrete column ({', '.join(mixed[:5])}"
                            f"{', ...' if len(mixed) > 5 else ''}): NSCP Part 2A has no rules for it, and none are checked. "
                            "Beams that carry gravity only: pinned=True"))
    for f in own:
        if f.kind == "brace" and not f.truss:
            for end in (0, -1):
                node = framing.nodes[f.name][end][0]
                if len(framing.at[node]) == 1 and node not in mesh.supports and node not in framing.walls:
                    out.append(("FAIL", f"brace {f.name} meets nothing at its {'top' if end else 'foot'}"))
    return out


def _trusses(b: Building, mesh) -> list[tuple[str, str]]:
    from types import SimpleNamespace

    from osd.steel.framing import Framing

    if not b.trusses:
        return []
    framing, out = Framing(SimpleNamespace(building=b, mesh=mesh)), []
    levels = {round(b.level(s)) for s in b.diaphragms}
    for t in b.trusses.values():
        own = set(t.names)
        for k, p in enumerate(t.ends):
            node = mesh.node(p)
            if node not in mesh.supports and node not in framing.walls and not framing.at[node] - own:
                out.append(("FAIL", f"truss {t.name} bears on nothing at its {'end' if k else 'start'}"))
        for part in ("top", "bottom"):
            line = [b.frames[n] for n in t.members.get(part, ())]
            if not line:
                continue
            if all(f.level and round(f.i[2]) in levels for f in line):
                out.append(("WARN", f"the {part} chord of truss {t.name} is in a rigid floor, which takes its axial force in the analysis: "
                                    "it is worked out from the webs instead (ETABS reports none)"))
            ends = {framing.nodes[line[0].name][0][0], framing.nodes[line[-1].name][-1][0]}
            if not any(n not in ends and framing._holds_chord(n, framing.direction(f.name, n), t.name)
                       for f in line for n, _ in framing.nodes[f.name]):
                slab = part == "top" and all(framing.under_slab(f) for f in line)
                out.append(("WARN", f"no member holds the {part} chord of truss {t.name} sideways between its ends: it is checked with its "
                                    "whole length unbraced. " + ("If the slab holds it, set slab_braces_beams in design.yaml, or give Ly"
                                                                 if slab else "Add its bracing, or give Ly in design.yaml")))
            webs = {mesh.node(p) for n in t.names if not b.frames[n].chord for p in (b.frames[n].i, b.frames[n].j)}
            for f in line:
                bent = {g for n, _ in framing.nodes[f.name][1:-1] if n not in webs for g in framing.at[n] - own}
                if bent:
                    out.append(("WARN", f"{', '.join(sorted(bent)[:5])} meet{'s' if len(bent) == 1 else ''} chord {f.name} between its joints: "
                                        "the chord is bent there"))
    return out


def _roof_wind(b: Building, loads: PatternLoads) -> list[tuple[str, str]]:
    """Wind on roofs: up in WUP, down in WDOWN, and none in WX and WY, which the combinations take with both signs."""
    out, net = [], {}
    for name, p in b.patterns.items():
        if p.kind != "Wind":
            if name in (*LATERAL_WIND, *ROOF_WIND):
                out.append(("FAIL", f"pattern {name} is of the kind {p.kind}: the combinations take it as wind, give it the kind Wind"))
            continue
        z = np.asarray(loads.lumped.get(name, 0.0)) - loads.direct.get(name, np.zeros((len(loads.mesh.xyz), 6)))[:, 2]      # down
        up, down = float(-z[z < 0].sum()) / 1e3, float(z[z > 0].sum()) / 1e3
        if name in ROOF_WIND:
            net[name] = down - up
        elif name in LATERAL_WIND:
            if up + down > 1.0:
                out.append(("WARN", f"pattern {name} has wind on a roof ({up:.0f} kN up, {down:.0f} kN down): the combinations take {name} with both "
                                    "signs, so it also acts the other way. Give the roof its wind in WUP (up) and WDOWN (down)"))
        elif up + down > 0 or np.abs(loads.direct.get(name, 0.0)).max() > 0 or loads.pieces.get(name):
            out.append(("WARN", f"pattern {name} is wind, but in no combination: only {', '.join((*LATERAL_WIND, *ROOF_WIND))} are"))
    if net.get("WUP", 0.0) > 1e-3:
        out.append(("FAIL", f"pattern WUP pushes the roof down by {net['WUP']:.1f} kN: suction has a negative sign"))
    if net.get("WDOWN", 0.0) < -1e-3:
        out.append(("FAIL", f"pattern WDOWN lifts the roof by {-net['WDOWN']:.1f} kN: pressure has a positive sign"))
    if net.get("WUP") and not net.get("WDOWN"):
        out.append(("WARN", "the roof has wind suction (WUP) and no wind pressure (WDOWN). Purlins and sheets need at least 0.77 kPa each way "
                            "(NSCP 207E.2.2), and a sloping roof can have pressure on its frames too (NSCP Figure 207B.4-1, note 3)"))
    return out


def check_model(b: Building) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    mesh = build_mesh(b)
    loads = PatternLoads(mesh)
    out += [("WARN", w) for w in loads.warnings]
    out += _roof_wind(b, loads)
    for gap, beam, other in near_misses(b):
        out.append(("WARN", f"beam {beam} stops {gap} mm from {other}: they are not connected"))
    out += _column_lines(b)
    out += _stacked_slabs(b)
    out += _bare_edges(b)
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
    under = {mesh.node(p) for f in b.frames.values() if f.kind == "column" for p in (f.i, f.j)} | walls | held
    for f in b.frames.values():
        if f.path:
            inside = {mesh.elements[k].ni for k in mesh.pieces[f.name][1:]}
            if inside & under:
                out.append(("FAIL", f"curved beam {f.name} has a column, wall or support between its ends: make it two beams there"))
        if f.curved == "plan" and f.mods.get("J", 1.0) < 0.1:
            out.append(("WARN", f"curved beam {f.name}: torsion stiffness factor {f.mods.get('J', 1.0):g}. Its torsion is needed for "
                                "equilibrium: do not leave it out (ACI R6.3.1.1)"))
        if f.curved == "plan" and (f.release_i or f.release_j):
            out.append(("FAIL", f"curved beam {f.name} turns over about the line of its ends: no released ends"))
    out += _steel(b, mesh)
    out += _trusses(b, mesh)
    if not held:
        out.append(("FAIL", "the model has no supports"))
    for s in b.stories:
        if any(x.story == s.name for x in b.slabs.values()) and s.name not in b.diaphragms:
            out.append(("WARN", f"story {s.name} has slabs and no rigid diaphragm"))
    rafters = [f.name for f in b.frames.values() if f.kind == "beam" and not f.truss and not f.path and b.sections[f.section].steel
               and abs(f.i[2] - f.j[2]) > 1.0 and f.story not in b.diaphragms]
    if rafters and not any(f.kind == "brace" and not f.truss for f in b.frames.values()):
        out.append(("WARN", f"no brace lies in the plane of the roof: only the weak axis of the {len(rafters)} rafters ({rafters[0]}, ...) "
                            "keeps it from racking, and purlins and struts then move with them. Add the bracing, or say what holds the roof"))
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
            applied = loads.nodal[c.name].sum(axis=0)
            out.append((name, "Z", -float(applied[2]), float(total[2])))
            out += [(name, axis, float(applied[k]), float(-total[k])) for k, axis in enumerate("XY")
                    if max(abs(applied[k]), abs(total[k])) > 1.0]
        elif c.floor_forces is not None:
            force = c.floor_forces.sum(axis=0)
            loose = analysis.statics[c.name] if c.name in analysis.statics else None
            for k, axis in enumerate("XY"):
                applied = float(force[k])
                if loose is not None and loose.direction == axis:
                    applied += float(np.sum(loose.loose))
                out.append((name, axis, applied, float(-total[k])))
    return out


def check_coefficients(seismic) -> list[tuple[str, str]]:
    """Soil SE in zone 4: NSCP Table 208-7 has Ca = 0.44 Na where UBC 97, and with it ETABS "Per Code", has 0.36 Na."""
    from etabs_api.workflows.ubc97 import nscp_ca_of_typed

    found = nscp_ca_of_typed(seismic.ca, seismic.cv) if seismic is not None else None
    return [] if found is None else [("FAIL", f"Ca {seismic.ca:g} with Cv {seismic.cv:g} is the value of UBC 97 for soil {found[0]} in zone 4: "
                                              f"NSCP Table 208-7 has Ca {found[1]:.3f} there")]


def check_results(analysis, tolerance: float = 1e-3) -> list[tuple[str, str]]:
    """Applied loads against reactions in every static case, the modal mass, and Ca on soft soil."""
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
        text = f"modal mass X {share[0]:.1%}, Y {share[1]:.1%} in {len(analysis.modes.periods)} modes"
        if analysis.settings.seismic is None:              # the modes are shown, no force comes from them
            out.append(("OK", f"{text}: criteria.yaml has no earthquake, nothing is designed with them"))
        else:
            out.append(("FAIL" if share.min() < MODAL_MASS else "OK", f"{text} (at least 90 %: NSCP 208.5.3.5.2)"))
    return out + check_coefficients(analysis.settings.seismic)
