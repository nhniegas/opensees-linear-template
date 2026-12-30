"""What the review page holds, taken from the analysis and the design.

Load cases go in whole (forces at every station); the page adds them to combinations itself, by the
rules of ``osd.viz.results.combined``: a stepped case by its largest and smallest value, a spectrum
both ways, and the reducible live load of each member with the factor its design used.
"""
from __future__ import annotations

import re
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.report import facts, tables
from osd.review.ties import Sections, beam_section, column_section
from osd.viz import geometry, results, stories

FORCES = ("P", "V2", "V3", "T", "M2", "M3")
CURVE = 9                       # points of a deflected member
FULL = 32767
FRAMES = ("beam", "column", "brace")

GREEK = {"varepsilon": "ε", "phi": "φ", "rho": "ρ", "Delta": "Δ", "Sigma": "Σ", "sigma": "σ", "alpha": "α", "lambda": "λ",
         "ell": "ℓ", "beta": "β", "delta": "δ", "psi": "ψ", "sqrt": "√", "geq": "≥", "leq": "≤", "times": "×", "Omega": "Ω"}


def plain(text) -> str:
    """LaTeX of sdt's calculation sheets as text with <sub> and <sup> written _{..} and ^{..}."""
    s = "" if text is None else str(text)
    if "$" not in s and "\\" not in s:
        return s
    s = re.sub(r"\\(?:text|mathrm|mathit)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\([A-Za-z]+)", lambda m: GREEK.get(m[1], ""), s).replace("\\,", " ").replace("\\", "")
    s = s.replace("$", "")
    return re.sub(r"([_^])([A-Za-z0-9+\-'])", r"\1{\2}", s)


def _cell(v):
    """A table cell for JSON: numbers with five figures, words as they are."""
    if v is None or v is pd.NaT:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "Yes" if v else "No"
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(f"{v:.5g}") if np.isfinite(v) else ""
    return plain(v)


def _table(title, header, rows, note="") -> dict:
    return {"t": title, "h": [plain(h) for h in header], "r": [[_cell(v) for v in r] for r in rows], "n": plain(note)}


def _sheets_of(member) -> list[dict]:
    """The tables of an sdt calculation sheet."""
    return [_table(t.title, t.header, t.rows, t.note) for t in member.tables]


def _num(v):
    v = facts.number(v)
    return float(f"{v:.4g}") if np.isfinite(v) else None


def _count(v) -> int:
    v = facts.number(v)
    return int(v) if np.isfinite(v) else 0


# ---- the model ----
def items(b) -> tuple[list[dict], list]:
    """Every member, wall and slab with its solid, in one order that the arrays follow."""
    out, solids = [], []
    for f in b.frames.values():
        s = b.sections[f.section]
        m = b.materials[s.material]
        solids.append(geometry.member(b, f))
        out.append({"name": f.name, "kind": f.kind, "story": f.story, "sec": f.section,
                    "size": s.size,
                    "w": s.width, "d": s.depth, "round": int(s.circular), "i": list(f.i), "j": list(f.j), "L": f.length,
                    **({"steel": [m.fy, m.fu], "outline": s.shape.outline, "wall": [s.shape.tw, s.shape.tf]} if s.steel else
                       {"fc": m.fc, "fy": s.fy, "fys": s.fys}), "E": m.E, "mat": s.material, "angle": f.angle,
                    "mods": f.mods, "rel": [f.release_i, f.release_j], "rz": f.rigid_zone, "card": f.cardinal,
                    "R": np.round(geometry.axes(f.i, f.j, f.angle), 6).tolist(), **({} if f.joined or f.truss else {"loose": 1}),
                    **({"truss": f.truss} if f.truss else {})})
        if f.path:                                     # its joints, the distance of each along it, and the local axes there
            out[-1]["path"] = [np.round(p, 1).tolist() for p in f.points]
            out[-1]["ps"] = [round(s, 1) for *_, s, _ in f.pieces] + [round(f.length, 1)]
            out[-1]["pR"] = [np.round(R, 5).tolist() for R in geometry.turned(f)]
            out[-1]["curved"] = f.curved
    for w in b.walls.values():
        length = float(np.hypot(w.b[0] - w.a[0], w.b[1] - w.a[1]))
        solids.append(geometry.wall(w))
        d = [(w.b[0] - w.a[0]) / length, (w.b[1] - w.a[1]) / length, 0.0]
        out.append({"name": w.name, "kind": "wall", "story": w.story, "sec": f"{w.thickness:.0f} mm",
                    "size": f"{length:.0f} x {w.thickness:.0f}", "i": [*w.a, w.z0], "j": [*w.b, w.z1], "L": w.z1 - w.z0,
                    "fc": b.materials[w.material].fc, "E": b.materials[w.material].E, "mat": w.material, "mods": w.mods,
                    "pier": w.pier, "R": [[0, 0, 1], d, [-d[1], d[0], 0.0]]})
    areas = facts.slab_areas(b)
    for s in b.slabs.values():
        solid = None if s.opening else geometry.slab(b, s)
        if solid is not None:
            solids.append(solid)
            z = b.level(s.story)
            out.append({"name": s.name, "kind": "slab", "story": s.story, "sec": f"{s.thickness:.0f} mm",
                        "size": f"{s.thickness:.0f} thick", "fc": b.materials[s.material].fc, "mat": s.material,
                        "area": areas[s.name] / 1e6, "one_way": int(s.one_way), "i": [*np.mean(s.outline, axis=0).tolist(), z],
                        "j": [*np.mean(s.outline, axis=0).tolist(), z],
                        "loads": [[p, b.patterns[p].kind, 1e3 * q] for p, q in s.loads.items() if q]})
    return out, solids


def member_loads(analysis) -> dict[str, dict]:
    """Loads put on each beam (kN), and what it takes from which slab."""
    b, out = analysis.building, defaultdict(lambda: {"line": [], "slab": []})
    for q in b.line_loads:
        end = b.frames[q.frame].length if q.b is None else q.b
        out[q.frame]["line"].append([q.pattern, q.direction, q.wa, q.wb, q.a, end])
    for slab, strips in analysis.loads.strips.items():
        share = defaultdict(float)
        for support, a, e, t1, t2 in strips:
            if isinstance(support, str):
                share[support.removeprefix("wall:")] += (t1 + t2) / 2 * (e - a) / 1e6
        s = b.slabs[slab]
        for support, area in share.items():
            if area > 1e-4:
                out[support]["slab"].append([slab, round(area, 3), {p: round(1e3 * v * area, 2) for p, v in s.loads.items() if v}])
    return dict(out)


# ---- results, as arrays ----
def _pack(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.round(values / np.where(scale > 0, scale, 1.0) * FULL).astype("<i2")


def _steps(analysis) -> list[tuple[str, str, list]]:
    """(name, kind, cases) of every load case. A stepped case with one step counts as static."""
    found = defaultdict(list)
    for c in analysis.cases:
        found[c.name].append(c)
    return [(n, "spectrum" if cs[0].kind == "LinRespSpec" else "steps" if len(cs) > 1 else "static", cs)
            for n, cs in found.items()]


def forces(analysis, items_) -> tuple[list[dict], dict[str, np.ndarray], list[list[int]]]:
    """The cases; ``F`` (rows, stations, 6) as int16 of each member's largest value; the stations of each item."""
    a, mesh = analysis, analysis.mesh
    first = np.searchsorted(a.station_index, np.arange(len(mesh.elements) + 1))
    order, x, spans = [], [], []
    piers = {(c.pier, c.story, c.location): k for k, c in enumerate(a.piers)}
    walls = []                                               # (place in the arrays, bottom cut, top cut)
    for it in items_:
        start = len(x)
        if it["kind"] in FRAMES:
            for k in mesh.pieces[it["name"]]:
                rows = range(first[k], first[k + 1])
                order += rows
                x += (mesh.elements[k].start + a.station_x[first[k]:first[k + 1]]).tolist()
        elif it["kind"] == "wall" and (it["pier"], it["story"], "Top") in piers:
            walls.append((start, piers[it["pier"], it["story"], "Bottom"], piers[it["pier"], it["story"], "Top"]))
            order += [0, 0]
            x += [0.0, it["L"]]
        spans.append([start, len(x) - start])
    order = np.array(order, int)
    cases, rows = [], []

    def take(case) -> np.ndarray:
        f = case.F[order].copy() if len(order) else np.zeros((0, 6))
        for at, low, high in walls:
            f[at], f[at + 1] = case.W[low], case.W[high]
        return f

    kinds = {n: p.kind for n, p in a.building.patterns.items()}
    for name, kind, cs in _steps(a):
        values = [take(c) for c in cs]
        parts = [np.max(values, axis=0), np.min(values, axis=0)] if kind == "steps" else values
        cases.append({"name": name, "kind": kind, "rows": [len(rows) + k for k in range(len(parts))],
                      "steps": len(cs), "live": int(kinds.get(name) == "Reducible Live"), "type": kinds.get(name, "")})
        rows += parts
    F = np.array(rows)
    scale = np.zeros((len(items_), 6), "<f4")
    owner = np.repeat(np.arange(len(items_)), [n for _, n in spans])
    np.maximum.at(scale, owner, np.abs(F).max(axis=0))
    blobs = {"F": _pack(F, scale[owner]), "Fs": scale, "x": np.array(x, "<f4")}
    return cases, blobs, spans


def shapes(analysis, items_, cases: list[dict], modes: int = 6) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Deflected members: static cases (the first step of a stepped one) in mm, then the mode shapes."""
    a, mesh = analysis, analysis.mesh
    wanted = [(cs[0].U, cs[0].F, {"name": name, "kind": "case", "step": cs[0].step or 0})
              for name, kind, cs in _steps(a) if kind != "spectrum"]
    if a.modes is not None:
        share = a.modes.mass_ratio
        for m in range(min(modes, len(a.modes.periods))):
            wanted.append((a.modes.shapes[m], None, {
                "name": f"Mode {m + 1}", "kind": "mode", "T": float(a.modes.periods[m]), "mass": [round(100 * float(v), 1) for v in share[m]]}))
    frames = [it for it in items_ if it["kind"] in FRAMES]
    walls = [it for it in items_ if it["kind"] == "wall"]
    out, stack = [], []
    for U, F, about in wanted:
        _, moved = results.curves(a, U, F)
        points = np.zeros((len(frames) + len(walls), CURVE, 3))
        for q, it in enumerate(frames):
            ks = mesh.pieces[it["name"]]
            x = np.concatenate([mesh.elements[k].start + np.linspace(0, mesh.elements[k].L, moved.shape[1]) for k in ks])
            d = moved[ks].reshape(-1, 3)
            at = np.linspace(0, it["L"], CURVE)
            points[q] = np.column_stack([np.interp(at, x, d[:, c]) for c in range(3)])
        for q, it in enumerate(walls, len(frames)):          # four corners: a and b at the bottom, a and b at the top
            grid = mesh.wall_grid[it["name"]]
            points[q, :4] = U[[grid[0, 0], grid[0, -1], grid[-1, 0], grid[-1, -1]], :3]
        size = max(np.abs(points).max(initial=0.0), 1e-30)
        about["max"] = float(np.linalg.norm(points, axis=2).max(initial=0.0)) if about["kind"] == "case" else 1.0
        about["scale"] = float(size) if about["kind"] == "case" else float(size / max(np.linalg.norm(points, axis=2).max(), 1e-30))
        out.append(about)
        stack.append(_pack(points, np.array(size)))
    return out, {"D": np.array(stack, "<i2")}


# ---- design ----
@contextmanager
def _no_wall_figures():
    """The page draws the P-M curves of the walls itself."""
    from design.concrete import wall_report

    before, wall_report._pm_figure = wall_report._pm_figure, lambda *_: None
    try:
        yield
    finally:
        wall_report._pm_figure = before


def _bare(table: pd.DataFrame) -> pd.DataFrame:
    """The same table without ``attrs``: pandas copies those with every row picked, which took nine tenths of the time."""
    out = table.copy(deep=False)
    out.attrs = {}
    return out


def beam_design(design, options, sections) -> dict[str, dict]:
    from design.concrete.beams.calculations import _beam_calc_member

    out = {}
    if design.beams is None or not len(design.beams):
        return out
    summary = facts.beams(design, options.smrf).set_index("Beam")
    beams = _bare(design.beams)
    for name, rows in beams.groupby(beams["UniqueName"].astype(str), sort=False):
        top, bottom = rows[rows["Face"] == "TOP"], rows[rows["Face"] == "BOTTOM"]
        if top.empty or bottom.empty or name not in summary.index:
            continue
        top, bottom, s = top.iloc[0], bottom.iloc[0], summary.loc[name]
        # layers from the face inwards: sdt numbers them from the top of the beam down, for both faces
        layers = {z: [[_count(r.get(f"n_{z}_L{k}")) for k in order] for r, order in ((top, (1, 2, 3)), (bottom, (3, 2, 1)))]
                  for z in ("left", "mid", "right")}
        drawn = {z: sections.add(beam_section(*(float(top[k]) for k in ("Width", "Depth", "cc", "dm", "ds")), _num(top.get("dw")),
                                              _count(top["Stirrup_Legs"]), _count(top.get("n_side_per_face_gov")), *layers[z])) for z in layers}
        out[name] = {
            "tables": _sheets_of(_beam_calc_member(top, bottom, options.smrf)), "status": s["Status"], "ok": int(bool(s["Passes"])),
            "role": s["Type"],
            "checks": [["Flexure", _num(s["Flexure D/C"])], ["Shear", _num(s["Shear D/C"])], ["Deflection", _num(s["Deflection ratio"])]],
            "beam": {"bars": layers, "drawn": drawn, "dm": _num(top["dm"]), "ds": _num(top["ds"]), "dw": _num(top.get("dw")), "cc": _num(top["cc"]),
                     "side": _count(top.get("n_side_per_face_gov")), "legs": _num(top["Stirrup_Legs"]),
                     "s": [_num(top["Spacing_2H"]), _num(top["Spacing_Mid"])], "ln": _num(top["ClearSpan_Ln"]),
                     "sw": [_num(top.get("SupportWidth_I")), _num(top.get("SupportWidth_J"))]}}
    return out


def column_design(design, options, sections, inner_ties="hoops") -> tuple[dict[str, dict], list, list[str]]:
    """Per column its sheet, bars and P-M demands; the interaction curves, one for all columns alike; the combinations."""
    from design.concrete.columns.calculations import _build_column_section, _column_calc_member, _decode_bar_layout
    from design.concrete.columns.interaction import demand_moments, plane_curves, surface_for

    out, curves, seen = {}, [], {}
    if design.columns is None or not len(design.columns):
        return out, curves, []
    summary = facts.columns(design).set_index("Column")
    table = _bare(design.columns)
    given, at_ground = design.columns.attrs.get("base_moments") or {}, set(design.columns.attrs.get("ground_floor_columns") or ())
    names = list(dict.fromkeys(table["Combo"].astype(str)))
    number_of = {n: k for k, n in enumerate(names)}
    bars_ = options.column_bars
    for name, rows in table.groupby(table["UniqueName"].astype(str), sort=False):
        s, r = summary.loc[name], rows.iloc[0]
        layout = _decode_bar_layout(r.get("Bar_Layout_Data")) or []
        section = pd.Series({"UniqueName": name, "Width": r.get("Width_mm"), "Depth": r.get("Depth_mm"), "Diameter": r.get("Diameter_mm"),
                             "f'c": r.get("f'c_MPa"), "fy": r.get("fy_MPa"), "fys": r.get("fyt_MPa"), "DesignCover": r.get("DesignCover")})
        curve = None
        try:
            surface = surface_for(*_build_column_section(section, int(r["Longitudinal_Bars"]), bars_["dmain"], bars_["dties"],
                                                         bars_["cover"], options.smrf, bundle_layout=layout), layout)
            if surface is not None:
                if id(surface) not in seen:
                    seen[id(surface)] = len(curves)
                    curves.append([[np.round(v, 1).tolist() for v in plane_curves(surface, 40)[p]] for p in ("XZ", "YZ")])
                curve = seen[id(surface)]
        except (ValueError, KeyError, TypeError):
            pass                                            # a layout without a surface: the sheet says why
        across, cover = _num(r.get("Diameter_mm")), _num(r.get("Cover_mm")) or bars_["cover"]
        sides = (across, across) if across else (float(r["Width_mm"]), float(r["Depth_mm"]))
        drawn = sections.add(column_section(layout, *sides, bars_["dmain"], bars_["dties"], cover, inner_ties, bool(across)))
        demand = pd.DataFrame({k: facts.numbers(rows[k]) for k in ("Pu_kN", "Mu2_kNm", "Mu3_kNm", "Flexure_Utilization")})
        points = sorted({(round(p, 1), *(round(m, 1) for m in demand_moments(m2, m3)), number_of[c], e, round(u, 3))
                         for (p, m2, m3, u), c, e in zip(demand.fillna(0.0).itertuples(index=False), rows["Combo"].astype(str), rows["End"])})
        out[name] = {
            "tables": _sheets_of(_column_calc_member(rows, given.get(name), name in at_ground)), "status": s["Status"], "ok": int(bool(s["Passes"])), "role": "Column",
            "checks": [["P-M", _num(s["P-M D/C"])], ["Shear", _num(s["Shear D/C"])], ["Joint shear", _num(s["Joint shear D/C"])]],
            "scwb": _num(s["Column / beam strength"]),
            "column": {"bars": sum(n for *_, n in layout), "drawn": drawn, "dm": bars_["dmain"], "ds": bars_["dties"],
                       "cc": cover, "legs": [_num(r.get("Transverse_Legs_X")), _num(r.get("Transverse_Legs_Y"))],
                       "s": _num(r.get("Transverse_Spacing_mm")), "type": str(r.get("Transverse_Type", ""))},
            "pm": {"curve": curve, "points": points}}
    return out, curves, names


def steel_member_design(design, b) -> dict[str, dict]:
    from osd.steel.sheet import member_tables

    s = getattr(design, "steel", None)
    out = {}
    for name, c in s.checks.items() if s is not None else ():
        out[name] = {"tables": [_table(t.title, t.header, [[_greek(v) for v in r] for r in t.rows], _greek(t.note)) for t in member_tables(s, name, b)],
                     "status": "OK" if c.passed else "; ".join(c.problems), "ok": int(c.passed), "steel": 1,
                     "role": f"Steel {b.frames[name].called}",
                     "checks": [[n, _num(min(r[0], 99.0))] for n, r in c.ratios.items()]}
        for t in out[name]["tables"]:
            t["h"] = [_greek(h) for h in t["h"]]
    return out


def _greek(text):
    return text.replace("phi ", "φ") if isinstance(text, str) else text


def wall_design(design, items_) -> dict[str, dict]:
    """Every wall panel with the sheet of the wall it is part of."""
    w = getattr(design, "wall_design", None)
    out = {}
    if w is None or not w.designs:
        return out
    from design.concrete.wall_report import member_report
    from design.concrete.walls import moments_about

    panels = defaultdict(list)
    for it in items_:
        if it["kind"] == "wall":
            panels[it["pier"], it["story"]].append(it["name"])
    with _no_wall_figures():
        for wall, special, legs, d in w.designs:
            sheet = member_report(wall, special, legs, d, w.inputs[wall.number], ".")
            pm = []
            for axis in (d.section.principal_angle(), d.section.principal_angle() + 90.0):
                curve = [(-p, m) for p, m in d.section.interaction(axis, 40)]
                branches = [sorted((q for q in curve if (q[1] >= 0) == side), key=lambda q: (q[0], -abs(q[1]))) for side in (True, False)]
                pm.append({"axis": round(axis % 180), "curve": np.round(branches[0] + branches[1][::-1], 1).tolist(),
                           "points": [[round(-f.p, 1), round(moments_about(axis, f.mx, f.my), 1), f.combo] for f in d.forces]})
            shear = max((facts.number(r[3]) / facts.number(r[8]) for r in _numeric(sheet.tables[0].rows) if facts.number(r[8])), default=float("nan"))
            entry = {"tables": _sheets_of(sheet), "status": "OK" if d.passed else "; ".join(d.problems) or "P-M ratio above 1.0",
                     "ok": int(d.passed), "role": f"Wall W{wall.number}, {'special' if special else 'ordinary'}",
                     "checks": [["P-M", _num(d.pm_ratio)], ["Shear", _num(shear)]], "wallpm": pm,
                     "wall": {"legs": [[round(v, 1) for v in (q.x1, q.y1, q.x2, q.y2, q.thickness)] for q in d.section.legs],
                              "bars": np.round(np.column_stack([d.section.bx, d.section.by]), 1).tolist(), "db": d.section.bar,
                              "text": [f"Vertical bars: {d.curtains} curtains of {d.section.bar:g} mm @ {d.vertical_spacing:g}"] + [
                                  f"Horizontal bars of {k}: {d.curtains} curtains of {w.inputs[wall.number].bar_h:g} mm @ {s:g}"
                                  for k, (_, s, _) in d.horizontal.items()] + [
                                  f"Boundary element of {q['length']:.0f} mm, {q['end']}" for q in d.boundary if q["needed"]]}}
            for leg in legs:
                for name in panels.get((leg.label, d.story), ()):
                    out[name] = entry
    return out


def _numeric(rows):
    return [[str(v).replace(",", "") for v in r] for r in rows]


def slab_design(design) -> dict[str, list[dict]]:
    """Slab object -> the panels it is part of."""
    t, out = facts.slabs(design), defaultdict(list)
    for row in t.to_dict("records") if len(t) else []:
        for name in str(row["Area objects"]).split():
            out[name].append({k: _cell(v) for k, v in row.items() if v != "N/A"})
    return dict(out)


def _story_chart(analysis) -> dict:
    if not (analysis.settings.seismic or analysis.settings.wind):
        return {}
    t = stories.story_table(analysis)
    return {"rows": [[r.Story, r.Elevation, r.Direction, r.Load, _num(r.Shear_kN), _num(r.Drift), _num(r.Displacement_mm), _num(r.Inelastic)]
                     for r in t.itertuples()], "limits": stories._limits(analysis)}


# ---- everything ----
def payload(analysis, design=None, options=None, irregularity=None, drift=None, title: str = "", holds=(), marks=(), notes=(),
            version: str = "", made: str = "", inner_ties: str = "hoops") -> tuple[dict, dict[str, np.ndarray]]:
    """The page's data: (what goes in as JSON, arrays)."""
    from osd.design.members import DesignOptions, connect, strength_combinations

    b, options = analysis.building, options or DesignOptions()
    things, solids = items(b)
    cases, blobs, spans = forces(analysis, things)
    curves, more = shapes(analysis, things, cases)
    blobs |= more
    points = np.concatenate([s.points for s in solids]) if solids else np.zeros((0, 3))
    centre = (points.min(axis=0) + points.max(axis=0)) / 2 if len(points) else np.zeros(3)
    first = np.cumsum([0] + [len(s.points) for s in solids])
    blobs["gp"] = ((points - centre) / 1e3).astype("<f4")                       # metres about the middle
    blobs["gt"] = np.concatenate([s.triangles + n for s, n in zip(solids, first)]).astype("<u4")
    blobs["ge"] = np.concatenate([s.edges + n for s, n in zip(solids, first)]).astype("<u4")
    blobs["gn"] = np.array([[len(s.points), len(s.triangles), len(s.edges)] for s in solids], "<u4")

    connector = connect(analysis, options)
    strength = set(strength_combinations(connector.combinations, options.seismic))
    combos = [{"name": c.name, "strength": int(c.name in strength), "f": connector.expand(c.name)}
              for c in connector.combinations if not c.envelope]
    for it, span in zip(things, spans):
        it["at"] = span
    loads = member_loads(analysis)
    for it in things:
        if it["name"] in loads and it["kind"] != "slab":
            it["on"] = loads[it["name"]]
    out = {"title": title or b.title, "version": version, "made": made, "centre": centre.tolist(), "base": b.base,
           "stories": [[s.name, s.elevation] for s in b.stories], "grids": b.grids, "items": things, "cases": cases, "combos": combos,
           "shapes": curves, "supports": [[*analysis.mesh.xyz[n], " ".join(d)] for n, d in analysis.mesh.supports.items()],
           "notes": list(notes), "marks": list(marks), "seismic_kinds": list(analysis.statics), "llr": {}, "design": {}, "slabs": {},
           "pm": [], "pmcombos": [], "chart": _story_chart(analysis), "pattern": options.pattern_factor}
    if design is not None:
        reduction = (design.tables or {}).get("LIVE LOAD REDUCTION")
        if options.reduce_live and reduction is not None and len(reduction):
            out["llr"] = {str(n): round(float(f), 4) for n, f in zip(reduction["UniqueName"], reduction["Factor on reducible live"]) if f != 1}
        sections = Sections()
        columns, out["pm"], out["pmcombos"] = column_design(design, options, sections, inner_ties)
        # a name can be used twice (a slab and a beam): the design tables are of frames and walls only
        out["design"] = {**beam_design(design, options, sections), **columns, **wall_design(design, things), **steel_member_design(design, b)}
        out["sections"] = sections.all
        for name, r in results.ratios(design).items():
            if name in out["design"]:
                out["design"][name]["use"] = [_num(r.value), r.check, int(r.failed)]
        out["slabs"] = slab_design(design)
    sheets = tables.sheets(analysis, design, irregularity, drift, options.smrf, holds)
    out["sheets"] = {n: {"h": [str(c) for c in t.columns], "r": [[_cell(v) for v in r] for r in t.itertuples(index=False)]}
                     for n, t in sheets.items()}
    return out, blobs
