"""The three-dimensional pictures: each function makes a ``Scene``, which ``save_png`` renders
without a window (for reports) and ``save_html`` puts in one interactive file."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from osd.viz import geometry, results, style


@dataclass
class Mesh3:
    label: str
    colour: str
    points: np.ndarray
    triangles: np.ndarray
    edges: np.ndarray
    names: list[str]                 # hover text of each solid
    owner: np.ndarray                # solid of each point
    opacity: float = 1.0


@dataclass
class Lines:
    """Polylines of equal length; ``values`` colours them by the scale of the scene."""

    label: str
    points: np.ndarray               # (lines, points, 3)
    colour: str = style.FRAME
    values: np.ndarray | None = None
    names: list[str] = field(default_factory=list)
    width: float = 1.5


@dataclass
class Scene:
    title: str
    subtitle: str = ""
    meshes: list[Mesh3] = field(default_factory=list)
    lines: list[Lines] = field(default_factory=list)
    legend: list[tuple[str, str, str]] = field(default_factory=list)      # label, colour, "area" or "line"
    scale: tuple[str, float] | None = None                                # name and top of the colour scale
    marks: list[tuple[str, np.ndarray]] = field(default_factory=list)     # a name at a point
    levels: list[tuple[str, float]] = field(default_factory=list)


def _levels(b) -> list[tuple[str, float]]:
    return [("Base", b.base)] + [(s.name, s.elevation) for s in b.stories]


def _mesh(label, colour, solids, text, opacity=1.0) -> Mesh3:
    offset = np.cumsum([0] + [len(s.points) for s in solids])
    return Mesh3(label, colour, np.concatenate([s.points for s in solids]),
                 np.concatenate([s.triangles + o for s, o in zip(solids, offset)]),
                 np.concatenate([s.edges + o for s, o in zip(solids, offset)]),
                 [text(s) for s in solids], np.repeat(np.arange(len(solids)), np.diff(offset)), opacity)


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def model_scene(b, by: str = "type", slabs: bool = True) -> Scene:
    """The members at their true sizes, coloured by ``"type"`` or by ``"section"``."""
    solids = geometry.solids(b, slabs)
    count = defaultdict(int)
    for s in solids:
        count[s.kind] += 1
    scene = Scene("Structural model" if by == "type" else "Member sizes", ", ".join(
        _count(count[k], k) for k in ("column", "beam", "brace", "wall", "slab") if count[k]), levels=_levels(b))
    story = {**{f.name: f.story for f in b.frames.values()}, **{w.name: w.story for w in b.walls.values()},
             **{s.name: s.story for s in b.slabs.values()}}

    def text(s):
        return f"{s.name}<br>{s.kind}, {s.group}<br>{story[s.name]}"

    for kind in ("slab", "column", "beam", "brace", "wall"):
        own = [s for s in solids if s.kind == kind]
        if not own:
            continue
        if by == "type" or kind == "slab":
            colour = style.KIND[kind]
            scene.meshes.append(_mesh(kind.capitalize() + "s", colour, own, text, 0.35 if kind == "slab" else 1.0))
            scene.legend.append((kind.capitalize() + "s", colour, "area"))
            continue
        groups = defaultdict(list)
        for s in own:
            groups[s.group].append(s)

        def size(g):
            return b.sections[g].area if g in b.sections else float(g.split()[0])
        order = sorted(groups, key=lambda g: (size(g), g))
        colours = style.shades(style.RAMP[kind], len(order))
        for g, colour in zip(order, colours):
            scene.meshes.append(_mesh(g, colour, groups[g], text))
        shown = range(len(order)) if len(order) <= 9 else np.unique(np.linspace(0, len(order) - 1, 9).astype(int))
        scene.legend += [(f"{kind.capitalize()} {order[k]} ({len(groups[order[k]])})", colours[k], "area")
                         for k in reversed(list(shown))]
        if len(order) > 9:
            scene.legend.append((f"and {len(order) - 9} {kind} sizes between", "#ffffff", "area"))
    scene.legend.sort(key=lambda entry: entry[0] == "Slabs")
    if by == "section":
        scene.subtitle += ". Darker = larger; the number of members is in brackets"
    return scene


def _wall_outlines(analysis, U, scale):
    """The meshed walls, undeformed and moved."""
    mesh, xyz = analysis.mesh, np.array(analysis.mesh.xyz)
    if not mesh.shells:
        return []
    ring = np.array([[*s.nodes, s.nodes[0]] for s in mesh.shells])
    size = np.linalg.norm(U[:, :3], axis=1)
    return [Lines("Undeformed", xyz[ring], width=1.0),
            Lines("Deflected", xyz[ring] + scale * U[ring, :3], values=size[ring], width=2.2,
                  names=[s.wall for s in mesh.shells])]


def deflected_scene(analysis, load, step: int | None = None, scale: float | None = None) -> Scene:
    """The deflected shape under a static case or a combination {case: factor}, in mm."""
    U, F = results.displacements(analysis, load, step)
    return _moved(analysis, U, F, scale, f"Deflected shape, {results.label(load)}" +
                  (f" (step {step})" if step else ""), "Displacement, mm", True)


def mode_scene(analysis, mode: int, scale: float | None = None) -> Scene:
    """A mode shape (``mode`` from 1) with its period and mass ratios."""
    m = analysis.modes
    if m is None or not 1 <= mode <= len(m.periods):
        raise ValueError(f"No mode {mode} in this analysis")
    ratio = 100 * m.mass_ratio[mode - 1]
    scene = _moved(analysis, m.shapes[mode - 1], None, scale, f"Mode {mode}, T = {m.periods[mode - 1]:.3f} s",
                   "Relative displacement", False)
    scene.subtitle = f"Mass taking part: X {ratio[0]:.1f} %, Y {ratio[1]:.1f} %, torsion {ratio[2]:.1f} %"
    return scene


def _moved(analysis, U, F, scale, title, name, real) -> Scene:
    line, moved = results.curves(analysis, U, F)
    if not real:                                         # a mode shape has no size of its own
        top = max(np.linalg.norm(moved, axis=-1).max(initial=0),
                  np.linalg.norm(U[:len(analysis.mesh.xyz), :3], axis=1).max(), 1e-30)
        U, moved = U / top, moved / top
    size = np.linalg.norm(moved, axis=-1)
    walls = np.linalg.norm(U[:len(analysis.mesh.xyz), :3], axis=1).max()
    scale = scale or results.auto_scale(analysis, np.concatenate([moved.reshape(-1, 3), U[:len(analysis.mesh.xyz), :3]]))
    scene = Scene(title, f"Largest displacement {size.max():.1f} mm, drawn {scale:g} times larger" if real else "",
                  levels=_levels(analysis.building), scale=(name, float(max(size.max(), walls))))
    names = [f"{e.frame}<br>{size[k].max():.2f} mm" if real else e.frame for k, e in enumerate(analysis.mesh.elements)]
    if len(line):
        scene.lines = [Lines("Undeformed", line[:, [0, -1]], width=1.0),
                       Lines("Deflected", line + scale * moved, values=size, names=names, width=3.0)]
    scene.lines += _wall_outlines(analysis, U[:len(analysis.mesh.xyz)], scale)
    scene.legend = [("Undeformed", style.FRAME, "line")]
    return scene


# ---- force diagrams ----
def ribbons(analysis, high: np.ndarray, low: np.ndarray, force: str, scale: float):
    """The diagram of every element: (element, base points, top points, values, positive).
    Moments are drawn on the tension side; the rest positive along local 2."""
    index, column = analysis.station_index, results.FORCES[force][0]
    xyz = np.array(analysis.mesh.xyz)
    first = np.searchsorted(index, np.arange(len(analysis.mesh.elements) + 1))
    for k, e in enumerate(analysis.mesh.elements):
        rows = slice(first[k], first[k + 1])
        x = analysis.station_x[rows]
        if len(x) < 2:
            continue
        axis = {"M3": -e.R[1], "M2": -e.R[2], "V3": e.R[2]}.get(force, e.R[1])
        base = xyz[e.ni] + x[:, None] * e.R[0]
        up, down = high[rows, column], low[rows, column]
        for v in [up] if np.array_equal(up, down) else [up, down]:
            yield k, base, base + scale * v[:, None] * axis, v


def _split_sign(base, tip, v):
    """The strip between a line and its diagram as triangles, one sign at a time."""
    out = {True: [], False: []}
    for a, b, p, q, m, n in zip(base[:-1], base[1:], tip[:-1], tip[1:], v[:-1], v[1:]):
        if m * n < 0:
            z = a + (b - a) * m / (m - n)
            out[m > 0].append([a, z, p])
            out[n > 0].append([z, b, q])
        elif m or n:
            out[m + n > 0] += [[a, b, p], [b, q, p]]
    return out


def force_scene(analysis, load, force: str, step: int | None = None, scale: float | None = None,
                envelope=None, kinds=("beam", "column", "brace")) -> Scene:
    """Diagram of ``force`` (P V2 V3 T M2 M3) on every member. ``envelope``: (high, low) arrays in
    place of a load, ``load`` then being its name. ``kinds``: also "truss", all the members of trusses. ``scale``: mm on the picture per N or N-mm."""
    if force not in results.FORCES:
        raise ValueError(f"{force!r} is not one of {', '.join(results.FORCES)}")
    column, unit, unit_name = results.FORCES[force]
    high, low = envelope or results.combined(analysis, load, "F", step)
    shown = {f.name: f.kind in kinds or bool(f.truss) and "truss" in kinds for f in analysis.building.frames.values()}
    wanted = np.array([shown[e.frame] for e in analysis.mesh.elements])
    used = wanted[analysis.station_index]
    top = float(max(np.abs(high[used, column]).max(initial=0), np.abs(low[used, column]).max(initial=0)))
    spans = [f.length for f in analysis.building.frames.values() if shown[f.name]]
    scale = scale or (0.3 * float(np.median(spans)) / top if top else 0.0)
    parts = {True: [], False: []}
    owners = {True: [], False: []}
    texts, biggest = [], []
    for k, base, tip, v in ribbons(analysis, high, low, force, scale):
        if not wanted[k]:
            continue
        e = analysis.mesh.elements[k]
        texts.append(f"{e.frame}<br>{force} from {v.min() / unit:,.1f} to {v.max() / unit:,.1f} {unit_name}")
        at = int(np.abs(v).argmax())
        biggest.append((abs(v[at]), e.frame, v[at] / unit, tip[at]))
        for sign, triangles in _split_sign(base, tip, v).items():
            parts[sign] += triangles
            owners[sign] += [len(texts) - 1] * (3 * len(triangles))
    what = envelope and "envelope of " + str(load) or results.label(load)
    scene = Scene(f"{force}, {what}", f"Largest {top / unit:,.1f} {unit_name}. " + (
        {"M": "Moments are drawn on the tension side.", "P": "Negative is compression."}.get(
            force[0], f"Positive along local axis {'3' if force == 'V3' else '2'}.")),
        levels=_levels(analysis.building))
    line, _ = results.curves(analysis, np.zeros((len(analysis.mesh.xyz), 6)), None, 2)
    scene.lines = [Lines("Members", line, width=1.2)]
    for sign, label, colour in ((True, "Positive", style.POSITIVE), (False, "Negative", style.NEGATIVE)):
        if parts[sign]:
            points = np.array(parts[sign]).reshape(-1, 3)
            scene.meshes.append(Mesh3(label, colour, points, np.arange(len(points)).reshape(-1, 3),
                                      np.empty((0, 2), int), texts, np.array(owners[sign]), 0.75))
            scene.legend.append((label, colour, "area"))
    seen = set()
    for _, name, value, p in sorted(biggest, key=lambda t: -t[0]):
        if name not in seen and len(seen) < 5 and value:
            seen.add(name)
            scene.marks.append((f"{name} {value:,.0f}", p))
    return scene


def ratio_scene(b, ratios: dict, marks: int = 12) -> Scene:
    """The design ratio of every member in bands; the worst that fail are named."""
    solids = [s for s in geometry.solids(b, slabs=False)]
    groups = defaultdict(list)
    for s in solids:
        groups[band(ratios.get(s.name))].append(s)

    def text(s):
        r = ratios.get(s.name)
        if r is None:
            return f"{s.name}<br>{s.group}<br>not designed"
        return f"{s.name}<br>{s.group}<br>{r.value:.2f} ({r.check})" + ("<br>FAILS: " + r.reason[:160] if r.failed else "")

    bad = [n for n, r in ratios.items() if r.failed or r.value > 1.0]
    scene = Scene("Design ratios", "Beams: use of the section's limits, not of its bars. Columns: demand over capacity. "
                  f"{len(ratios):,} members designed, " + (
        f"{len(bad)} over 1.00 or failing a check" if bad else "all pass"), levels=_levels(b))
    for k, (_, colour, label) in enumerate([*style.BANDS, (None, style.NOT_DESIGNED, "not designed")]):
        if groups[k]:
            # what is not designed is see-through: a wall would hide columns whose labels then look like its own
            scene.meshes.append(_mesh(label, colour, groups[k], text, 1.0 if k < len(style.BANDS) else 0.35))
            scene.legend.append((f"{label} ({len(groups[k])})", colour, "area"))
    middle = {s.name: s.points.mean(axis=0) for s in solids}
    worst = sorted((n for n in bad if n in middle), key=lambda n: -np.nan_to_num(ratios[n].value))[:marks]
    scene.marks = [(f"{n} {ratios[n].value:.2f}", middle[n]) for n in worst]
    return scene


def band(ratio) -> int:
    """The band of a ``Ratio``; the last one for a member that was not designed."""
    if ratio is None:
        return len(style.BANDS)
    if ratio.failed:
        return len(style.BANDS) - 1
    if not np.isfinite(ratio.value):
        return len(style.BANDS)
    return next(k for k, (top, *_) in enumerate(style.BANDS) if ratio.value <= top)
