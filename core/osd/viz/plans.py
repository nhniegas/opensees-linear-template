"""Floor plans and frame elevations: force diagrams and design ratios, to scale, with values."""
from __future__ import annotations

import math
import textwrap

import numpy as np

from osd.model.curve import tangents
from osd.viz import geometry, results, style
from osd.viz.scene import band

REACH = 0.42         # inches on the page of the largest value of a diagram
NEAR = 50.0          # mm: a member this close to a grid line is on it


def _sheet(low, high, spans, title, subtitle, side=2.6, margin=0.0):
    """A figure on which a usual span is long enough for its value, within what a page can hold.
    ``margin``: inches kept free around the structure for its diagrams."""
    size = np.maximum(np.subtract(high, low), 1000.0)
    typical = float(np.percentile(spans, 35)) if len(spans) else size.max() / 5
    inch = min(max(0.95 / typical, 6.0 / size[0]), 20.0 / size[0], 16.0 / size[1])     # inches per mm
    low, high = np.subtract(low, margin / inch), np.add(high, margin / inch)
    w, h = (high - low) * inch
    left, bottom = 0.75, 0.5
    W = max(w + left + side, 5.5)
    subtitle = "\n".join(textwrap.wrap(subtitle, int((W - 0.4) / 0.073)))
    head = 0.95 + 0.19 * subtitle.count("\n")
    H = max(h + bottom + head, 2.8)
    fig = style.figure(W, H, title, subtitle)
    ax = fig.add_axes((left / W, bottom / H, w / W, h / H))
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.legend_at = ((left + w + 0.2) / W, fig.top)
    fig.inch = inch
    return fig, ax, low, high


def _grids(ax, b, low, high, show=("x", "y")) -> None:
    """Grid lines with their names: x grids at the bottom, y grids at the left."""
    for axis in show:
        k = "xy".index(axis)
        last = -math.inf
        for name, v in sorted(b.grids[axis].items(), key=lambda g: g[1]):
            if not low[k] <= v <= high[k]:
                continue
            draw = ax.axvline if axis == "x" else ax.axhline
            draw(v, color=style.GRID, lw=0.8, zorder=0)
            if v - last < 0.22 / ax.figure.inch:
                continue
            last = v
            at = (v, low[1]) if axis == "x" else (low[0], v)
            ax.annotate(name, at, (0, -13) if axis == "x" else (-15, 0), textcoords="offset points", ha="center",
                        va="center", size=8.5, color=style.MUTED, annotation_clip=False,
                        bbox={"boxstyle": "circle,pad=0.3", "fc": "#ffffff", "ec": "#bdbdbd", "lw": 0.8})


class Labels:
    """Numbers beside the members. The largest go first; one that finds no free place is left out."""

    def __init__(self, ax):
        self.ax, self.items, self.boxes = ax, [], []

    def add(self, rank, text, at, angle=0.0, offset=(0.0, 0.0), along=(0.0, 0.0), **style_of) -> None:
        """``offset`` (points) may be turned to the other side of the member; ``along`` stays."""
        self.items.append((rank, text, at, angle, offset, along, style_of))

    def block(self, points) -> None:
        p = self.ax.transData.transform(np.asarray(points))
        self.boxes.append((p.min(axis=0), p.max(axis=0)))

    def place(self) -> int:
        """Draws them and returns how many were left out."""
        from matplotlib.patheffects import withStroke

        fig, left_out = self.ax.figure, 0
        dot = fig.dpi / 72
        for _, text, at, angle, offset, along, more in sorted(self.items, key=lambda t: -t[0]):
            size = more.get("size", 7.5)
            w, h = (0.6 * size * len(text) + 1) * dot, 1.12 * size * dot
            a = math.radians(angle)
            box = np.array([abs(w * math.cos(a)) + abs(h * math.sin(a)), abs(w * math.sin(a)) + abs(h * math.cos(a))]) / 2
            here = self.ax.transData.transform(at)
            for sign in (1, -1):
                c = here + (np.array(offset) * sign + along) * dot
                low, high = c - box, c + box
                if all((high <= p).any() or (low >= q).any() for p, q in self.boxes):
                    break
            else:
                left_out += 1
                continue
            self.boxes.append((low, high))
            self.ax.annotate(text, at, tuple(np.array(offset) * sign + along), textcoords="offset points", rotation=angle,
                             ha="center", va="center", rotation_mode="anchor", annotation_clip=False, zorder=9,
                             path_effects=[withStroke(linewidth=2, foreground="#ffffffcc")],
                             **{"size": size, "color": style.INK, **more})
        return left_out


def _upright(d) -> tuple[np.ndarray, float]:
    """The direction of a line so that text along it reads from the left or the bottom, and its angle."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    if d[0] < -1e-6 or (abs(d[0]) <= 1e-6 and d[1] < 0):
        d = -d
    return d, math.degrees(math.atan2(d[1], d[0]))


def _polygon(ax, ring, colour, z=2, **more):
    from matplotlib.patches import Polygon

    ax.add_patch(Polygon(ring, closed=True, facecolor=colour, zorder=z, **{"edgecolor": "none", **more}))


def _outline(ax, b, story) -> None:
    """The slabs of a floor as a light ground, and its walls."""
    import shapely

    shapes = [geometry.slab_shape(b, s) for s in b.slabs.values() if s.story == story and not s.opening]
    for part in shapely.get_parts(shapely.union_all(shapes)) if shapes else []:
        if part.geom_type == "Polygon":
            _polygon(ax, np.array(part.exterior.coords), "#f6f6f6", 0)
            for hole in part.interiors:
                _polygon(ax, np.array(hole.coords), "#ffffff", 0)
    for w in b.walls.values():
        if w.story == story:
            _polygon(ax, geometry.wall(w).points[:4, :2], "#8c8c8c", 3)


def _floor(b, story):
    beams = [f for f in b.frames.values() if f.story == story and f.kind == "beam" and f.part != "bottom"]      # of a truss the top chord
    columns = [f for f in b.frames.values() if f.story == story and f.kind == "column"]
    if not beams and not columns:
        raise ValueError(f"No members at {story!r}. Stories: {', '.join(s.name for s in b.stories)}")
    points = np.array([p[:2] for f in beams + columns for p in f.points] +
                      [p for w in b.walls.values() if w.story == story for p in (w.a, w.b)])
    pad = max(900.0, 0.06 * np.ptp(points, axis=0).max())
    return beams, columns, points.min(axis=0) - pad, points.max(axis=0) + pad


def ratio_plan(b, ratios: dict, story: str, path):
    """Design ratios of the beams of a floor and of the columns under it."""
    beams, columns, low, high = _floor(b, story)
    own = {f.name: ratios.get(f.name) for f in beams + columns}
    bad = [n for n, r in own.items() if r and (r.failed or r.value > 1)]
    subtitle = f"Beams of {story}: use of the section's limits, not of its bars. Columns below: demand over capacity. " + (
        f"{len(bad)} of {len(own)} fail (F)" if bad else "All pass")
    fig, ax, low, high = _sheet(low, high, [f.length for f in beams], f"Design ratios, {story}", subtitle, 2.6)
    _outline(ax, b, story)
    _grids(ax, b, low, high)
    labels = Labels(ax)
    used = set()
    for f in columns:
        ring = geometry.plan_ring(b, f)
        r = own[f.name]
        used.add(band(r))
        _polygon(ax, ring, _colour(r), 4, edgecolor="#ffffff", lw=1)
        labels.block(ring)
        if r and np.isfinite(r.value):
            half = np.ptp(ring, axis=0) / 2 * fig.inch * 72
            labels.add(10 + r.value, _value(r), ring.mean(axis=0), 0, (half[0] + 12, half[1] + 6),
                       weight="bold" if r.failed else "normal", size=8)
    for f in beams:
        r = own[f.name]
        used.add(band(r))
        _polygon(ax, geometry.plan_ring(b, f), _colour(r), 2)
        if r and np.isfinite(r.value):
            middle, way = f.at(f.length / 2)
            d, angle = _upright(way[:2])
            half = b.sections[f.section].width / 2 * fig.inch * 72 + 6
            labels.add(r.value, _value(r), np.array(middle[:2]), angle, (-d[1] * half, d[0] * half),
                       weight="bold" if r.failed else "normal")
    left_out = labels.place()
    entries = [(label, colour, "area") for k, (_, colour, label) in enumerate(style.BANDS) if k in used]
    if len(style.BANDS) in used:
        entries.append(("not designed", style.NOT_DESIGNED, "area"))
    style.key(fig, entries, loc="upper left", bbox_to_anchor=fig.legend_at)
    _note(fig, left_out)
    return style.save(fig, path)


def _colour(ratio) -> str:
    k = band(ratio)
    return style.BANDS[k][1] if k < len(style.BANDS) else style.NOT_DESIGNED


def _value(r) -> str:
    return f"{r.value:.2f}" + (" F" if r.failed else "")


def _note(fig, left_out: int, more: str = "") -> None:
    text = more + (f"{left_out} values left out for room." if left_out else "")
    if text:
        fig.text(0.2 / fig.get_figwidth(), 0.08 / fig.get_figheight(), text, size=8, color=style.MUTED)


# ---- force diagrams ----
def _by_frame(analysis, high, low, column):
    """Per member: distances from joint I and the largest and smallest values there."""
    first = np.searchsorted(analysis.station_index, np.arange(len(analysis.mesh.elements) + 1))
    out = {}
    for name, pieces in analysis.mesh.pieces.items():
        rows = np.concatenate([np.arange(first[k], first[k + 1]) for k in pieces]).astype(int)
        start = np.array([analysis.mesh.elements[k].start for k in analysis.station_index[rows]])
        out[name] = start + analysis.station_x[rows], high[rows, column], low[rows, column]
    return out


def _along(f, flat, sides):
    """``place`` of ``_diagram`` for a member whose joints lie at ``flat`` on the page, with a side at each."""
    at = np.array([s for *_, s, _ in f.pieces] + [f.length])
    points, sides = np.array(flat, float), np.array(sides, float)

    def place(x):
        return tuple(np.column_stack([np.interp(x, at, v[:, c]) for c in (0, 1)]) for v in (points, sides))
    return place


def _diagram(ax, labels, place, x, high, low, scale, unit, top) -> None:
    """One diagram on a line of the page. ``place(x)``: the points of the line and the side of positive
    values there. Of an envelope the largest positive and the largest negative values are written."""
    line, sides = place(x)
    if max(np.abs(high).max(), np.abs(low).max()) < 0.003 * top:
        return
    both = not np.allclose(high, low)
    for v in (high, low) if both else (high,):
        for sign, colour in ((1, style.POSITIVE), (-1, style.NEGATIVE)):
            xs, vs = _with_zeros(x, v)
            part = np.where(sign * vs > 0, vs, 0.0)
            if not part.any():
                continue
            foot, side = place(xs)
            tip = foot + scale * part[:, None] * side
            _polygon(ax, np.concatenate([foot, tip[::-1]]), colour, 3, alpha=0.55)
        tip = line + scale * v[:, None] * sides
        ax.plot(*np.concatenate([line[:1], tip, line[-1:]]).T, color="#555555", lw=0.6, zorder=4)
    for v, at in ((high, int(np.argmax(high))), (low, int(np.argmin(low)))):
        value = v[at]
        if (value > 0) != (v is high) or abs(value) < 0.08 * top:
            continue
        inward = 11 * (float(x[at] < x[0] + 1) - float(x[at] > x[-1] - 1))
        if np.ptp(v) < 0.02 * abs(value):                        # about constant: in the middle
            at, inward = len(v) // 2, 0
        a, c = place(np.clip([x[at] - 1.0, x[at] + 1.0], x[0], x[-1]))[0]
        along = (c - a) / np.linalg.norm(c - a)
        labels.add(abs(value), f"{value / unit:,.0f}", line[at] + scale * v[at] * sides[at], _upright(along)[1],
                   tuple(sides[at] * np.sign(value) * 6), tuple(along * inward))


def _with_zeros(x, v):
    """The points of a diagram and those where it crosses zero."""
    k = np.flatnonzero(v[:-1] * v[1:] < 0)
    cross = x[k] + (x[k + 1] - x[k]) * v[k] / (v[k] - v[k + 1])
    xs = np.insert(x, k + 1, cross)
    return xs, np.insert(v, k + 1, 0.0)


def _forces_of(analysis, load, step, envelope):
    return envelope if envelope is not None else results.combined(analysis, load, "F", step)


def _legend(fig):
    style.key(fig, [("Positive", style.POSITIVE, "area"), ("Negative", style.NEGATIVE, "area")], loc="upper left",
              bbox_to_anchor=fig.legend_at)


def force_plan(analysis, load, force: str, story: str, path, step=None, envelope=None):
    """Diagram of ``force`` along the beams of a floor, laid flat on the plan. Positive moments
    (tension at the bottom) go below a beam, or to its right."""
    b = analysis.building
    beams, columns, low, high = _floor(b, story)
    column, unit, unit_name = results.FORCES[force]
    up, down = _forces_of(analysis, load, step, envelope)
    data = {n: v for n, v in _by_frame(analysis, up, down, column).items() if n in {f.name for f in beams}}
    top = max((max(np.abs(h).max(), np.abs(lo).max()) for _, h, lo in data.values() if len(h)), default=0.0)
    name = f"Envelope of {load}" if envelope is not None else results.label(load)
    fig, ax, low, high = _sheet(low, high, [f.length for f in beams], f"{force}, beams of {story}",
                     f"{name}, {unit_name}. Largest {top / unit:,.1f}. " + (
                         "Positive (bottom tension) is below or right of the beam."
                         if force[0] == "M" else "Positive is above or left of the beam."), 1.4, REACH)
    _outline(ax, b, story)
    _grids(ax, b, low, high)
    scale = REACH / fig.inch / top if top else 0.0
    labels = Labels(ax)
    for f in columns:
        ring = geometry.plan_ring(b, f)
        _polygon(ax, ring, "#8c8c8c", 2)
        labels.block(ring)
    for f in beams:
        chord = np.subtract(f.j, f.i)[:2]
        turn = 1.0 if np.dot(_upright(chord)[0], chord) > 0 else -1.0
        turn = -turn if force[0] == "M" else turn
        sides = [turn * np.array([-t[1], t[0]]) / np.linalg.norm(t[:2]) for t in tangents(f.points)]
        flat = [p[:2] for p in f.points]
        ax.plot(*np.array(flat).T, color=style.FRAME, lw=1.2, zorder=1)
        x, h, lo = data[f.name]
        if len(x) > 1:
            _diagram(ax, labels, _along(f, flat, sides), x, h, lo, scale, unit, top)
    left_out = labels.place()
    _legend(fig)
    _note(fig, left_out)
    return style.save(fig, path)


def on_line(b, grid: str | None = None, line=None):
    """Members and walls in the vertical plane of a grid (its name) or of two plan points:
    (origin, direction, frames, walls)."""
    if grid is not None:
        if grid in b.grids["x"]:
            a, d = np.array([b.grids["x"][grid], 0.0]), np.array([0.0, 1.0])
        elif grid in b.grids["y"]:
            a, d = np.array([0.0, b.grids["y"][grid]]), np.array([1.0, 0.0])
        else:
            raise ValueError(f"No grid {grid!r}. X grids: {', '.join(b.grids['x'])}; Y grids: {', '.join(b.grids['y'])}")
    else:
        a, c = np.array(line, float)
        d = (c - a) / np.linalg.norm(c - a)
    n = np.array([-d[1], d[0]])

    def there(*points):
        return all(abs((np.array(p[:2]) - a) @ n) <= NEAR for p in points)
    return a, d, [f for f in b.frames.values() if there(*f.points)], [w for w in b.walls.values() if there(w.a, w.b)]


def grid_lines(b, minimum: int = 4) -> list[str]:
    """The grids with enough members on them for an elevation, those with the most first."""
    count = {g: len(on_line(b, g)[2]) for axis in "xy" for g in b.grids[axis]}
    return sorted((g for g, n in count.items() if n >= minimum), key=lambda g: -count[g])


def force_elevation(analysis, load, force: str, path, grid: str | None = None, line=None, step=None, envelope=None):
    """Diagram of a force on one frame. ``force``: "M" or "V" for those in the plane of the frame
    whatever the turn of a column, or P V2 V3 T M2 M3."""
    b = analysis.building
    a, d, frames, walls = on_line(b, grid, line)
    if not frames:
        raise ValueError("No members on this line")
    up, down = _forces_of(analysis, load, step, envelope)

    def flat(p):
        return np.array([(np.array(p[:2]) - a) @ d, p[2]])
    drawn, skipped = [], 0
    for f in frames:
        turns = np.array(geometry.turned(f))
        e2, e3 = (np.column_stack([turns[:, k, :2] @ d, turns[:, k, 2]]) for k in (1, 2))    # at each joint
        in_2 = abs(np.linalg.norm(e2[0]) - 1) < 0.02                # local 2 lies in the plane of the page
        if force in ("M", "V"):
            if not in_2 and abs(np.linalg.norm(e3[0]) - 1) >= 0.02:
                skipped += 1                                     # a column turned off the plane
                continue
            pick = (("M3", -e2) if in_2 else ("M2", -e3)) if force == "M" else (("V2", e2) if in_2 else ("V3", e3))
        else:
            side = {"M3": -e2, "M2": -e3, "V3": e3}.get(force, e2)
            if np.linalg.norm(side[0]) < 0.5:
                side = np.array([[-t[2], t[:2] @ d] for t in tangents(f.points)])
            pick = force, side / np.linalg.norm(side, axis=1)[:, None]
        drawn.append((f, *pick))
    columns = {name: results.FORCES[name] for _, name, _ in drawn}
    data = {name: _by_frame(analysis, up, down, c[0]) for name, c in columns.items()}
    unit, unit_name = (1e6, "kN-m") if force[0] in "MT" else (1e3, "kN")
    top = max((max(np.abs(v).max() for v in data[name][f.name][1:]) for f, name, _ in drawn
               if len(data[name][f.name][0])), default=0.0)
    points = np.array([flat(p) for f in frames for p in f.points] + [flat((*p, z)) for w in walls for p in (w.a, w.b)
                                                                      for z in (w.z0, w.z1)])
    pad = np.array([max(700.0, 0.03 * np.ptp(points[:, 0])), 500.0])
    low, high = points.min(axis=0) - pad, points.max(axis=0) + pad
    name = f"Envelope of {load}" if envelope is not None else results.label(load)
    where = f"grid {grid}" if grid is not None else "the chosen line"
    words = {"M": "Moment in the plane of the frame", "V": "Shear in the plane of the frame",
             "P": "Axial force"}.get(force, force)
    fig, ax, low, high = _sheet(low, high, [f.length for f in frames], f"{words}, {where}",
                     f"{name}, {unit_name}. Largest {top / unit:,.1f}." + (
                         {"M": " Drawn on the tension side.", "P": " Negative is compression."}.get(force[0], "")), 1.4, REACH)
    for w in walls:
        p, q = flat((*w.a, w.z0)), flat((*w.b, w.z1))
        _polygon(ax, np.array([p, [q[0], p[1]], q, [p[0], q[1]]]), "#ececec", 0, edgecolor="#ffffff", lw=1)
    levels = [("Base", b.base)] + [(s.name, s.elevation) for s in b.stories]
    for text, z in levels:
        ax.annotate(text, (low[0], z), (-4, 0), textcoords="offset points", ha="right", va="center", size=8.5,
                    color=style.MUTED, annotation_clip=False)
        ax.axhline(z, color=style.GRID, lw=0.8, zorder=0)
    across = "x" if abs(d[0]) > 0.5 else "y"
    if grid is not None:
        for text, v in b.grids[across].items():
            if low[0] <= v <= high[0]:
                ax.annotate(text, (v, low[1]), (0, -10), textcoords="offset points", ha="center", va="center", size=8.5,
                            color=style.MUTED, annotation_clip=False,
                            bbox={"boxstyle": "circle,pad=0.3", "fc": "#ffffff", "ec": "#bdbdbd", "lw": 0.8})
    scale = REACH / fig.inch / top if top else 0.0
    labels = Labels(ax)
    for f in frames:
        ax.plot(*np.array([flat(p) for p in f.points]).T, color=style.FRAME, lw=1.4, zorder=1)
    for f, name, side in drawn:
        x, h, lo = data[name][f.name]
        if len(x) > 1:
            _diagram(ax, labels, _along(f, [flat(p) for p in f.points], side), x, h, lo, scale, unit, top)
    left_out = labels.place()
    _legend(fig)
    _note(fig, left_out, f"{skipped} columns turned off this plane are not drawn. " if skipped else "")
    return style.save(fig, path)
