"""Scenes to files: PNG through VTK without a window, HTML through plotly."""
from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np

from osd.viz import style
from osd.viz.scene import Scene

PIXELS = (2000, 1400)
VIEW = (-1.0, -1.35, 0.75)            # from where the building is seen: front left, above


def _cells(rows: np.ndarray) -> np.ndarray:
    return np.column_stack([np.full(len(rows), rows.shape[1]), rows]).ravel()


def _picture(scene: Scene, view):
    """The bare 3D picture and the place of any world point on it, in pixels from the top left."""
    import pyvista as pv
    from matplotlib.colors import LinearSegmentedColormap

    pl = pv.Plotter(off_screen=True, window_size=PIXELS, lighting="light kit")
    pl.set_background(style.SURFACE)
    pl.enable_anti_aliasing("ssaa")
    pl.enable_parallel_projection()
    blues = LinearSegmentedColormap.from_list("blues", style.LINES)
    for m in scene.meshes:
        poly = pv.PolyData(m.points, _cells(m.triangles))
        flat = not len(m.edges)
        pl.add_mesh(poly, color=m.colour, opacity=m.opacity, lighting=not flat, ambient=0.35, diffuse=0.75)
        if len(m.edges):
            pl.add_mesh(pv.PolyData(m.points, lines=_cells(m.edges)), color="#4a4a4a", line_width=0.8,
                        opacity=0.35 if m.opacity < 1 else 0.8)
    for s in scene.lines:
        n, k, _ = s.points.shape
        poly = pv.PolyData(s.points.reshape(-1, 3), lines=_cells(np.arange(n * k).reshape(n, k)))
        if s.values is None:
            pl.add_mesh(poly, color=s.colour, line_width=1.5 * s.width)
        else:
            poly["value"] = s.values.ravel()
            pl.add_mesh(poly, scalars="value", cmap=blues, clim=[0, scene.scale[1]], line_width=1.5 * s.width,
                        show_scalar_bar=False)
    pl.view_vector(view, viewup=(0, 0, 1))
    pl.reset_camera()
    points = np.concatenate([m.points for m in scene.meshes] + [s.points.reshape(-1, 3) for s in scene.lines])
    _fit(pl.camera, points)
    image = pl.screenshot(return_img=True)
    renderer = pl.renderer

    def place(p):
        renderer.SetWorldPoint(*[float(c) for c in p], 1.0)
        renderer.WorldToDisplay()
        x, y, _ = renderer.GetDisplayPoint()
        return x * image.shape[1] / PIXELS[0], (PIXELS[1] - y) * image.shape[0] / PIXELS[1]

    low, high = points.min(axis=0), points.max(axis=0)
    levels = []
    for name, z in scene.levels:
        corners = [place((x, y, z)) for x in (low[0], high[0]) for y in (low[1], high[1])]
        levels.append((name, *min(corners)))
    marks = [(text, *place(p)) for text, p in scene.marks]
    axes = [np.subtract(place(low + v), place(low)) for v in np.eye(3) * np.ptp(points, axis=0).max()]
    pl.close()
    return image, levels, marks, axes


def _fit(camera, points) -> None:
    """The whole model, as large as the picture allows."""
    look = np.subtract(camera.focal_point, camera.position)
    look /= np.linalg.norm(look)
    right = np.cross(look, camera.up)
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    u, v = points @ right, points @ up
    middle = np.array([(u.max() + u.min()) / 2, (v.max() + v.min()) / 2])
    centre = np.array(camera.focal_point)
    move = right * (middle[0] - centre @ right) + up * (middle[1] - centre @ up)
    camera.focal_point, camera.position = centre + move, np.array(camera.position) + move
    camera.parallel_scale = 0.52 * max(np.ptp(v), np.ptp(u) * PIXELS[1] / PIXELS[0])


def _crop(image):
    used = np.any(image[:, :, :3] < 250, axis=2)
    rows, cols = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0))
    if not len(rows):
        return 0, image.shape[0], 0, image.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def save_png(scene: Scene, path, view=VIEW, width: float = 10.0) -> Path:
    from PIL import Image

    image, levels, marks, axes = _picture(scene, view)
    top, bottom, left, right = _crop(image)
    side, key = 0.95, 2.45                                       # inches: story names left, legend right
    if any(len(t) > 26 for t, *_ in scene.legend):
        key = 3.1
    head = 0.75
    room = width - side - key
    aspect = (bottom - top) / (right - left)
    w = min(room, 7.5 / aspect)                                  # a tall building sets its own width
    h = w * aspect
    page = max(h, 3.2) + head + 0.15
    fig = style.figure(width, page, scene.title, scene.subtitle)
    dots = (round(w * fig.dpi), round(h * fig.dpi))              # resized once here: matplotlib is slow at it
    small = np.asarray(Image.fromarray(image[top:bottom, left:right, :3]).resize(dots, Image.LANCZOS))
    ax = fig.add_axes((side / width, 1 - (head + h) / page, w / width, h / page))
    ax.imshow(small, interpolation="nearest", extent=(0, right - left, bottom - top, 0))
    ax.set_axis_off()
    per_inch = (right - left) / w
    last = None
    for name, x, y in sorted(levels, key=lambda t: -t[2]):
        if last is not None and last - y < 0.15 * per_inch:       # no room for this name
            continue
        last = y
        ax.text(x - left - 0.12 * per_inch, y - top, name, ha="right", va="center", size=8.5, color=style.MUTED,
                clip_on=False)
    taken = []
    for text, x, y in marks:
        ty, at = y - top, x
        x = max(x, left + 0.75 * per_inch)                        # clear of the story names
        while any(abs(ty - q) < 0.17 * per_inch and abs(x - p) < 1.3 * per_inch for p, q in taken):
            ty -= 0.18 * per_inch
        taken.append((x, ty))
        ax.annotate(text, (at - left, y - top), (x - left, ty - 0.16 * per_inch), ha="center", va="bottom", size=8,
                    color=style.INK, arrowprops={"arrowstyle": "-", "color": style.INK, "lw": 0.6, "shrinkA": 0,
                                                 "shrinkB": 0},
                    bbox={"boxstyle": "round,pad=0.15", "fc": "#ffffffd8", "ec": "none"}, clip_on=False)
    x0 = 1 - (key - 0.15) / width
    if scene.legend:
        style.key(fig, scene.legend, loc="upper left", bbox_to_anchor=(x0, fig.top))
    if scene.scale:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LinearSegmentedColormap, Normalize

        bar = fig.add_axes((x0 + 0.1 / width, 0.32, 0.16 / width, 0.36))
        scale = fig.colorbar(ScalarMappable(Normalize(0, scene.scale[1]), LinearSegmentedColormap.from_list(
            "blues", style.LINES)), cax=bar)
        scale.outline.set_visible(False)
        bar.tick_params(length=0, labelsize=8.5, colors=style.MUTED)
        fig.text(x0 + 0.1 / width, 0.70, scene.scale[0], size=8.5, color=style.INK)
    _tripod(fig, axes, x0 + 0.55 / width, 0.55 / fig.get_figheight())
    return style.save(fig, path)


def _tripod(fig, axes, x, y) -> None:
    w, h = fig.get_size_inches()
    longest = max(np.linalg.norm(v) for v in axes)
    for v, name in zip(axes, "XYZ"):
        dx, dy = 0.38 * v[0] / longest, -0.38 * v[1] / longest
        fig.add_artist(_arrow(fig, (x, y), (x + dx / w, y + dy / h)))
        n = max(np.hypot(dx, dy), 1e-6)
        fig.text(x + (dx + 0.09 * dx / n) / w, y + (dy + 0.09 * dy / n) / h, name, size=8, color=style.MUTED,
                 ha="center", va="center")


def _arrow(fig, a, b):
    from matplotlib.patches import FancyArrowPatch

    return FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=1.1,
                           color=style.MUTED, shrinkA=0, shrinkB=0)


# ---- interactive ----
def _traces(scene: Scene, visible: bool):
    import plotly.graph_objects as go

    out = []
    for m in scene.meshes:
        p = np.round(m.points / 1000.0, 3).astype("float32")
        t = m.triangles.astype("int32")
        out.append(go.Mesh3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], i=t[:, 0], j=t[:, 1], k=t[:, 2], color=m.colour,
                             opacity=m.opacity, flatshading=True, name=m.label, showlegend=True, visible=visible,
                             text=[m.names[o] for o in m.owner], hoverinfo="text",
                             lighting={"ambient": 0.6, "diffuse": 0.6, "specular": 0.05}))
        if len(m.edges):
            q = np.full((3 * len(m.edges), 3), np.nan, "float32")
            q[0::3], q[1::3] = p[m.edges[:, 0]], p[m.edges[:, 1]]
            out.append(go.Scatter3d(x=q[:, 0], y=q[:, 1], z=q[:, 2], mode="lines", hoverinfo="skip", showlegend=False,
                                    line={"color": "rgba(60,60,60,0.45)", "width": 1}, visible=visible))
    for s in scene.lines:
        n, k, _ = s.points.shape
        gap = np.full((n, 1, 3), np.nan)
        q = np.round(np.concatenate([s.points, gap], axis=1).reshape(-1, 3) / 1000.0, 3).astype("float32")
        line = {"color": s.colour, "width": 2 * s.width}
        if s.values is not None:
            v = np.concatenate([s.values, s.values[:, -1:]], axis=1).ravel().astype("float32")
            line = {"color": v, "cmin": 0, "cmax": scene.scale[1], "width": 2 * s.width,
                    "colorscale": [[c / (len(style.LINES) - 1), h] for c, h in enumerate(style.LINES)],
                    "colorbar": {"title": {"text": scene.scale[0], "side": "top"}, "thickness": 12, "len": 0.5,
                                 "outlinewidth": 0, "x": 1.0}}
        text = [t for t in s.names for _ in range(k + 1)] if s.names else None
        out.append(go.Scatter3d(x=q[:, 0], y=q[:, 1], z=q[:, 2], mode="lines", line=line, name=s.label, text=text,
                                hoverinfo="text" if text else "skip", showlegend=s.values is None, visible=visible))
    return out


def save_html(scenes, path, title: str = "") -> Path:
    """One file with every scene in a list; it needs no other file and no internet."""
    import plotly.graph_objects as go

    scenes = [scenes] if isinstance(scenes, Scene) else list(scenes)
    traces, owner = [], []
    for k, s in enumerate(scenes):
        new = _traces(s, k == 0)
        traces += new
        owner += [k] * len(new)

    def heading(s):
        return f"<b>{s.title}</b><br><span style='font-size:12px;color:{style.MUTED}'>{s.subtitle}</span>"

    buttons = [{"label": s.title, "method": "update",
                "args": [{"visible": [o == k for o in owner]}, {"title.text": heading(s)}]}
               for k, s in enumerate(scenes)]
    size = np.ptp(np.concatenate([m.points for m in scenes[0].meshes] +
                                 [x.points.reshape(-1, 3) for x in scenes[0].lines]), axis=0)
    fig = go.Figure(traces)
    axis = {"showbackground": False, "gridcolor": style.GRID, "zeroline": False, "color": style.MUTED}
    fig.update_layout(
        title={"text": heading(scenes[0]), "x": 0.01, "font": {"size": 17, "color": style.INK}},
        font={"family": "Segoe UI, Arial, sans-serif", "color": style.INK}, paper_bgcolor=style.SURFACE,
        margin={"l": 0, "r": 0, "t": 80, "b": 0}, hoverlabel={"bgcolor": "#ffffff", "font": {"color": style.INK}},
        scene={"aspectmode": "data", "xaxis": {**axis, "title": "X, m"}, "yaxis": {**axis, "title": "Y, m"},
               "zaxis": {**axis, "title": "Z, m"},
               "camera": {"eye": {"x": -1.1, "y": -1.5, "z": 0.8 if size[2] < max(size[:2]) else 0.4},
                          "projection": {"type": "orthographic"}}},
        legend={"x": 0.01, "y": 0.9, "bgcolor": "rgba(255,255,255,0.7)", "itemsizing": "constant"},
        updatemenus=[{"buttons": buttons, "x": 0.99, "xanchor": "right", "y": 1.0, "yanchor": "bottom",
                      "bgcolor": "#ffffff", "bordercolor": style.GRID}] if len(scenes) > 1 else [])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs=True, full_html=True, default_height="100vh", config={"displaylogo": False, "responsive": True})
    text = Path(path).read_text("utf-8")
    head = f"<head><title>{escape(title or scenes[0].title)}</title><style>body {{ margin: 0; overflow: hidden }}</style>"
    Path(path).write_text(text.replace("<head>", head, 1), "utf-8")
    return Path(path)
