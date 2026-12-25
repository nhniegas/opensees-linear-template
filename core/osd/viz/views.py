"""The standard set of pictures of an analysis, with a page that shows them all.

``write_views`` makes PNG files for the report, one interactive file (``viewer.html``) and
``index.html``, and returns the files with their captions.
"""
from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from osd.viz import plans, render, results, scene, stories, style

GRAVITY = ("Dead", "Super Dead", "Live", "Reducible Live", "Roof Live")


@dataclass
class View:
    file: Path
    caption: str
    group: str                   # Model, Modes, Displacements, Forces, Design, Stories


def gravity_load(analysis, connector=None, options=None):
    """(name, factors) of the gravity load to show: the gravity combination of the design, or the
    plain sum of the gravity patterns."""
    if connector is not None and options.gravity_combo in {c.name for c in connector.combinations}:
        return options.gravity_combo, connector.expand(options.gravity_combo)
    return "all gravity loads", {n: 1.0 for n, p in analysis.building.patterns.items() if p.kind in GRAVITY}


def write_views(analysis, design=None, folder="output/views", options=None, floors=None, grids=None, modes: int = 3,
                interactive: bool = True, log=lambda text: None) -> list[View]:
    """``design``: the ``MemberDesign``, or None before the design. ``options``: the
    ``DesignOptions`` that give the load combinations. ``floors``: the stories to draw plans of
    (all with beams). ``grids``: the frames to draw elevations of (the two fullest each way)."""
    from osd.design.members import DesignOptions, connect, strength_combinations

    a, b, folder = analysis, analysis.building, Path(folder)
    options = options or DesignOptions()
    connector = connect(a, options)
    strength = strength_combinations(connector.combinations, options.seismic)
    out: list[View] = []
    scenes = []

    def add(group, file, caption, make, *args, **more):
        path = make(*args, folder / file, **more)
        if path is not None:
            out.append(View(Path(path), caption, group))
            log(f"{file}")

    def picture(group, file, caption, s, keep=True):
        out.append(View(render.save_png(s, folder / file), caption, group))
        log(f"{file}")
        if keep:
            scenes.append(s)

    picture("Model", "model.png", "Structural model", scene.model_scene(b))
    picture("Model", "sections.png", "Member sizes", scene.model_scene(b, "section"))
    ratios = results.ratios(design) if design is not None else {}
    if ratios:
        picture("Design", "ratios.png", "Design ratios of the beams and columns", scene.ratio_scene(b, ratios))
    if a.modes is not None:
        for m in range(1, min(modes, len(a.modes.periods)) + 1):
            s = scene.mode_scene(a, m)
            picture("Modes", f"mode {m}.png", f"{s.title}. {s.subtitle}", s)
    name, gravity = gravity_load(a, connector, options)
    if gravity:
        s = scene.deflected_scene(a, gravity)
        s.title = f"Deflected shape, {name}"
        picture("Displacements", "deflected gravity.png", s.title + ". " + s.subtitle, s)
    for direction in "XY":
        case = next((n for n, (d, sign, _) in (a.settings.seismic_cases if a.settings.seismic else {}).items()
                     if d == direction and n in a.names()), None)
        if case:
            s = scene.deflected_scene(a, case)
            picture("Displacements", f"deflected {case}.png", s.title + ". " + s.subtitle, s)
    if gravity:
        for force in ("M3", "V2", "P"):
            high, low = results.combined(a, gravity, "F")
            s = scene.force_scene(a, name, force, envelope=(high, low), kinds=("column", "brace", "truss") if force == "P" else (
                "beam", "column"))
            s.title = f"{force}, {name}"
            picture("Forces", f"{force} gravity.png", s.title, s)

    wanted = floors or [s.name for s in reversed(b.stories)
                        if any(f.kind == "beam" and f.story == s.name for f in b.frames.values())]
    label = "the strength combinations"
    if strength and b.frames:
        band = results.envelope(a, connector, strength)
        for story in wanted:
            for force, word in (("M3", "Moment"), ("V2", "Shear")):
                add("Forces", f"{force} {story}.png", f"{word} envelope of the beams of {story}, {label}",
                    plans.force_plan, a, label, force, story, envelope=band)
        if grids is None:
            full = plans.grid_lines(b)
            grids = [g for axis in "yx" for g in [g for g in full if g in b.grids[axis]][:2]]
        for g in grids:
            for force, word in (("M", "Moment"), ("V", "Shear"), ("P", "Axial force")):
                add("Forces", f"grid {g} {force}.png", f"{word} envelope of the frame on grid {g}, {label}",
                    plans.force_elevation, a, label, force, grid=g, envelope=band)
    if ratios:
        for story in wanted:
            add("Design", f"ratios {story}.png", f"Design ratios of the beams of {story} and the columns below it",
                plans.ratio_plan, b, ratios, story)
    table = None
    if a.engine.floors:
        table = stories.story_table(a)
        for file, caption, make in (("drift.png", "Seismic story drift", stories.drift_plot),
                                    ("wind drift.png", "Wind story drift", stories.wind_drift_plot),
                                    ("shear.png", "Story shear", stories.shear_plot),
                                    ("displacement.png", "Floor displacement", stories.displacement_plot)):
            path = make(a, folder / file, table)
            if path:
                out.append(View(path, caption, "Stories"))
                log(file)
    if interactive:
        viewer = render.save_html(scenes, folder / "viewer.html", f"{b.title} views")
        out.append(View(viewer, "Interactive views: turn, zoom, and point at a member for its values", "Interactive"))
        log("viewer.html")
    out.append(View(_index(b.title, out, folder, table), "All views on one page", "Interactive"))
    return out


def _index(title: str, views: list[View], folder: Path, table) -> Path:
    parts = []
    for group in ("Model", "Design", "Stories", "Displacements", "Modes", "Forces"):
        own = [v for v in views if v.group == group and v.file.suffix == ".png"]
        if own:
            parts.append(f"<h2>{group}</h2><div class='set'>" + "".join(
                f"<figure><a href='{html.escape(v.file.name)}'><img loading='lazy' src='{html.escape(v.file.name)}' "
                f"alt='{html.escape(v.caption)}'></a><figcaption>{html.escape(v.caption)}</figcaption></figure>"
                for v in own) + "</div>")
        if group == "Stories" and table is not None:
            parts.append(_story_rows(table))
    link = "<p><a href='viewer.html'>Open the interactive 3D views</a></p>" if any(
        v.file.name == "viewer.html" for v in views) else ""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)} views</title>
<style>
body {{ font: 15px/1.5 "Segoe UI", Arial, sans-serif; color: {style.INK}; background: #fff; margin: 2rem auto; max-width: 1400px; padding: 0 1rem }}
h1 {{ font-size: 1.6rem }} h2 {{ font-size: 1.15rem; margin-top: 2.2rem }}
.set {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 480px), 1fr)); gap: 1.5rem }}
figure {{ margin: 0 }} img {{ width: 100%; height: 340px; object-fit: contain; object-position: left top }}
figcaption {{ color: {style.MUTED}; font-size: 13px }}
.table {{ overflow-x: auto }} table {{ border-collapse: collapse; margin-top: 1rem; font-variant-numeric: tabular-nums; font-size: 13px }}
th, td {{ padding: 4px 14px 4px 0; text-align: right; border-bottom: 1px solid {style.GRID} }}
th {{ color: {style.MUTED}; font-weight: 600 }} td:nth-child(-n+3), th:nth-child(-n+3) {{ text-align: left }}
</style></head><body><h1>{html.escape(title)}</h1>{link}{''.join(parts)}</body></html>"""
    path = folder / "index.html"
    path.write_text(page, "utf-8")
    return path


def _story_rows(table) -> str:
    def cell(v, digits):
        return "" if pd.isna(v) else f"{v:,.{digits}f}"
    rows = "".join(
        f"<tr><td>{html.escape(r.Story)}</td><td>{r.Direction}</td><td>{r.Load}</td><td>{cell(r.Shear_kN, 1)}</td>"
        f"<td>{cell(r.Displacement_mm, 2)}</td><td>{cell(100 * r.Drift, 3)}</td><td>{cell(100 * r.Inelastic, 2)}</td></tr>"
        for r in table.itertuples())
    return ("<div class='table'><table><tr><th>Story</th><th>Direction</th><th>Load</th><th>Shear, kN</th>"
            "<th>Displacement, mm</th><th>Elastic drift, %</th><th>0.7 R drift, %</th></tr>" + rows + "</table></div>")
