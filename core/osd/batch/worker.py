"""One option from model to a row of the comparison. It runs in a process of its own."""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np


def load_model(path):
    """The ``model.py`` of a job, with its functions ``build(sizes)`` and ``settings()``."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location("job_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def concrete_volume(b) -> dict[str, float]:
    """m3 of concrete by kind. Members are measured between their joints and slabs over their plan, so the
    concrete where members meet counts twice; it serves to compare options, not for quantities."""
    from osd.viz.geometry import slab_shape

    out = {"column": 0.0, "beam": 0.0, "wall": 0.0, "slab": 0.0}
    for f in b.frames.values():
        if not b.sections[f.section].steel:
            out[f.kind] += b.sections[f.section].area * f.length
    for w in b.walls.values():
        out["wall"] += w.thickness * (w.z1 - w.z0) * float(np.hypot(w.b[0] - w.a[0], w.b[1] - w.a[1]))
    for s in b.slabs.values():
        if not s.opening:
            out["slab"] += s.thickness * slab_shape(b, s).area
    return {k: v / 1e9 for k, v in out.items()}


def summary(analysis, design=None) -> dict:
    """The row of the comparison of one analysed (and designed) model."""
    from osd.loop.sizes import steel_weight
    from osd.viz.results import ratios
    from osd.viz.stories import _limits, story_table

    a, row = analysis, {}
    if a.modes is not None:
        for n, t in enumerate(a.modes.periods[:3], 1):
            row[f"T{n} s"] = round(float(t), 3)
    if a.statics:
        for d in "XY":
            f = next((f for n, f in a.statics.items() if f.direction == d and a.settings.seismic_cases[n][2]), None)
            if f:
                row["Seismic weight kN"] = round(f.weight / 1e3, 1)
                row[f"Static V{d.lower()} kN"] = round(f.base_shear / 1e3, 1)
    if a.engine.floors:
        table = story_table(a)
        limits = _limits(a) if a.statics else {}
        for d in "XY":
            q = table[table["Direction"] == d]
            for load, name in (("Response spectrum", "Spectrum"), ("Wind", "Wind")):
                v = q[q["Load"] == load]["Shear_kN"]
                if len(v) and v.max() > 0:
                    row[f"{name} V{d.lower()} kN"] = round(float(v.max()), 1)
            v = q[q["Load"] != "Wind"]
            if len(v) and d in limits:
                worst = v.loc[v["Inelastic"].idxmax()]
                row[f"Drift {d} %"] = round(100 * float(worst["Inelastic"]), 3)
                row[f"Drift {d} at"] = str(worst["Story"])
                row[f"Drift {d} / limit"] = round(float(worst["Inelastic"]) / limits[d], 3)
    if design is not None:
        found = ratios(design)
        kind = {f.name: "truss" if f.truss else f.kind for f in a.building.frames.values()}
        for k in ("beam", "column", "brace", "truss"):
            own = {n: r for n, r in found.items() if kind.get(n) == k}
            if k in ("brace", "truss") and not own:
                continue
            many = "Truss members" if k == "truss" else f"{k.capitalize()}s"
            values = {n: r.value for n, r in own.items() if np.isfinite(r.value)}
            if values:
                worst = max(values, key=values.get)
                row["Largest beam section use" if k == "beam" else f"Largest {k} D/C"] = round(values[worst], 3)
                row[f"Worst {k}"] = f"{worst} ({own[worst].check})"
            row[f"{many} failing"] = sum(r.failed for r in own.values())
            row[many] = len(own)
    volume = concrete_volume(a.building)
    for k, v in volume.items():
        if v:
            row[f"{k.capitalize()} concrete m3"] = round(v, 2)
    row["Total concrete m3"] = round(sum(volume.values()), 2)
    if tonnes := steel_weight(a.building):
        row["Steel t"] = round(sum(tonnes.values()), 2)
    return row


def evaluate(changes: dict, model, sizes: dict | None = None, design: bool = True, design_options: dict | None = None,
             log=print) -> dict:
    """Builds, analyses and designs one option. ``model``: the path of ``model.py``; ``sizes``:
    the accepted sizes of the job; ``design_options``: the job's design answers."""
    from osd.analysis.run import analyze
    from osd.batch.options import apply, check
    from osd.design.members import DesignOptions, design_members

    check("", changes)
    start = time.perf_counter()
    module = load_model(model)
    b, settings = apply(module.build(sizes) if sizes else module.build(), module.settings(), changes)
    analysis = analyze(b, settings)
    log(f"analysed in {time.perf_counter() - start:.0f} s")
    result = None
    if design:
        begun = time.perf_counter()
        options = DesignOptions(**{**(design_options or {}), **(changes.get("design") or {})})
        result = design_members(analysis, options)
        log(f"designed in {time.perf_counter() - begun:.0f} s")
    return summary(analysis, result)
