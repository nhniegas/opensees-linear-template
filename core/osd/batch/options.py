"""What an option of ``batch.yaml`` may change, and how it is put on a model.

An option never changes the files of the job: it is applied to the model in memory.
"""
from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

DEFAULT_YAML = """\
# Options to compare: osd batch
# Every option starts from the model of the job and changes only what it lists.
# Results: output/batch/comparison.xlsx (and .csv)

design: true          # design the beams and columns too (slower); false: analysis only
workers: 0            # processes at once; 0 = as many as the processor and the free memory allow

options:
  As modelled: {}

  # Larger columns:
  #   resize:                     # every member of a section: [width, depth] in mm, or a diameter
  #     C500X500: [600, 600]
  #   sizes:                      # single members: a section of the model, or [width, depth]
  #     2F-C1: C600X600
  #     2F-B4: [300, 600]
  #
  # Stronger concrete:
  #   materials:                  # f'c in MPa; Ec follows from it (NSCP 419.2.2.1)
  #     C28: 35
  #
  # Heavier floors:
  #   loads:                      # factor on every load of a pattern (not on self weight)
  #     LIVERED: 1.25
  #
  # Other criteria:
  #   seismic: {ca: 0.44, cv: 0.768, r: 8.5, importance: 1.25}
  #   wind: {speed_mph: 155}
  #   analysis: {pdelta: true, modes: 12, spectrum_ratio: 0.9}
  #   modifiers:                  # stiffness of all beams or columns
  #     beam: {I22: 0.35, I33: 0.35}
  #   design: {rho: 1.2}          # any answer of the design
"""

KEYS = ("resize", "sizes", "materials", "loads", "seismic", "wind", "analysis", "modifiers", "design")


class OptionError(ValueError):
    """The option asks for something the model does not have."""


def load_options(path) -> dict:
    """``batch.yaml`` as {"options": {name: changes}, "design": bool, "workers": int}."""
    import yaml

    data = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    unknown = set(data) - {"options", "design", "workers"}
    if unknown:
        raise OptionError(f"{Path(path).name}: unknown entry {', '.join(sorted(map(str, unknown)))}")
    options = {str(k): v or {} for k, v in (data.get("options") or {}).items()}
    if not options:
        raise OptionError(f"{Path(path).name} lists no options")
    for name, changes in options.items():
        check(name, changes)
    return {"options": options, "design": bool(data.get("design", True)), "workers": int(data.get("workers") or 0)}


def check(name: str, changes) -> None:
    if not isinstance(changes, dict):
        raise OptionError(f"Option {name!r} must be a list of changes, not {changes!r}")
    unknown = set(changes) - set(KEYS)
    if unknown:
        raise OptionError(f"Option {name!r}: unknown change {', '.join(sorted(map(str, unknown)))}. "
                          f"Known: {', '.join(KEYS)}")


def _need(table, key, what):
    if key not in table:
        raise OptionError(f"The model has no {what} {key!r}")
    return table[key]


def _with(target, changes: dict, what: str):
    """A copy of a dataclass with these fields."""
    if target is None:
        raise OptionError(f"The model has no {what} load to change")
    known = {f.name for f in fields(target)}
    unknown = set(changes) - known
    if unknown:
        raise OptionError(f"{what}: no setting {', '.join(sorted(unknown))}. There are: {', '.join(sorted(known))}")
    return replace(target, **{k: tuple(v) if isinstance(v, list) else v for k, v in changes.items()})


def _sized(section, size, name: str):
    """A section of another size: [width, depth], or one number for a diameter."""
    if section.steel:
        raise OptionError(f"{section.name} is steel: give the name of another shape, e.g. W14X90_{section.material}")
    if section.circular:
        if isinstance(size, (list, tuple)):
            raise OptionError(f"{section.name} is round: give its diameter")
        return replace(section, name=name, width=float(size), depth=float(size))
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise OptionError(f"{section.name}: give [width, depth] in mm")
    return replace(section, name=name, width=float(size[0]), depth=float(size[1]))


def apply(building, settings, changes: dict):
    """Puts the changes on a building just built and returns (building, settings)."""
    b = building
    for name, size in (changes.get("resize") or {}).items():
        b.sections[name] = _sized(_need(b.sections, name, "section"), size, name)
    for member, size in (changes.get("sizes") or {}).items():
        frame = _need(b.frames, member, "member")
        if isinstance(size, str):
            if not b.is_steel(size):
                _need(b.sections, size, "section")
        else:
            old = b.sections[frame.section]
            text = f"{size:g}" if old.circular and not isinstance(size, (list, tuple)) else "X".join(f"{x:g}" for x in size)
            name = f"{old.name} as {text}"
            b.sections[name] = _sized(old, size, name)
            size = name
        frame.section = size
    for name, fc in (changes.get("materials") or {}).items():
        old = _need(b.materials, name, "material")
        if getattr(old, "steel", False):
            raise OptionError(f"{name} is steel: only f'c can be changed here")
        b.concrete(name, float(fc), nu=old.nu, weight=old.weight)
    for pattern, factor in (changes.get("loads") or {}).items():
        _need(b.patterns, pattern, "load pattern")
        for slab in b.slabs.values():
            if pattern in slab.loads:
                slab.loads = {**slab.loads, pattern: slab.loads[pattern] * factor}
        for load in b.line_loads:
            if load.pattern == pattern:
                load.wa, load.wb = load.wa * factor, load.wb * factor
        for load in b.point_loads:
            if load.pattern == pattern:
                load.force = tuple(f * factor for f in load.force)
    for kind, mods in (changes.get("modifiers") or {}).items():
        if kind not in ("beam", "column", "wall"):
            raise OptionError(f"modifiers: {kind!r} is not beam, column or wall")
        members = b.walls.values() if kind == "wall" else [f for f in b.frames.values() if f.kind == kind]
        for m in members:
            if kind == "wall" or not b.sections[m.section].steel:             # steel has no cracked stiffness
                m.mods = {**m.mods, **mods}
    if changes.get("seismic"):
        settings = replace(settings, seismic=_with(settings.seismic, changes["seismic"], "seismic"))
    if changes.get("wind"):
        settings = replace(settings, wind=_with(settings.wind, changes["wind"], "wind"))
    if changes.get("analysis"):
        settings = _with(settings, changes["analysis"], "analysis")
    return b, settings
