"""Member sizes by name: the sections a ``model.py`` is built with, and the file they are kept in.

A size is a section name of the office setup (``G_300X500_C04_G60``, ``C_700_C04_G60``) or, for a
wall, ``SW_<thickness>_<concrete>``. The loop asks for sizes the model never defined; such a section
is made from its name, with the concrete and the bars of the model that carry the same grades.
"""
from __future__ import annotations

import datetime as dt
import math
import re
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import yaml

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.model.building import Building

WALL = re.compile(r"^SW_(\d+(?:\.\d+)?)(?:_|$)", re.IGNORECASE)


def wall_name(thickness: float, material: str) -> str:
    return f"SW_{thickness:.0f}_{material}"


def define_section(b: Building, name: str) -> None:
    """Add the section ``name`` to the building when it is not there yet."""
    from etabs_api.workflows.model_inputs import grade_tag
    from etabs_api.workflows.model_setup import KSI_TO_MPA, KSI_TO_MPA_CONCRETE
    from etabs_api.workflows.sections import parse_section

    if name in b.sections or b.is_steel(name):
        return
    size = parse_section(name)
    if size is None:
        raise ValueError(f"Section {name!r} is not defined and its name does not say its size")
    concretes = [m for m in b.materials.values() if not getattr(m, "steel", False)]
    material = next((m.name for m in concretes if m.name.upper() == size.concrete), None) or next(
        (m.name for m in concretes if grade_tag("C", m.fc, KSI_TO_MPA_CONCRETE) == size.concrete), None)
    if material is None:
        raise ValueError(f"Section {name!r}: no concrete {size.concrete} in the model")
    alike = [s for s in b.sections.values() if not s.steel and grade_tag("G", s.fy, KSI_TO_MPA) == size.rebar]
    if not alike:
        raise ValueError(f"Section {name!r}: no section of the model has {size.rebar} bars")

    def distance(s) -> tuple:
        other = parse_section(s.name)
        return (s.material != material, other is None or other.family != size.family, s.circular != size.circular)

    like = min(alike, key=distance)
    b.sections[name] = replace(like, name=name, material=material, width=float(size.width), depth=float(size.depth),
                               circular=size.circular)


@contextmanager
def _any_size():
    """While a ``model.py`` runs, a member may take a section that the file does not define."""
    original = Building._add

    def add(self, frame):
        if frame.section not in self.sections:
            define_section(self, frame.section)
        return original(self, frame)

    Building._add = add
    try:
        yield
    finally:
        Building._add = original


def build_with(build, sizes: dict[str, str], log=lambda text: None) -> Building:
    """``build(sizes)`` with those sizes on every member and wall, whether the file reads them or not."""
    with _any_size():
        b = build(dict(sizes))
    ignored = []
    for name, wanted in sizes.items():
        if name in b.frames:
            if b.frames[name].section != wanted:
                define_section(b, wanted)
                b.frames[name] = replace(b.frames[name], section=wanted)
                ignored.append(name)
        elif name in b.walls:
            match = WALL.match(wanted)
            if match is None:
                raise ValueError(f"{name}: {wanted!r} is not a wall size (SW_<thickness>_<concrete>)")
            if abs(b.walls[name].thickness - float(match.group(1))) > 1e-6:
                b.walls[name] = replace(b.walls[name], thickness=float(match.group(1)))
                ignored.append(name)
        else:
            raise ValueError(f"Size given for {name!r}, which is not a member of the model")
    if ignored:
        log(f"model.py does not take the size of {len(ignored)} members from `sizes` ({', '.join(ignored[:5])}"
            f"{', ...' if len(ignored) > 5 else ''}): they are set after it runs. Loads that depend on them are not.")
    return b


def member_sizes(b: Building) -> dict[str, str]:
    """The size of every frame and wall."""
    return {**{f.name: f.section for f in b.frames.values()},
            **{w.name: wall_name(w.thickness, w.material) for w in b.walls.values()}}


def concrete_volume(b: Building) -> dict[str, float]:
    """m3 of concrete by kind: section area times the length between joints (the joints are counted twice)."""
    out = {"beam": 0.0, "column": 0.0, "wall": 0.0}
    for f in b.frames.values():
        if not b.sections[f.section].steel:
            out[f.kind] += b.sections[f.section].area * f.length / 1e9
    for w in b.walls.values():
        out["wall"] += math.dist(w.a, w.b) * (w.z1 - w.z0) * w.thickness / 1e9
    return out


def steel_weight(b: Building) -> dict[str, float]:
    """Tonnes by kind, joint to joint, without connections."""
    out: dict[str, float] = {}
    for f in b.frames.values():
        s = b.sections[f.section]
        if s.steel:
            out[f.called] = out.get(f.called, 0.0) + s.line_weight(b.materials[s.material]) * f.length / 9.80665e3
    return out


# ---- the sizes file ----
def read_sizes(path) -> dict[str, str]:
    """``member: section`` lines. A proposal (its sizes under ``sizes:``) is read as well."""
    data = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    data = data.get("sizes", data) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected lines of 'member: section'")
    return {str(k): str(v) for k, v in data.items()}


def accept_sizes(proposal_yaml, sizes_yaml, force: bool = False) -> dict[str, tuple[str | None, str]]:
    """Write the proposed sizes into ``sizes_yaml``: member -> (old, new) of the ones that changed.

    The old file is kept beside it as ``sizes_<date and time>.yaml``. Comments and the order of the
    file stay; members it did not list are added at the end. A proposal of a loop that did not
    converge is refused unless ``force``."""
    proposal, target = Path(proposal_yaml), Path(sizes_yaml)
    info = yaml.safe_load(proposal.read_text("utf-8")) or {}
    if info.get("status") != "converged" and not force:
        raise ValueError(f"The loop ended as {info.get('status')!r}: these sizes are not a finished design. "
                         "Read the loop log; accept with force to use them anyway.")
    new = read_sizes(proposal)
    old = read_sizes(target) if target.exists() else {}
    changed = {n: (old.get(n), s) for n, s in new.items() if old.get(n) != s}
    if not changed:
        return {}
    lines = target.read_text("utf-8").splitlines() if target.exists() else []
    if target.exists():
        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        kept = target.with_name(f"{target.stem}_{stamp}{target.suffix}")
        kept.write_bytes(target.read_bytes())
    entry = re.compile(r"""^(\s*)(["']?)([^"'#:]+)\2(\s*:\s*)([^#]*?)(\s*#.*)?$""")
    left = dict(changed)
    indent = ""
    for k, line in enumerate(lines):
        match = entry.match(line)
        if match and match.group(5) and match.group(3).strip() in new:
            indent = match.group(1)
            name = match.group(3).strip()
            if name in left:
                lines[k] = f"{indent}{match.group(2)}{name}{match.group(2)}{match.group(4)}{left.pop(name)[1]}" \
                           f"{match.group(6) or ''}"
    lines += [f"{indent}{_key(n)}: {s}" for n, (_, s) in left.items()]
    text = "\n".join(lines) + "\n"
    if {k: v for k, v in _parsed(text).items() if k in new} != new:
        raise ValueError(f"{target}: its layout is not 'member: section'; nothing was written")
    target.write_text(text, "utf-8", newline="\n")
    return changed


def _parsed(text: str) -> dict[str, str]:
    data = yaml.safe_load(text) or {}
    return {str(k): str(v) for k, v in (data.get("sizes", data) or {}).items()}


def _key(name: str) -> str:
    """The name as a YAML key: quoted when YAML would read it as something else ("1", "NO")."""
    return name if yaml.safe_load(name) == name and re.fullmatch(r"[\w][\w .+-]*", name) else f'"{name}"'
