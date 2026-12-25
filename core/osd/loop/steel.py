"""Sizes of the steel members in the loop: the lightest section of the job's own list that passes."""
from __future__ import annotations

from fnmatch import fnmatchcase

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from etabs_api.workflows.design_loop import Change
from utilities.ordering import natural_key

from osd.steel import shapes
from osd.steel.framing import Framing
from osd.steel.members import SteelOptions, check

INNER = 8                # analyses in one turn


def roles(b, framing: Framing) -> dict[str, str]:
    """Steel member -> the list it takes its size from."""
    out = {}
    for f in b.frames.values():
        if b.sections[f.section].steel:
            ends = framing.nodes[f.name][0][0], framing.nodes[f.name][-1][0]
            girder = any(b.frames[g].kind == "column" for n in ends for g in framing.at[n])
            out[f.name] = "columns" if f.kind == "column" else "girders" if girder else "beams"
    return out


def grouped(names, groups: dict, alike=lambda name: None) -> list[list[str]]:
    """The members that change together: those of a group, the others one by one. ``alike``: only members with the same
    value of it can have one size (their list, their family of shapes and their steel)."""
    out, left = [], list(names)
    for patterns in (groups or {}).values():
        patterns = [patterns] if isinstance(patterns, str) else patterns
        own = [n for n in left if any(fnmatchcase(n, str(p)) for p in patterns)]
        for key in dict.fromkeys(alike(n) for n in own):
            out.append([n for n in own if alike(n) == key])
        left = [n for n in left if n not in own]
    return out + [[n] for n in left]


def resize_steel(bench, given: dict, grown: set[str], shrink: bool) -> tuple[list, dict[str, bool], bool]:
    """(changes, member -> whether it has a list, whether they settled). Smaller sizes only in the first analysis."""
    changes, listed, settled = [], {}, False
    lists = {kind: shapes.lightest_first([str(n) for n in given[kind]]) for kind in ("columns", "girders", "beams")}
    options = SteelOptions.read(bench.design.steel)
    for turn in range(INNER):
        bench.stage = f"Steel members, analysis {turn + 1}"
        bench.show("Steel members")
        design = bench.design_steel()
        b = bench.building
        framing = Framing(bench.analysis)
        kind_of = roles(b, framing)
        wanted: dict[str, tuple[shapes.Shape, str]] = {}

        def alike(name) -> tuple:
            s = b.sections[b.frames[name].section]
            return kind_of[name], s.shape.kind, s.material

        for names in grouped(sorted(design.demands, key=natural_key), given["groups"], alike):
            first = b.sections[b.frames[names[0]].section]
            now = [b.sections[b.frames[n].section].shape for n in names]
            allowed = [s for s in lists[kind_of[names[0]]] if s.kind == first.shape.kind]
            listed.update({n: bool(allowed) for n in names})
            if not allowed:
                continue
            heaviest = max(now, key=lambda s: s.weight)
            uneven = len({s.name for s in now}) > 1
            fails = any(not design.checks[n].passed for n in names)
            unlisted = any(s.name not in {q.name for q in allowed} for s in now)
            if not (fails or uneven or unlisted or (shrink and not turn)):
                continue
            keep = not (shrink and not turn) or bool(grown & set(names))
            tries = [s for s in allowed if not keep or s.weight >= heaviest.weight * (1 + 1e-9) or
                     (s.name == heaviest.name and not fails)]
            pick = next((s for s in tries if all(check(design.demands[n], s, b.materials[b.sections[b.frames[n].section].material],
                                                       options).passed for n in names)), None)
            why = "lightest of its list that passes"
            if pick is None:
                pick, why = max(allowed, key=lambda s: s.weight), "the heaviest of its list: none passes"
                if pick.weight < heaviest.weight and not unlisted:
                    continue
            for n in names:
                wanted[n] = (pick, why)
        _not_lighter_than_above(b, framing, wanted, lists["columns"], kind_of)
        new = []
        for n, (s, why) in sorted(wanted.items(), key=lambda x: natural_key(x[0])):
            old = b.sections[b.frames[n].section]
            name = f"{s.name}_{old.material}"
            if s.name == old.shape.name:
                continue
            if s.weight > old.shape.weight:
                grown.add(n)
            reason = f"{why} ({design.checks[n].ratio:.2f} before)"
            new.append(Change(n, b.frames[n].section, name, reason))
            bench.log(f"  {n}: {b.frames[n].section} -> {name}  ({reason})")
            bench.sizes[n] = name
        bench.log(f"  steel: {len(design.failing)} of {len(design.table)} failing, {len(new)} section changes")
        if not new:
            settled = True
            break
        changes += new
        bench._rebuild()
    return changes, listed, settled


def _not_lighter_than_above(b, framing: Framing, wanted: dict, allowed: list, kind_of: dict) -> None:
    """A steel column is at least as heavy as the steel column on it."""
    size = {n: wanted[n][0] if n in wanted else b.sections[b.frames[n].section].shape for n, k in kind_of.items() if k == "columns"}
    for n in sorted(size, key=lambda n: -max(b.frames[n].i[2], b.frames[n].j[2])):
        top = framing.above.get(framing.nodes[n][-1][0])
        if top in size and size[top].weight > size[n].weight and size[top].kind == size[n].kind and size[top] in allowed:
            size[n] = size[top]
            wanted[n] = (size[top], f"not lighter than the column above, {top}")
