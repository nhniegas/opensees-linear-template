"""Sizes of the steel members in the loop: the lightest section of the job's own list that passes."""
from __future__ import annotations

from fnmatch import fnmatchcase

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from etabs_api.workflows.design_loop import Change
from utilities.ordering import natural_key

from osd.steel import shapes
from osd.steel.framing import Framing
from osd.steel.members import BRACES_NEEDED, SteelOptions, check

INNER = 8                # analyses in one turn
KINDS = ("columns", "girders", "beams", "braces", "chords", "webs")
DRIFT_ROUNDS = 10        # analyses to get the drift down
STEP = 1.5               # most a stiffness grows in one of them


def roles(b, framing: Framing) -> dict[str, str]:
    """Steel member -> the list it takes its size from."""
    out = {}
    for f in b.frames.values():
        if b.sections[f.section].steel:
            ends = framing.nodes[f.name][0][0], framing.nodes[f.name][-1][0]
            girder = any(b.frames[g].kind == "column" for n in ends for g in framing.at[n])
            if f.truss:
                out[f.name] = "chords" if f.chord else "webs"
                continue
            out[f.name] = "columns" if f.kind == "column" else "braces" if f.kind == "brace" else "girders" if girder else "beams"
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


def with_trusses(b, groups: dict) -> dict:
    """The groups of the job, then one size for each chord of a truss, its diagonals and its posts."""
    out = dict(groups or {})
    for t in b.trusses.values():
        out.update({(t.name, part): names for part, names in t.members.items()})
    return out


def by_size(c) -> bool:
    """Whether a member passes all that its size decides. A beam held too far apart needs braces and a brace that meets a column
    between its floors another place: a larger section does not help them."""
    decides = {n.lower() for n in c.ratios if n not in BRACES_NEEDED}
    return not any(p.split(":")[0].lower() in decides or p.startswith(("THE FRAME BUCKLES", "SECOND-ORDER")) for p in c.problems)


def _lightest(b, design, names, tries: list, options) -> tuple:
    """(the first of the sections with which the members pass, False); without one, the first that leaves only bracing to add,
    True; else None."""
    second = None
    for s in tries:
        found = [check(design.demands[n], s, b.materials[b.sections[b.frames[n].section].material], options) for n in names]
        if all(c.passed for c in found):
            return s, False
        if second is None and all(by_size(c) for c in found):
            second = s
    return second, second is not None


def resize_steel(bench, given: dict, grown: set[str], shrink: bool) -> tuple[list, dict[str, bool], bool]:
    """(changes, member -> whether it has a list, whether they settled). Smaller sizes only in the first analysis."""
    changes, listed, settled = [], {}, False
    lists = {kind: shapes.lightest_first([str(n) for n in given[kind]]) for kind in KINDS}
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

        for names in grouped(sorted(design.demands, key=natural_key), with_trusses(b, given["groups"]), alike):
            first = b.sections[b.frames[names[0]].section]
            now = [b.sections[b.frames[n].section].shape for n in names]
            allowed = [s for s in lists[kind_of[names[0]]] if s.kind == first.shape.kind]
            listed.update({n: bool(allowed) for n in names})
            if not allowed:
                continue
            heaviest = max(now, key=lambda s: s.weight)
            uneven = len({s.name for s in now}) > 1
            fails = any(not by_size(design.checks[n]) for n in names)
            unlisted = any(s.name not in {q.name for q in allowed} for s in now)
            lacks = any(not design.checks[n].passed for n in names)
            if not (lacks or uneven or unlisted or (shrink and not turn)):
                continue
            keep = not (shrink and not turn) or bool(grown & set(names))
            tries = [s for s in allowed if not keep or s.weight >= heaviest.weight * (1 + 1e-9) or
                     (s.name == heaviest.name and not fails)]
            pick, bare = _lightest(b, design, names, tries, options)
            why = "lightest of its list that passes" + (" all that its size decides" if bare else "")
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


def stiffen_steel(bench, given: dict, grown: set[str]) -> list:
    """Larger sections in the stories whose drift is over the limit, where steel frames carry the earthquake: the braces of the
    story, or without them the columns and the beams of its moment frames, by the share the drift is over. No more than one step
    of the lists or ``STEP`` at a time."""
    changes: list = []
    lists = {kind: shapes.lightest_first([str(n) for n in given[kind]]) for kind in KINDS}
    for turn in range(DRIFT_ROUNDS):
        design = bench.design_steel()
        if design is None or not any(design.frames) or not bench.run_settings.seismic:
            break
        over = {k: float(v[0] if isinstance(v, (tuple, list)) else v) for k, v in bench.drift_excess().items()}
        over = {k: v for k, v in over.items() if v > 1.0}
        if not over:
            break
        b = bench.building
        kind_of, new = roles(b, Framing(bench.analysis)), []
        wanted: dict[str, float] = {}
        order = [s.name for s in b.stories]
        for (story, direction), ratio in over.items():
            along = [d for d in design.demands.values() if d.role and _along(b.frames[d.name], d, direction)]
            own = [d.name for d in along if d.kind == "brace" and d.story == story]
            if not own:
                k = order.index(story) if story in order else 0
                floors = {story, order[k - 1] if k else story}
                own = [d.name for d in along if d.role.moment and (d.kind == "column" and d.story == story or d.kind == "beam" and d.story in floors)]
            for n in own:
                wanted[n] = max(wanted.get(n, 1.0), min(ratio, STEP))

        def alike(name) -> tuple:
            s = b.sections[b.frames[name].section]
            return kind_of[name], s.shape.kind, s.material

        for names in grouped(sorted(design.demands, key=natural_key), given["groups"], alike):
            need = max((wanted.get(n, 0.0) for n in names), default=0.0)
            if not need:
                continue
            first = b.sections[b.frames[names[0]].section]
            size = (lambda s: s.A) if kind_of[names[0]] == "braces" else (lambda s: s.Ix)
            now = max(size(b.sections[b.frames[n].section].shape) for n in names)
            allowed = [s for s in lists[kind_of[names[0]]] if s.kind == first.shape.kind and size(s) > now * 1.001]
            if not allowed:
                continue
            passing = [s for s in allowed if all(by_size(check(design.demands[n], s, b.materials[first.material], SteelOptions.read(
                bench.design.steel))) for n in names)] or allowed
            pick = next((s for s in passing if size(s) >= need * now), max(passing, key=size))
            for n in names:
                old = b.frames[n].section
                name = f"{pick.name}_{first.material}"
                if old != name:
                    new.append(Change(n, old, name, f"story drift {need:.2f} of the limit or more"))
                    bench.sizes[n] = name
                    grown.add(n)
                    bench.log(f"  {n}: {old} -> {name}  (story drift)")
        bench.log("  steel for drift: " + ", ".join(f"{s} {d} {v:.2f}" for (s, d), v in over.items()) + f": {len(new)} section changes")
        if not new:
            break
        changes += new
        bench._rebuild()
    return changes


def _along(f, d, direction: str) -> bool:
    """Whether a member works in a frame along X or Y. A column counts in the directions of its moment connections."""
    if f.kind == "column":
        return any(j.direction == direction for j in d.role.joints)
    dx, dy = abs(f.j[0] - f.i[0]), abs(f.j[1] - f.i[1])
    return ("X" if dx >= dy else "Y") == direction


def _not_lighter_than_above(b, framing: Framing, wanted: dict, allowed: list, kind_of: dict) -> None:
    """A steel column is at least as heavy as the steel column on it."""
    size = {n: wanted[n][0] if n in wanted else b.sections[b.frames[n].section].shape for n, k in kind_of.items() if k == "columns"}
    for n in sorted(size, key=lambda n: -max(b.frames[n].i[2], b.frames[n].j[2])):
        top = framing.above.get(framing.nodes[n][-1][0])
        if top in size and size[top].weight > size[n].weight and size[top].kind == size[n].kind and size[top] in allowed:
            size[n] = size[top]
            wanted[n] = (size[top], f"not lighter than the column above, {top}")
