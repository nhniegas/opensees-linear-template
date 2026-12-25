"""A plane truss: its joints, and the chords, diagonals and posts between them.

Heights are over the level of the story. ``bearing="bottom"``: the ends of the bottom chord lie on the supports (roof
trusses); ``"top"``: those of the top chord (joists and trusses under a floor).
"""
from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("pratt", "howe", "warren")
FLAT = 1.0                               # mm: two joints of a panel point closer than this are one
PARTS = ("top", "bottom", "web", "post")


@dataclass
class Truss:
    """What ``Building.truss`` made. ``joints``: chord -> the points (x, y, z) of its panel points, None where it has none."""

    name: str
    story: str
    kind: str
    bearing: str
    span: float
    depth: float                          # the largest between the chords
    joints: dict[str, list[tuple[float, float, float] | None]] = field(default_factory=dict)
    members: dict[str, list[str]] = field(default_factory=dict)      # part -> names

    @property
    def ends(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Its two bearing points."""
        points = self.joints[self.bearing]
        return points[0], points[-1]

    @property
    def names(self) -> list[str]:
        return [n for part in PARTS for n in self.members.get(part, ())]


def layout(name: str, a, b, z: float, depth: float, panels: int, kind: str, rise: float, depth_end: float | None, bearing: str,
           posts: bool, closed: bool) -> tuple[dict, list[tuple[str, str, tuple, tuple]]]:
    """The panel points of both chords, and the members as (name after that of the truss, part, from, to), lowest end first."""
    if kind not in KINDS:
        raise ValueError(f"{name}: a truss is {', '.join(KINDS)}, not {kind!r}")
    if bearing not in ("top", "bottom"):
        raise ValueError(f"{name}: bearing is top or bottom, not {bearing!r}")
    if panels < 2 or panels % 2 and (kind == "warren" or rise):
        raise ValueError(f"{name}: {panels} panels. At least 2, and an even number for a warren truss or one with a ridge")
    if bearing == "top" and (depth < FLAT or depth_end is not None):
        raise ValueError(f"{name}: a truss that bears on its top chord has a depth, the same at both ends")
    last = depth if depth_end is None else depth_end
    if min(depth, last) < 0 or max(depth, last, depth / 2 + last / 2 + rise) < FLAT:
        raise ValueError(f"{name}: no depth between the chords")
    share = [k / panels for k in range(panels + 1)]
    height = [depth + (last - depth) * s + rise * (1 - abs(2 * s - 1)) for s in share]
    if min(height[1:-1]) < FLAT:
        raise ValueError(f"{name}: the chords meet between the ends")
    low = z if bearing == "bottom" else z - depth
    xy = [(a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s) for s in share]
    bottom = [(*p, low) for p in xy]
    top = [(*p, low + h) for p, h in zip(xy, height)]
    # under a floor the bottom chord ends at the first panel points: carried to the columns it would make a rigid frame of the truss
    inner = bearing == "top" and not closed
    first, final = (1, panels - 1) if inner else (0, panels)
    out = []
    ridge = [top[0], top[panels // 2], top[-1]] if rise else [top[0], top[-1]]
    for k, (p, q) in enumerate(zip(ridge, ridge[1:]), 1):
        out.append((f"TC{k}" if rise else "TC", "top", p, q))
    if final > first:
        out.append(("BC", "bottom", bottom[first], bottom[final]))
    n = 0
    for k in range(panels):
        left = k < panels / 2                                  # the diagonals of the two halves lean to each other
        if kind == "warren":
            down = (k % 2 == 0) == (bearing == "top")
        else:
            down = left == (kind == "pratt")
        i, j = (k, k + 1) if down else (k + 1, k)              # from the top chord at i to the bottom chord at j
        if min(height[i], height[j]) < FLAT:
            continue                                           # it would lie on a chord
        if not first <= j <= final:                            # a howe truss under a floor: its end diagonals lean the other way
            i, j = j, i
        n += 1
        out.append((f"D{n}", "web", bottom[j], top[i]))
    n = 0
    for k in range(panels + 1):
        if height[k] < FLAT or not first <= k <= final:
            continue
        if posts or k in (0, panels):
            n += 1
            out.append((f"V{n}", "post", bottom[k], top[k]))
    met = {p for _, _, *ends in out for p in ends}             # a warren truss without posts has a joint at every other one
    return {"top": [p if p in met else None for p in top], "bottom": [p if p in met else None for p in bottom]}, out
