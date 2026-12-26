"""Bars and ties of a section for the review page: hoops with rounded corners, 135 degree hooks round the bars and their tails.

Columns use the tie paths of sdt's column schedule, so the page shows what the drawing shows. Bends have the least inside diameter
of NSCP Table 425.3.2 (ACI 25.3.2). Everything is in mm from the lower
left corner of the section. A tie is the centre line of its bar, written as an SVG path; ties come in the order they lie, lowest first.
"""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations_with_replacement

from osd import paths  # noqa: F401 - puts the sdt copy on the path


class Sections:
    """Sections drawn alike are kept once: a building has many of each."""

    def __init__(self):
        self.all: list[dict] = []
        self._at: dict[str, int] = {}

    def add(self, section: dict) -> int:
        key = json.dumps(section, sort_keys=True)
        if key not in self._at:
            self._at[key] = len(self.all)
            self.all.append(section)
        return self._at[key]


def _svg(ties) -> list[str]:
    return ["M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in t.path) for t in sorted(ties, key=lambda t: t.level)]


def column_section(layout, width: float, depth: float, dm: float, ds: float, cover: float, inner_ties: str = "hoops", round_: bool = False) -> dict:
    """``legs``: how many the drawing has across the width and across the depth, one at every bar that has another opposite."""
    from design.concrete.columns import schedule as s

    layout = [tuple(p) for p in layout]
    if not layout:
        return {"bars": [], "ties": [], "legs": None}
    if round_:                                                       # sdt counts a round layout from its centre
        sites, ties, legs, (x0, y0) = s._circular_bar_sites(layout), [], None, (width / 2, depth / 2)
    else:
        sites, (x0, y0) = s._rect_bar_sites(layout, inner_ties, s._corner_bar_seat(dm, ds)), (0.0, 0.0)
        corner = min((q for q in sites if q.is_corner), key=lambda q: (q.x, -q.y))
        ties = (s._hoop_tie_bars(0.0, 0.0, width, depth, cover, dm, ds, 1.0, corner.count)
                + s._crosstie_bars(layout, 0.0, 0.0, 1.0, dm, ds, inner_ties))
        legs = [len(v) + 2 for v in s._interior_tie_coordinates([(q.x, q.y) for q in sites])]
    bars = [[round(x0 + q.x + dx, 1), round(y0 + q.y + dy, 1)] for q in sites for dx, dy in s._bundle_bar_offsets(q, dm)]
    return {"bars": bars, "ties": _svg(ties), "legs": legs}


def _pick(n: int, m: int) -> list[int]:
    """``n`` of ``m`` places, from end to end and the same from both sides where that can be."""
    half = [round(i * (m - 1) / (n - 1)) for i in range(n // 2)]
    return half + ([(m - 1) // 2] if n % 2 else []) + [m - 1 - i for i in reversed(half)]


def _between(n: int, legs: list[float]) -> list[float]:
    """``n`` bars with one at every leg and the rest between them, as evenly as that allows."""
    gaps, more = len(legs) - 1, n - len(legs)

    def places(chosen):
        k = [chosen.count(g) for g in range(gaps)]
        return max((legs[g + 1] - legs[g]) / (k[g] + 1) for g in range(gaps)), sum(abs(k[g] - k[-1 - g]) for g in range(gaps)), k
    k = min(places(c) for c in combinations_with_replacement(range(gaps), more))[2]
    return [legs[g] + i * (legs[g + 1] - legs[g]) / (k[g] + 1) for g in range(gaps) for i in range(k[g] + 1)] + [legs[-1]]


def _rows(top: int, bottom: int, legs: int, left: float, right: float) -> tuple[list[float], list[float], list[float]]:
    """Places across a beam of its legs and of the first layer at the top and at the bottom, bars at the legs as far as they reach."""
    most = max(top, bottom)
    even = lambda n: [left + i * (right - left) / (n - 1) for i in range(n)]
    row = even(most) if most >= legs else None
    at = [row[i] for i in _pick(legs, most)] if row else even(legs)

    def bars(n):
        if n < 2:
            return [(left + right) / 2] * n
        if row and n == most:
            return row
        return _between(n, at) if n >= legs else [at[i] for i in _pick(n, legs)]
    return at, bars(top), bars(bottom)


@lru_cache(maxsize=None)
def _beam_section(width, depth, cover, dm, ds, dw, legs, side, top, bottom) -> tuple:
    from design.concrete.columns import schedule as s

    legs, inset, radius, seat = max(legs, 2), cover + ds + dm / 2, s._tie_bend_radius(dm, ds), s._corner_bar_seat(dm, ds)
    at, *first = _rows(top[0], bottom[0], legs, inset, width - inset)
    bars = []
    for layers, xs, edge, inwards in ((top, first[0], depth - inset, -1), (bottom, first[1], inset, 1)):
        for k, n in enumerate(layers):
            if n:
                # a further layer lies behind bars of the first where there are as many
                own = xs if k == 0 else [xs[i] for i in _pick(n, len(xs))] if 2 <= n <= len(xs) else _rows(n, n, 2, inset, width - inset)[1]
                bars += [[round(x, 1), round(edge + inwards * k * (dm + 25), 1), dm] for x in own]
                if k == 0 and n > 1:                                 # the corner bars rest on the bend of the hoop
                    for b, side_ in ((bars[-n], 1), (bars[-1], -1)):
                        b[0], b[1] = round(b[0] + side_ * seat, 1), round(b[1] + inwards * seat, 1)
    for i in range(1, side + 1):
        y = inset + i * (depth - 2 * inset) / (side + 1)
        bars += [[round(x, 1), round(y, 1), dw] for x in (cover + ds + dw / 2, width - cover - ds - dw / 2)]
    ties, tail = s._hoop_tie_bars(0.0, 0.0, width, depth, cover, dm, ds, 1.0), s._hook_tail_length_dxf(ds)
    loose = 0
    for n, x in enumerate(at[1:-1]):
        # all hooks turn the same way, away from those of the hoop: the tails of neighbours do not cross
        ends = [s._crosstie_end_points((x, y), 1, (0.0, out), (1.0, 0.0), dm, ds, radius, tail)
                for y, out in ((inset, -1.0), (depth - inset, 1.0))]
        ties.append(s.TieBar([*reversed(ends[0]), *ends[1]], s.LEVEL_CROSSTIE_Y + n / legs, "CROSSTIES"))
        loose += sum(all(abs(x - q) > 0.5 for q in row) for row in first)
    return bars, _svg(ties), loose


def beam_section(width: float, depth: float, cover: float, dm: float, ds: float, dw: float, legs: int, side: int, top, bottom) -> dict:
    """``top`` and ``bottom``: bars of each layer from the face inwards. ``loose``: hooks of inner legs that find no bar in the row."""
    whole = lambda v: tuple(int(n or 0) for n in v)
    bars, ties, loose = _beam_section(width, depth, cover, dm, ds, dw or 12.0, int(legs or 2), int(side or 0), whole(top), whole(bottom))
    return {"bars": bars, "ties": ties, "loose": loose}
