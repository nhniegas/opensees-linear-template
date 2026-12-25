"""Curved members: a circular arc, in plan or in elevation, as short straight pieces.

The pieces run between points ON the arc, so a curved member is a little shorter than its arc
(0.03 % at 5 degrees a piece). Its stations are measured along the pieces.
"""
from __future__ import annotations

import math

import numpy as np

STEP = 5.0           # degrees: the largest turn of one piece
FEWEST = 6           # pieces of any curve
NEAR = 20.0          # mm: how far off the arc a joint may be given


def circle(a, m, b) -> tuple[np.ndarray, float]:
    """Centre and radius of the circle through three points of a plane."""
    (ax, ay), (bx, by), (cx, cy) = a, m, b
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    reach = max(math.dist(a, b), math.dist(a, m), 1.0)
    if abs(d) < 1e-6 * reach * reach:
        raise ValueError("the three points of the curve are on a straight line")
    s = [x * x + y * y for x, y in (a, m, b)]
    centre = np.array([(s[0] * (by - cy) + s[1] * (cy - ay) + s[2] * (ay - by)) / d,
                       (s[0] * (cx - bx) + s[1] * (ax - cx) + s[2] * (bx - ax)) / d])
    return centre, float(math.dist(centre, a))


def third_point(a, b, through=None, radius: float | None = None, side: str = "left", rise: float | None = None):
    """A point of the arc between ``a`` and ``b``: given, or from its radius (the shorter arc) or rise.
    ``side``: where the arc bulges, seen from a to b."""
    if sum(v is not None for v in (through, radius, rise)) != 1:
        raise ValueError("give one of through, radius or rise")
    if through is not None:
        return np.array(through, float)
    if side not in ("left", "right"):
        raise ValueError(f"side is left or right, not {side!r}")
    a, b = np.array(a, float), np.array(b, float)
    half = math.dist(a, b) / 2
    if radius is not None:
        if radius < half * (1 - 1e-9):
            raise ValueError(f"a radius of {radius:.0f} mm does not reach: half the distance between the ends is {half:.0f} mm")
        rise = radius - math.sqrt(max(radius * radius - half * half, 0.0))
    u = (b - a) / (2 * half)
    n = np.array([-u[1], u[0]]) * (1 if side == "left" else -1)
    return (a + b) / 2 + rise * n


def tangents(points) -> list[np.ndarray]:
    """The direction of the curve at each of its points."""
    p = [np.array(q, float) for q in points]
    L = [float(np.linalg.norm(b - a)) for a, b in zip(p, p[1:])]
    u = [(b - a) / long for a, b, long in zip(p, p[1:], L)]
    if len(u) == 1:
        return [u[0], u[0]]
    out = [u[k] + (u[k + 1] - u[k]) * L[k] / (L[k] + L[k + 1]) for k in range(len(u) - 1)]
    out = [2 * u[0] - out[0], *out, 2 * u[-1] - out[-1]]
    return [t / np.linalg.norm(t) for t in out]


def arc(a, m, b, joints=(), step: float = STEP) -> list[tuple[float, float]]:
    """Points along the arc a - m - b, both ends included. ``joints``: points that must be among them,
    as a share of the arc (0 to 1) or as a point on it, which is kept exactly as given."""
    a, m, b = (np.array(p, float) for p in (a, m, b))
    centre, r = circle(a, m, b)

    def angle(p):
        return math.atan2(p[1] - centre[1], p[0] - centre[0])
    start = angle(a)
    turn = lambda p: (angle(p) - start) % (2 * math.pi)       # noqa: E731 - counter-clockwise from a
    whole = turn(b)
    way = 1.0
    if turn(m) > whole:                                        # the other way round
        whole, way = 2 * math.pi - whole, -1.0
    fixed = {0.0: tuple(a), whole: tuple(b)}
    for j in joints:
        if isinstance(j, (int, float)):
            if not 0 < j < 1:
                raise ValueError(f"a joint of a curve is a share between 0 and 1, not {j}")
            t = j * whole
            fixed[t] = tuple(centre + r * np.array([math.cos(start + way * t), math.sin(start + way * t)]))
            continue
        off = abs(math.dist(j, centre) - r)
        t = turn(j) if way > 0 else (2 * math.pi - turn(j)) % (2 * math.pi)
        if off > NEAR or not 1e-6 < t < whole - 1e-6:
            raise ValueError(f"the joint {tuple(round(float(v)) for v in j)} is not on the curve"
                             + (f": it is {off:.0f} mm off" if off > NEAR else ""))
        fixed[t] = tuple(float(v) for v in j)
    largest = min(math.radians(step), whole / FEWEST)
    out, at = [], sorted(fixed)
    for lo, hi in zip(at, at[1:]):
        n = max(1, math.ceil((hi - lo) / largest - 1e-6))
        out.append(fixed[lo])
        out += [tuple(centre + r * np.array([math.cos(start + way * t), math.sin(start + way * t)]))
                for t in np.linspace(lo, hi, n + 1)[1:-1]]
    return [tuple(float(v) for v in p) for p in [*out, fixed[at[-1]]]]
