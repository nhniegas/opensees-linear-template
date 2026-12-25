"""Stresses of an I-shape in torsion: Saint-Venant and warping parts (AISC Design Guide 9).

The analysis gives the whole torque T(x) of a member. How much of it each part takes follows from
E Cw f'' - G J f = -T, with f the twist per length. The solution is linear in T, so it is kept as matrices from the torques
at the stations to the stresses there: they serve every load combination, and the unsigned torques of a spectrum too.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from osd.steel.nscp import E, G
from osd.steel.shapes import Shape

PARTS = 16                     # pieces between two stations


@dataclass
class Warping:
    """Stress per unit torque: (stations, stations). ``normal`` at a flange tip; ``pure_flange``, ``pure_web`` at the surface
    of the plate; ``warping_shear`` at the middle of a flange."""

    normal: np.ndarray
    pure_flange: np.ndarray
    pure_web: np.ndarray
    warping_shear: np.ndarray


def warping(s: Shape, x: np.ndarray, held: tuple[bool, bool]) -> Warping:
    """``x``: distances of the stations (two at one place where the torque jumps). ``held``: whether each end keeps the
    flanges from bending sideways (f = 0 there); otherwise no warping stress at that end."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 or x[-1] - x[0] < 1.0:
        zero = np.zeros((n, n))
        return Warping(zero, zero, zero, zero)
    # nodes: the stations and points between them; hat functions carry the torque of each station
    spans = np.flatnonzero(np.diff(x) > 1e-6)
    share = np.linspace(0, 1, PARTS + 1)
    nodes = np.unique(np.concatenate([x[k] + (x[k + 1] - x[k]) * share for k in spans]).round(6))
    m, flex, pure = len(nodes), E * s.Cw, G * s.J
    band, load = np.zeros((3, m)), np.zeros((m, n))
    h = np.diff(nodes)
    k0 = flex / h + pure * h / 3
    k1 = -flex / h + pure * h / 6
    band[1, :-1] += k0
    band[1, 1:] += k0
    band[0, 1:] = band[2, :-1] = k1
    own = np.searchsorted(x[spans + 1], (nodes[:-1] + nodes[1:]) / 2)               # the span of each piece
    left, right = spans[own], spans[own] + 1
    ta, tb = np.zeros((m - 1, n)), np.zeros((m - 1, n))                              # torque at both ends of a piece
    piece = np.arange(m - 1)
    for end, at in ((ta, nodes[:-1]), (tb, nodes[1:])):
        q = (at - x[left]) / (x[right] - x[left])
        end[piece, left], end[piece, right] = 1 - q, q
    fa, fb = h[:, None] * (2 * ta + tb) / 6, h[:, None] * (ta + 2 * tb) / 6
    load[:-1] += fa
    load[1:] += fb
    for end, on in zip((0, m - 1), held):
        if on:
            band[1, end], load[end] = 1.0, 0.0
            if end == 0:
                band[0, 1] = 0.0
            else:
                band[2, m - 2] = 0.0
    f = solve_banded((1, 1), band, load)
    start = -(k0[:, None] * f[:-1] + k1[:, None] * f[1:] - fa)                       # E Cw f' at the ends of each piece
    stop = k1[:, None] * f[:-1] + k0[:, None] * f[1:] - fb
    at = np.clip(np.searchsorted(nodes, x.round(6)), 0, m - 1)
    # a station that closes a span reads the piece before it, one that opens a span the piece after
    closes = np.zeros(n, bool)
    closes[spans + 1] = True
    slope = np.where(closes[:, None], stop[np.maximum(at - 1, 0)], start[np.minimum(at, m - 2)])
    twist = f[at]
    return Warping(slope * s.Wno / s.Cw, G * s.tf * twist, G * s.tw * twist, (pure * twist - np.eye(n)) * s.Sw / (s.Cw * s.tf))


def shear_stress(s: Shape) -> tuple[float, float]:
    """Shear stress per unit V along the depth: at the middle of the web, and in the flange beside it."""
    flange = (s.bf - s.tw) / 2 * s.tf * s.ho / 2
    return s.Zx / 2 / (s.Ix * s.tw), flange / (s.Ix * s.tf)
