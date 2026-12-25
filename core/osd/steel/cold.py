"""Strengths of cold-formed C and Z shapes with lips: NSCP 2015, Sections 551 to 554 (AISI S100-2007), LRFD.

NSCP Chapter 5 has its own part for cold-formed steel. Its yield strength is that of the parts that stay effective when the thin
plates buckle: the widths are found again and again until the neutral axis no longer moves. Design strengths, N and mm.

Some equations are misprinted in NSCP. They are taken here as AISI S100 has them:

* 552.2-7: the reduction is for a slenderness over 0.673;
* 552.2-16: b2 is be / 2 for a stress ratio over 0.236, else be - b1;
* 552.4-8 and 552.4-10: Ia = 399 t4 [(w/t)/S - 0.328]^3, at most t4 [115 (w/t)/S + 5]; Is = d3 t sin2(q) / 12;
* 553.3-31: My = Sfy Fy, and Mcrd = Sf Fd, which is left out; 553.3-45: the square root of E kv / Fy;
* 553.5-5: the tension helps the edge in compression: Mx / phi Mnx + My / phi Mny - T / phi Tn;
* 553.4-24: the half-wave of a column has Ixyf2 / Iyf with a minus, as in bending;
* 553.2 gives no equation for tension: AISI S100-16 D2 and D3 are used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from osd.steel.nscp import Strength, _least
from osd.steel.shapes import Shape

E, G, MU = 203000.0, 78000.0, 0.3               # NSCP 550, symbols
PHI_YIELD, PHI_B, PHI_C, PHI_V = 0.95, 0.90, 0.85, 0.95
PHI_T, PHI_RUPTURE = 0.90, 0.75                 # AISI S100-16 D2, D3
FLAT, WEB = 60.0, 200.0                         # most w/t of a flange with a simple lip and of a lip (552.1.1), h/t of a web (552.1.2)
LIP = 0.8                                       # most D/w of Table 552-2
PLATE = math.pi ** 2 * E / (12 * (1 - MU ** 2))
KV = 5.34                                       # a web without stiffeners (553.3.2.1)
# web crippling, one flange loaded, fastened to the support: C, CR, CN, Ch, phi, most R/t (Tables 553-2 and 553-3)
CRIPPLING = {("LC", True): (4.0, 0.14, 0.35, 0.02, 0.85, 9.0), ("LC", False): (13.0, 0.23, 0.14, 0.01, 0.90, 5.0),
             ("LZ", True): (4.0, 0.14, 0.35, 0.02, 0.85, 9.0), ("LZ", False): (13.0, 0.23, 0.14, 0.01, 0.90, 5.5)}


# ---- effective widths ----
def rho(ratio: float, f: float, k: float) -> float:
    """The effective share of a flat plate with w/t = ``ratio`` under the stress f (552.2.1)."""
    slender = math.sqrt(max(f, 0.0) / (k * PLATE)) * ratio
    return 1.0 if slender <= 0.673 else (1 - 0.22 / slender) / slender


@dataclass(frozen=True)
class Flange:
    """552.4: a flange with a lip, under one stress. ``b``: its effective flat, ``RI``: what is left of the lip."""

    b: float
    RI: float
    k: float


def flange(s: Shape, f: float) -> Flange:
    t, w = s.tf, s.b
    S = 1.28 * math.sqrt(E / max(f, 1e-6))
    ratio = w / t
    if ratio <= 0.328 * S:
        return Flange(w, 1.0, 4.0)
    flat = lip_flat(s)
    Ia = t ** 4 * min(399 * (ratio / S - 0.328) ** 3, 115 * ratio / S + 5)
    RI = min(flat ** 3 * t * math.sin(math.radians(s.turn)) ** 2 / 12 / Ia, 1.0)
    n, D = max(0.582 - ratio / (4 * S), 1 / 3), min(s.lip / w, LIP)
    k = min((3.57 if D <= 0.25 else 4.82 - 5 * D) * RI ** n + 0.43, 4.0)
    return Flange(rho(ratio, f, k) * w, RI, k)


def lip_flat(s: Shape) -> float:
    return s.lip - (s.R + s.tf) * math.tan(math.radians(s.turn) / 2)


def _lip(s: Shape, f1: float, f2: float) -> float:
    """Effective flat of a lip before RI: ``f1`` at the flange, ``f2`` at its tip (552.3.2; 552.3.1 with one stress)."""
    k = 0.43 if f1 == f2 else 0.578 / (max(f2 / f1, 0.0) + 0.34)
    return rho(lip_flat(s) / s.tf, f1, k) * lip_flat(s)


def _bend(s: Shape, turn: float) -> tuple[float, float, float]:
    """A bend from the level of the flange: its length, how far its centroid is above the centre of the bend, own inertia / t."""
    r = s.R + s.tf / 2
    return r * turn, r * math.sin(turn) / turn, r ** 3 * ((turn + math.sin(turn) * math.cos(turn)) / 2 - math.sin(turn) ** 2 / turn)


@dataclass(frozen=True)
class Effective:
    """The effective section in bending about x with the stress f at the edge in compression."""

    f: float
    y: float                    # neutral axis from that edge
    I: float
    S: float                    # of that edge
    flange: Flange
    lip: float
    web: float                  # flat of the web that is left out


@cache
def effective(s: Shape, f: float) -> Effective:
    """552.2 to 552.4, the neutral axis found by repetition."""
    t, d, edge, turn = s.tf, s.d, s.R + s.tf, math.radians(s.turn)
    e, flat, own = flange(s, f), lip_flat(s), []
    corner, second = _bend(s, math.pi / 2), _bend(s, turn)
    start = edge - (s.R + t / 2) * math.cos(turn)                             # where the flat of the lip begins
    for L, y, i in ((s.b, t / 2, 0.0), (corner[0], edge - corner[1], corner[2]), (second[0], edge - second[1], second[2]),
                    (flat, start + flat / 2 * math.sin(turn), flat ** 3 * math.sin(turn) ** 2 / 12)):
        own.append((L, d - y, i))                                             # the edge in tension stays whole
    own += [(e.b, t / 2, 0.0), (corner[0], edge - corner[1], corner[2]), (second[0], edge - second[1], second[2]), (s.h, d / 2, s.h ** 3 / 12)]
    c = d / 2
    for _ in range(200):
        parts = list(own)
        f1, f2 = f * (c - start) / c, f * (c - start - flat * math.sin(turn)) / c
        lip = _lip(s, f1, f2) * e.RI
        parts.append((lip, start + lip / 2 * math.sin(turn), lip ** 3 * math.sin(turn) ** 2 / 12))
        top, low = f * (c - edge) / c, f * (c - (d - edge)) / c               # compression is positive
        psi = abs(low / top)
        k = 4 + 2 * (1 + psi) ** 3 + 2 * (1 + psi) if low < 0 else 4 + 2 * (1 - psi) ** 3 + 2 * (1 - psi)
        be = rho(s.h / t, top, k) * s.h
        if low >= 0:
            b1 = be / (3 - psi)
            b2, pressed = be - b1, s.h
        else:
            b1 = be / (3 + psi)
            b2 = (be / 2 if psi > 0.236 else be - b1) if d / s.bf <= 4 else be / (1 + psi) - b1
            pressed = c - edge
        lost = max(pressed - b1 - b2, 0.0) if be < s.h else 0.0
        parts.append((-lost, edge + b1 + lost / 2, -lost ** 3 / 12))
        area = sum(L for L, *_ in parts)
        new = sum(L * y for L, y, _ in parts) / area
        done = abs(new - c) < 1e-7 * d
        c = new
        if done:
            break
    inertia = t * sum(i + L * (y - c) ** 2 for L, y, i in parts)
    return Effective(f, c, inertia, inertia / max(c, d - c), e, lip, lost)


@cache
def curve(s: Shape, Fy: float) -> tuple[np.ndarray, np.ndarray]:
    """(stresses, moments that give them at the edge in compression), for members that buckle below Fy."""
    f = np.linspace(0.05, 1.0, 39) * Fy
    M = np.array([effective(s, float(x)).S * x for x in f])
    return np.r_[0.0, f], np.r_[0.0, np.maximum.accumulate(M)]


def service(s: Shape, M: float, Fy: float) -> Effective:
    """The effective section under a service moment (552.2.1, Procedure I)."""
    f, m = curve(s, Fy)
    return effective(s, round(float(np.interp(abs(M), m, f)), 1) or 0.1)


@cache
def squeezed(s: Shape, f: float) -> tuple[float, float, float]:
    """The effective section with one stress all over: its area, and its section modulus about y (all flanges reduced, which is
    on the safe side for bending), with the web that is left."""
    e = flange(s, f)
    lip, web = _lip(s, f, f) * e.RI, rho(s.h / s.tf, f, 4.0) * s.h
    turn, r = math.radians(s.turn), s.R + s.tf / 2
    x0 = s.tf / 2 + r + s.b
    # from the back of the web: length, place, own inertia; the gap of a flange is at its middle
    second = r * turn, x0 + r * (1 - math.cos(turn)) / turn, r ** 3 * ((turn - math.sin(turn) * math.cos(turn)) / 2 - (1 - math.cos(turn)) ** 2 / turn)
    corner = _bend(s, math.pi / 2)
    gap, tip = s.b - e.b, x0 + r * math.sin(turn)
    half = [(web / 2, s.tf / 2, 0.0), (corner[0], s.R + s.tf - corner[1], corner[2]), (s.b, s.R + s.tf + s.b / 2, s.b ** 3 / 12),
            (-gap, s.R + s.tf + s.b / 2, -gap ** 3 / 12), second, (lip, tip + lip / 2 * math.cos(turn), lip ** 3 * math.cos(turn) ** 2 / 12)]
    area = 2 * sum(L for L, *_ in half)
    far = max(s.bf, tip + lip_flat(s) * math.cos(turn) + s.tf / 2 * math.sin(turn))
    x = 2 * sum(L * q for L, q, _ in half) / area if s.kind == "LC" else s.tf / 2
    inertia = 2 * s.tf * sum(i + L * (q - x) ** 2 for L, q, i in half)
    return area * s.tf, inertia / max(far - x, x), web


# ---- elastic buckling ----
def _polar(s: Shape) -> float:
    return s.xo ** 2 + s.yo ** 2 + (s.Ix + s.Iy) / s.A


def euler(L: float, r: float) -> float:
    return math.pi ** 2 * E / max(L / r, 1e-3) ** 2


def twist(s: Shape, Lt: float) -> float:
    """sigma t (553.3-14)."""
    return (G * s.J + math.pi ** 2 * E * s.Cw / max(Lt, 1.0) ** 2) / (s.A * _polar(s))


def lateral(s: Shape, Ly: float, Lt: float | None = None) -> float:
    """Fe of lateral-torsional buckling with Cb = 1.0 (553.3-7, half of it for a Z: 553.3-8)."""
    stress = math.sqrt(_polar(s)) * s.A / s.Sx * math.sqrt(euler(Ly, s.ry) * twist(s, Ly if Lt is None else Lt))
    return stress if s.kind == "LC" else stress / 2


def critical(Fe, Fy: float):
    """Fc for the elastic stress Fe (553.3.1.2.1); Fy from 2.78 Fy up."""
    Fe = np.asarray(Fe, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        middle = 10 / 9 * Fy * (1 - 10 * Fy / (36 * np.maximum(Fe, 1e-9)))
    return np.where(Fe >= 2.78 * Fy, Fy, np.where(Fe > 0.56 * Fy, middle, Fe))


@cache
def _lipped(s: Shape) -> tuple[float, ...]:
    """The compression flange with its lip, by the middle line (553.3.1.4, AISI S100-16 Table 2.3.1.3-1): A, J, hx2 + yo2, yo and
    the products that the equations need."""
    t, b, q = s.tf, s.bf - s.tf, math.radians(s.turn)
    d = s.lip - t / 2 * math.tan(q / 2)
    if s.turn != 90.0:
        b = s.bf - t / 2 - t / 2 * math.tan(q / 2)
    area = (b + d) * t
    xc, yc = (b * b / 2 + d * (b + d / 2 * math.cos(q))) / (b + d), d * d / 2 * math.sin(q) / (b + d)
    Ix = t * (b * yc ** 2 + d ** 3 * math.sin(q) ** 2 / 12 + d * (d / 2 * math.sin(q) - yc) ** 2) + b * t ** 3 / 12
    Iy = t * (b ** 3 / 12 + b * (b / 2 - xc) ** 2 + d ** 3 * math.cos(q) ** 2 / 12 + d * (b + d / 2 * math.cos(q) - xc) ** 2)
    Ixy = t * (b * (b / 2 - xc) * -yc + d ** 3 * math.sin(q) * math.cos(q) / 12 + d * (b + d / 2 * math.cos(q) - xc) * (d / 2 * math.sin(q) - yc))
    core = (Ix - Ixy ** 2 / Iy) * b * b                                       # Ixf (xof - hxf)2 - Ixyf2 / Iyf (xof - hxf)2; Cwf = 0
    turn = Ixy / Iy
    geometry = area * (b * b * turn ** 2 + 2 * yc * b * turn + xc ** 2 + yc ** 2) + Ix + Iy          # yof = -yc
    return core, (b + d) * t ** 3 / 3, geometry


@dataclass(frozen=True)
class Distortion:
    """Elastic distortional buckling: ``Fd``, its half-wave, and the stiffnesses of the flange and the web (elastic, geometric)."""

    Fd: float
    L: float
    kfe: float
    kwe: float
    kfg: float
    kwg: float


@cache
def distortion(s: Shape, bending: bool = True, k_phi: float = 0.0, Lm: float = math.inf) -> Distortion:
    """553.3.1.4(b) in bending, 553.4.2(b) in compression. ``k_phi``: the stiffness of the sheathing against turning of the flange,
    N-mm/rad per mm. The moment gradient is left out (beta = 1.0)."""
    core, J, geometry = _lipped(s)
    ho, t, p = s.d, s.tf, math.pi
    own = p ** 4 * ho ** 4 / 720 if bending else 0.0
    L = min(((4 if bending else 6) * p ** 4 * ho * (1 - MU ** 2) / t ** 3 * core + own) ** 0.25, Lm)
    w = p / L
    kfe, kfg = w ** 4 * E * core + w ** 2 * G * J, w ** 2 * geometry
    plate = E * t ** 3 / (12 * (1 - MU ** 2))
    if bending:
        xi, a = 2.0, L / ho                                                   # stresses equal and opposite at the two edges of the web
        kwe = plate * (3 / ho + w ** 2 * 19 * ho / 60 + w ** 4 * ho ** 3 / 240)
        kwg = ho * t * p ** 2 / 13440 * ((45360 * (1 - xi) + 62160) * a ** 2 + 448 * p ** 2 + (53 + 3 * (1 - xi)) * p ** 4 / a ** 2) / (
            p ** 4 + 28 * p ** 2 * a ** 2 + 420 * a ** 4)
    else:
        kwe, kwg = 2 * plate / ho, w ** 2 * t * ho ** 3 / 60
    return Distortion((kfe + kwe + k_phi) / (kfg + kwg), L, kfe, kwe, kfg, kwg)


# ---- bending ----
@cache
def flexure(s: Shape, Fy: float, k_phi: float = 0.0) -> Strength:
    """Bending about x without lateral-torsional buckling."""
    e, q = effective(s, Fy), distortion(s, True, k_phi)
    My, ratio = s.Sx * Fy, q.Fd / Fy
    slender = 1 / math.sqrt(ratio)
    Md = My if slender <= 0.673 else (1 - 0.22 * math.sqrt(ratio)) * math.sqrt(ratio) * My
    return _least([("yielding of the effective section", "553.3.1.1 (AISI C3.1.1)", PHI_YIELD * e.S * Fy),
                   ("distortional buckling", "553.3.1.4 (AISI C3.1.4)", PHI_B * Md)], effective=e, distortion=q)


def buckled(s: Shape, Fy: float, Fe):
    """phi Mn of lateral-torsional buckling for elastic stresses Fe: Sc Fc (553.3.1.2.1)."""
    f, M = curve(s, Fy)
    return PHI_B * np.interp(critical(Fe, Fy), f, M)


def minor_flexure(s: Shape, Fy: float) -> Strength:
    return _least([("yielding of the effective section", "553.3.1.1 (AISI C3.1.1)", PHI_YIELD * squeezed(s, Fy)[1] * Fy)])


@dataclass(frozen=True)
class Uplift:
    """554.6.1.1: the tension flange is screwed to the sheets, the one in compression is free. ``R`` is 0 outside the limits."""

    R: float
    outside: tuple[str, ...]


def uplift(s: Shape, Fy: float, span: float, continuous: bool, lap: float = 0.0, insulation: float = 0.0) -> Uplift:
    d, t, flat = s.d, s.tf, s.b / s.tf
    limits = [(f"d {d:.0f} mm, at most 295", d <= 295), (f"d/t {d / t:.0f}, 60 to 170", 60 <= d / t <= 170),
              (f"d/b {d / s.bf:.2f}, 2.8 to 4.5", 2.8 <= d / s.bf <= 4.5), (f"flat of the flange / t {flat:.0f}, 16 to 43", 16 <= flat <= 43),
              (f"span {span / 1e3:.1f} m, at most 10", span <= 10000.0 + 1.0), (f"Fy {Fy:.0f} MPa, at most 410", Fy <= 410),
              (f"insulation {insulation:.0f} mm, at most 150", insulation <= 150)]
    if continuous:
        limits.append((f"laps of {lap:.0f} mm each side of the inner supports, at least 1.5d", lap >= 1.5 * d - 1.0))
    outside = tuple(text for text, good in limits if not good)
    if outside:
        return Uplift(0.0, outside)
    if continuous:
        R = 0.60 if s.kind == "LC" else 0.70
    else:
        R = 0.70 if d <= 165 else 0.65 if d <= 215 else 0.40 if s.kind == "LC" else 0.50
    return Uplift(R * (1 - 0.0004 * insulation), ())


# ---- shear, supports ----
def _shear(ratio: float, Fy: float) -> float:
    a = math.sqrt(E * KV / Fy)
    if ratio <= a:
        return 0.60 * Fy
    if ratio <= 1.51 * a:
        return 0.60 * math.sqrt(E * KV * Fy) / ratio
    return PLATE * KV / ratio ** 2


def shear(s: Shape, Fy: float, minor: bool = False) -> Strength:
    """553.3.2.1 on the flat of the web, or on those of the two flanges."""
    flat, n = (s.b, 2) if minor else (s.h, 1)
    return _least([("shear of the flanges" if minor else "shear of the web", "553.3.2.1 (AISI C3.2.1)", PHI_V * n * flat * s.tf * _shear(flat / s.tf, Fy))])


def crippling(s: Shape, Fy: float, N: float, end: bool) -> tuple[Strength, tuple[str, ...]]:
    """phi Pn of the web over a support N long to which the flange is fastened, and what is outside the tested range (553.3.4.1)."""
    C, CR, CN, Ch, phi, most = CRIPPLING[s.kind, end]
    t, h = s.tf, s.h
    Pn = C * t * t * Fy * max(1 - CR * math.sqrt(s.R / t), 0) * (1 + CN * math.sqrt(N / t)) * max(1 - Ch * math.sqrt(h / t), 0)
    outside = tuple(text for text, good in (
        (f"bearing {N:.0f} mm, at least 19", N >= 19), (f"N/t {N / t:.0f}, at most 210", N / t <= 210), (f"N/h {N / h:.2f}, at most 2", N / h <= 2),
        (f"h/t {h / t:.0f}, at most 200", h / t <= 200), (f"R/t {s.R / t:.1f}, at most {most:g}", s.R / t <= most)) if not good)
    return _least([(f"web crippling, {'end' if end else 'inner'} support", "553.3.4.1 (AISI C3.4.1)", phi * Pn)], phi=phi), outside


# ---- axial force ----
def least_radius(s: Shape) -> float:
    """About the weak principal axis."""
    return math.sqrt(((s.Ix + s.Iy) / 2 - math.hypot((s.Ix - s.Iy) / 2, s.Ixy)) / s.A) if s.kind == "LZ" else s.ry


def tension(s: Shape, Fy: float, Fu: float, net: float = 1.0) -> Strength:
    return _least([("yielding of the gross area", "553.2 (AISI S100-16 D2)", PHI_T * Fy * s.A),
                   ("rupture of the net area", "553.2 (AISI S100-16 D3)", PHI_RUPTURE * Fu * net * s.A)])


def _stub(s: Shape, Fe: float, Fy: float) -> float:
    ratio = Fy / max(Fe, 1e-9)
    Fn = 0.658 ** ratio * Fy if ratio <= 1.5 ** 2 else 0.877 / ratio * Fy
    return PHI_C * squeezed(s, round(Fn, 2))[0] * Fn


def compression(s: Shape, Fy: float, Lx: float, Ly: float, Lt: float | None = None, screwed: float | None = None) -> Strength:
    """553.4. ``Lt``: for twisting, as Ly when not given. ``screwed``: the span of a member with one flange screwed to sheets, which
    then hold it sideways (554.6.1.3) when it is within the limits."""
    Lt = Ly if Lt is None else Lt
    fx, fy, ft = euler(Lx, s.rx), euler(Ly, least_radius(s)), twist(s, Lt)
    q = distortion(s, False)
    Py, ratio = s.A * Fy, q.Fd / Fy
    Pd = Py if 1 / math.sqrt(ratio) <= 0.561 else (1 - 0.25 * ratio ** 0.6) * ratio ** 0.6 * Py
    states = [("distortional buckling", "553.4.2 (AISI C4.2)", PHI_C * Pd)]
    notes = {"KLr": max(Lx / s.rx, Ly / least_radius(s)), "Pno": _stub(s, 1e9, Fy), "outside": ()}
    d, t, flat = s.d, s.tf, s.b / s.tf
    if screwed is not None:
        notes["outside"] = tuple(text for text, good in (
            (f"t {t:.2f} mm, at most 3", t <= 3.0), (f"d {d:.0f} mm, 150 to 300", 150 <= d <= 300), (f"d/t {d / t:.0f}, 70 to 170", 70 <= d / t <= 170),
            (f"d/b {d / s.bf:.2f}, 2.8 to 5", 2.8 <= d / s.bf <= 5), (f"flat of the flange / t {flat:.0f}, 16 to 50", 16 <= flat <= 50),
            (f"Fy {Fy:.0f} MPa, at least 230", Fy >= 230), (f"span {screwed / 1e3:.1f} m, at most 10", screwed <= 10001.0)) if not good)
    if screwed is not None and not notes["outside"]:
        a = 0.0394                                                            # screws at the middle of the flange: x = 0.5
        P = (0.79 * 0.5 + 0.54) * (1.17 * a * t + 0.93) * (a * (2.5 * s.bf - 1.63 * d) + 22.8) * s.A * E / 29500
        states += [("bending about the strong axis", "553.4.1 (AISI C4.1)", _stub(s, fx, Fy)),
                   ("buckling with one flange screwed to sheets", "554.6.1.3 (AISI D6.1.3)", PHI_C * P)]
        notes["KLr"] = Lx / s.rx
        return _least(states, **notes)
    if s.kind == "LC":
        beta = 1 - s.xo ** 2 / _polar(s)
        both = (fx + ft - math.sqrt((fx + ft) ** 2 - 4 * beta * fx * ft)) / (2 * beta)
        states += [("flexural-torsional buckling", "553.4.1.2 (AISI C4.1.2)", _stub(s, both, Fy)), ("buckling about the weak axis", "553.4.1.1 (AISI C4.1.1)", _stub(s, fy, Fy))]
    else:
        states += [("torsional buckling", "553.4.1.2 (AISI C4.1.2)", _stub(s, ft, Fy)),
                   ("buckling about a principal axis", "553.4.1.1 (AISI C4.1.1)", _stub(s, min(fx, fy), Fy))]
    return _least(states, **notes)


def widths(s: Shape) -> dict[str, tuple[float, float]]:
    """Flat widths against their limits: part -> (value, limit)."""
    return {"flange w/t": (s.b / s.tf, FLAT), "lip w/t": (lip_flat(s) / s.tf, FLAT), "web h/t": (s.h / s.tf, WEB), "lip D/w": (s.lip / s.b, LIP)}


__all__ = ["CRIPPLING", "Distortion", "Effective", "Uplift", "buckled", "compression", "crippling", "critical", "curve", "distortion", "effective",
           "euler", "flange", "flexure", "lateral", "least_radius", "minor_flexure", "service", "shear", "squeezed", "tension", "twist", "uplift", "widths"]
