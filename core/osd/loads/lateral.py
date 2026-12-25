"""Earthquake and wind on the rigid diaphragms, as ETABS applies its automatic patterns.

Static earthquake: NSCP 2015 Section 208.5 (UBC 97). Wind: NSCP 2015 Section 207 (ASCE 7-10
directional procedure) with the pressures of ETABS. Forces act at the centre of mass (earthquake)
or the middle of the width (wind); each floor force is (Fx, Fy, Mz about the centre of mass).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from osd.model.building import G

ZONE4 = 0.4


@dataclass
class Seismic:
    """Site and system. Lengths in mm; ``bottom``: the story the seismic height starts from."""

    ca: float
    cv: float
    r: float
    importance: float = 1.0
    ct: float = 0.0731               # NSCP 208.5.2.2 Method A, SI: 0.0731 for concrete moment frames
    zone_factor: float = ZONE4
    nv: float = 1.0
    eccentricity: float = 0.05
    bottom: str = ""
    top: str = ""                    # the story hn is measured to; the highest floor when empty
    period_cap: float | None = None  # Method B limit over TA; NSCP 208.5.2.2: 1.3 in zone 4, 1.4 elsewhere


@dataclass
class SeismicForces:
    direction: str
    period: float                    # used
    period_a: float
    coefficient: float
    weight: float
    base_shear: float
    ft: float
    floors: np.ndarray               # force at each diaphragm
    loose: np.ndarray = field(default_factory=lambda: np.zeros(0))   # force at each joint outside them


def base_coefficient(s: Seismic, period: float) -> float:
    """V / W with the limits of NSCP 208.5.2.1 (Equations 208-8 to 208-11)."""
    c = min(s.cv * s.importance / (s.r * period), 2.5 * s.ca * s.importance / s.r)
    c = max(c, 0.11 * s.ca * s.importance)
    if s.zone_factor >= ZONE4 - 1e-9:
        c = max(c, 0.8 * s.zone_factor * s.nv * s.importance / s.r)
    return c


def method_a(s: Seismic, height: float) -> float:
    return s.ct * (height / 1000.0) ** 0.75


def static_forces(s: Seismic, direction: str, computed: float, floors, base: float, capped: bool = True,
                  top: float | None = None, loose=None) -> SeismicForces:
    """``computed``: the modal period in this direction. ``capped``: limit it to 1.3 TA in zone 4,
    1.4 TA elsewhere (strength); drift may use the computed period (NSCP 208.6.5.2). ``top``: the
    elevation hn is measured to. ``loose``: (elevations, masses) of the joints that are on no
    diaphragm; each takes the force of its share of the weight of its level."""
    zs, masses = loose if loose is not None else (np.zeros(0), np.zeros(0))
    height = np.concatenate([[f.z for f in floors], zs]) - base
    active = height > 1.0
    weight = np.concatenate([[f.mass * G for f in floors], masses * G]) * active
    ta = method_a(s, height.max() if top is None else top - base)
    limit = (s.period_cap or (1.3 if s.zone_factor >= ZONE4 - 1e-9 else 1.4)) * ta
    period = min(computed, limit) if capped else computed
    c = base_coefficient(s, period)
    total = float(weight.sum())
    shear = c * total
    ft = 0.0 if period <= 0.7 else min(0.07 * period * shear, 0.25 * shear)
    share = weight * height * active
    force = (shear - ft) * share / share.sum()
    crown = weight * (height > height[weight > 0].max() - 1.0)      # Ft goes to the highest level with mass
    force += ft * crown / crown.sum()
    n = len(floors)
    return SeismicForces(direction, period, ta, c, total, shear, ft, force[:n], force[n:])


def seismic_floor_forces(forces: SeismicForces, floors, eccentricity: float, amplify=None) -> np.ndarray:
    """(floors, 3). A positive eccentricity moves the force toward + of the other axis."""
    out = np.zeros((len(floors), 3))
    for k, (f, force) in enumerate(zip(floors, forces.floors)):
        across = f.width[1] if forces.direction == "X" else f.width[0]
        e = eccentricity * across * (1.0 if amplify is None else amplify.get(f.story, 1.0))
        if forces.direction == "X":
            out[k] = force, 0.0, -force * e
        else:
            out[k] = 0.0, force, force * e
    return out


@dataclass
class Wind:
    speed_mph: float                 # NSCP maps give kph: speed / 1.609344
    exposure: str = "B"
    kzt: float = 1.0
    gust: float = 0.85
    kd: float = 0.85
    eccentricity: float = 0.15
    windward: float = 0.8
    bottom: str = ""
    top: str = ""
    parapet: float = 0.0
    drop_undiaphragmed: bool = False # as ETABS: wind reaching a story without a diaphragm is lost
    same_leeward: bool = True        # as ETABS: Cases 3 and 4 use one leeward Cp for both directions


EXPOSURE = {"B": (7.0, 1200.0), "C": (9.5, 900.0), "D": (11.5, 700.0)}     # alpha, zg in feet


def velocity_pressure(w: Wind, z) -> np.ndarray:
    """N/mm2 at height ``z`` (mm above the ground): 0.00256 Kz Kzt Kd V2 psf."""
    alpha, zg = EXPOSURE[w.exposure]
    feet = np.maximum(np.asarray(z, float) / 304.8, 15.0)
    kz = 2.01 * (np.minimum(feet, zg) / zg) ** (2 / alpha)
    return 0.00256 * 47.88025898e-6 * kz * w.kzt * w.kd * w.speed_mph ** 2


def leeward_cp(length: float, breadth: float) -> float:
    return float(np.interp(length / breadth, [1, 2, 4], [0.5, 0.3, 0.2]))


def wind_story_forces(w: Wind, floors, base: float, breadth, cp, stories=()) -> np.ndarray:
    """Force at each floor. Pressure between two levels goes to them as to the ends of a simple beam.

    ``breadth`` and ``cp`` (leeward) are those of each floor. Wind above the last floor (up to
    ``Wind.top``, and the parapet) goes to that floor. With ``Wind.drop_undiaphragmed`` the levels are
    all the ``stories`` and what reaches one without a diaphragm is lost: ETABS does that."""
    z_floor = np.array([f.z for f in floors])
    top = max(w_top(w, stories), z_floor[-1])
    if w.drop_undiaphragmed:
        levels = np.array([base, *sorted(z for z, _ in stories if base + 1.0 < z <= top + 1.0)])
    else:
        levels = np.array([base, *z_floor])
        if top > z_floor[-1] + 1.0:
            levels = np.append(levels, top)
    ql = velocity_pressure(w, top - base)
    out = np.zeros(len(floors))
    x, weight = np.polynomial.legendre.leggauss(8)
    knee = base + 15 * 304.8                   # Kz is constant below 15 ft

    def add(level: float, windward: float, height: float) -> None:
        """Pressure sums that reach one level: given to its floor, or to the last floor below it."""
        k = int(np.argmin(np.abs(z_floor - level)))
        if abs(z_floor[k] - level) > 1.0:
            if w.drop_undiaphragmed or level < z_floor[0]:
                return
            k = len(floors) - 1
        out[k] += w.gust * breadth[k] * (w.windward * windward + cp[k] * ql * height)

    for lo, hi in zip(levels, levels[1:]):
        breaks = [lo, knee, hi] if lo < knee < hi else [lo, hi]
        up = total = 0.0
        for a, b in zip(breaks, breaks[1:]):
            z = (a + b) / 2 + (b - a) / 2 * x
            q = velocity_pressure(w, z - base) * weight * (b - a) / 2
            total += float(q.sum())
            up += float(np.sum(q * (z - lo) / (hi - lo)))
        add(hi, up, (hi - lo) / 2)
        add(lo, total - up, (hi - lo) / 2)
    if w.parapet and not w.drop_undiaphragmed:
        # ASCE 7-10 27.4.5: GCpn +1.5 windward and -1.0 leeward at the top of the parapet
        out[-1] += 2.5 * velocity_pressure(w, top + w.parapet - base) * w.parapet * breadth[-1]
    return out


def w_top(w: Wind, stories) -> float:
    return next((z for z, name in stories if name == w.top), -math.inf)


LATERAL_WIND = ("WX", "WY")             # patterns whose wind blows both ways in the combinations
ROOF_WIND = ("WUP", "WDOWN")            # and those that act as given: suction on a roof, pressure on a roof


def wind_steps(w: Wind, floors, base: float, stories=()) -> list[tuple[str, np.ndarray]]:
    """The twelve load steps of ETABS "Create All" (ASCE 7-10 Figure 27.4-8 Cases 1 to 4):
    (description, (floors, 3) forces about the centres of mass). ``stories``: (elevation, name)."""
    floors = list(floors)
    use = [f for f in floors if f.z > base + 1.0]
    bx = [f.width[1] for f in use]                  # breadth facing wind along X
    by = [f.width[0] for f in use]

    def forces(direction: str, angle: str) -> np.ndarray:
        """Story forces along ``direction`` with the leeward Cp of wind at ``angle``."""
        breadth = bx if direction == "X" else by
        cp = [leeward_cp(*(f.width if angle == "X" else f.width[::-1])) for f in use]
        return wind_story_forces(w, use, base, breadth, cp, stories)

    def build(fx, fy, ex: float, ey: float) -> np.ndarray:
        """``ex``, ``ey``: eccentricity ratios of the X and Y forces; positive turns the floor
        counter-clockwise whatever the sense of the force (as ETABS)."""
        out = np.zeros((len(floors), 3))
        n = 0
        for k, f in enumerate(floors):
            if f.z <= base + 1.0:
                continue
            x, y = f.centre
            out[k, 0], out[k, 1] = fx[n], fy[n]
            out[k, 2] = (-fx[n] * (y - f.y) + fy[n] * (x - f.x)
                         + ex * bx[n] * abs(fx[n]) + ey * by[n] * abs(fy[n]))
            n += 1
        return out

    zero = np.zeros(len(use))
    X, Y = forces("X", "X"), forces("Y", "Y")
    Y0 = forces("Y", "X") if w.same_leeward else Y   # Cases 3 and 4 at each wind angle
    X9 = forces("X", "Y") if w.same_leeward else X
    e = w.eccentricity
    return [("Case 1 X", build(X, zero, 0, 0)), ("Case 1 Y", build(zero, Y, 0, 0)),
            ("Case 2 X +e", build(.75 * X, zero, e, 0)), ("Case 2 X -e", build(.75 * X, zero, -e, 0)),
            ("Case 2 Y +e", build(zero, .75 * Y, 0, e)), ("Case 2 Y -e", build(zero, .75 * Y, 0, -e)),
            ("Case 3 X -Y", build(.75 * X, -.75 * Y0, 0, 0)), ("Case 3 X +Y", build(.75 * X9, .75 * Y, 0, 0)),
            ("Case 4 X -Y +e", build(.563 * X, -.563 * Y0, e, e)), ("Case 4 X -Y -e", build(.563 * X, -.563 * Y0, -e, -e)),
            ("Case 4 X +Y +e", build(.563 * X9, .563 * Y, e, e)), ("Case 4 X +Y -e", build(.563 * X9, .563 * Y, -e, -e))]


# ---- response spectrum ----
def nscp_spectrum(ca: float, cv: float) -> tuple[np.ndarray, np.ndarray]:
    """Figure 208-3 at the periods ETABS writes: spectral acceleration in g."""
    ts = cv / (2.5 * ca)
    periods = [0.0, 0.2 * ts, ts, *[t for t in (.8, 1, 1.2, 1.4, 1.6, 1.8, 2, *np.arange(2.5, 10.01, .5)) if t > ts]]
    values = [ca, 2.5 * ca, 2.5 * ca, *[cv / t for t in periods[3:]]]
    return np.array(periods), np.array(values)


@dataclass
class Spectrum:
    name: str
    direction: str                   # "X" or "Y"
    scale: float                     # mm/s2 on the spectrum in g
    periods: np.ndarray = field(default_factory=lambda: np.array([]))
    values: np.ndarray = field(default_factory=lambda: np.array([]))
    damping: float = 0.05
    eccentricity: float = 0.05


def cqc_matrix(omega: np.ndarray, damping: float) -> np.ndarray:
    r = omega[:, None] / omega[None, :]
    z = damping
    return 8 * z * z * (1 + r) * r ** 1.5 / ((1 - r * r) ** 2 + 4 * z * z * r * (1 + r) ** 2)


def cqc(modal: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Combine (modes, ...) into (...)."""
    flat = modal.reshape(len(modal), -1)
    return np.sqrt(np.maximum(np.einsum("mk,mk->k", flat, rho @ flat), 0.0)).reshape(modal.shape[1:])


def scale_to(static: float, dynamic: float, ratio: float) -> float:
    """The factor that brings the dynamic base shear to ``ratio`` of the static one (never below 1)."""
    return max(1.0, ratio * static / dynamic) if dynamic > 0 else math.nan
