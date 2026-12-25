"""Strength of steel members to NSCP 2015 chapter 5, LRFD. N, mm, MPa.

Doubly symmetric I-shapes (rolled and built up), rectangular and round tubes. Every function returns a ``Strength``: the
governing design strength, and all the limit states it was taken from with their clauses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from osd.steel.shapes import Shape

E = 200000.0                          # 502, 505.3
G = 77200.0                           # 505.4
PHI_C = PHI_B = PHI_T = 0.90          # 505.1, 506.1, 504.2; torsion 508.3.1
PHI_V = 0.90                          # 507.1; 1.00 for the webs of most rolled I-shapes (507.2.1)
PHI_RUPTURE = 0.75
MOST_SLENDER_WEB = 260.0              # 507.2.1: h/tw of an unstiffened web, beyond which it needs stiffeners
TUBE = 0.45                           # E/Fy: the thinnest round tube that chapter 5 covers (505.7, 506.8)


@dataclass
class Strength:
    """``value``: the design strength. ``states``: (limit state, clause, design strength), the least governs."""

    value: float
    state: str
    clause: str
    states: list[tuple[str, str, float]] = field(default_factory=list)
    notes: dict = field(default_factory=dict)


def _least(states, **notes) -> Strength:
    name, clause, value = min(states, key=lambda s: s[2])
    return Strength(max(value, 0.0), name, clause, states, notes)


def kc(s: Shape) -> float:
    """Table 502.4.1, note a."""
    return min(max(4.0 / math.sqrt(s.h / s.tw), 0.35), 0.76)


# ---- local buckling: Tables 502.4.1 and 502.4.2 ----
@dataclass
class Element:
    name: str
    ratio: float
    compact: float
    slender: float

    @property
    def kind(self) -> str:
        return "compact" if self.ratio <= self.compact else "noncompact" if self.ratio <= self.slender else "slender"


def flexural_elements(s: Shape, Fy: float, minor: bool = False) -> list[Element]:
    r = math.sqrt(E / Fy)
    if s.kind == "round":
        return [Element("wall", s.d / s.tw, 0.07 * E / Fy, 0.31 * E / Fy)]
    if s.kind == "box":
        flange, web = (s.h, s.b) if minor else (s.b, s.h)
        return [Element("flange", flange / s.tf, 1.12 * r, 1.40 * r), Element("web", web / s.tw, 2.42 * r, 5.70 * r)]
    outer = 1.0 * r if s.rolled else 0.95 * math.sqrt(kc(s) * E / (0.7 * Fy))
    flange = Element("flange", s.bf / (2 * s.tf), 0.38 * r, outer)
    return [flange] if minor else [flange, Element("web", s.h / s.tw, 3.76 * r, 5.70 * r)]


def compression_elements(s: Shape, Fy: float) -> list[Element]:
    """In uniform compression an element is slender or it is not: ``compact`` is the same limit."""
    r = math.sqrt(E / Fy)

    def e(name, ratio, limit):
        return Element(name, ratio, limit, limit)
    if s.kind == "round":
        return [e("wall", s.d / s.tw, 0.11 * E / Fy)]
    if s.kind == "box":
        return [e("flange", s.b / s.tf, 1.40 * r), e("web", s.h / s.tw, 1.40 * r)]
    return [e("flange", s.bf / (2 * s.tf), 0.56 * r if s.rolled else 0.64 * math.sqrt(kc(s) * E / Fy)),
            e("web", s.h / s.tw, 1.49 * r)]


# ---- tension: 504.2 ----
def tension(s: Shape, Fy: float, Fu: float, net: float = 1.0) -> Strength:
    """``net``: effective net area / gross area, 1.0 for welded ends without holes."""
    return _least([("yielding", "504.2 (AISC D2)", PHI_T * Fy * s.A), ("rupture", "504.2 (AISC D2)", PHI_RUPTURE * Fu * net * s.A)])


# ---- compression: 505.3, 505.4, 505.7 ----
def _fcr(Fe: float, Fy: float, Q: float = 1.0) -> float:
    return Q * 0.658 ** (Q * Fy / Fe) * Fy if Fe >= 0.44 * Q * Fy else 0.877 * Fe


def _qs(s: Shape, Fy: float) -> float:
    """505.7.1: the outstanding flanges of an I-shape."""
    ratio, r = s.bf / (2 * s.tf), math.sqrt(E / Fy)
    if s.rolled:
        if ratio <= 0.56 * r:
            return 1.0
        return 1.415 - 0.74 * ratio / r if ratio < 1.03 * r else 0.69 * E / (Fy * ratio ** 2)
    k = math.sqrt(kc(s)) * r
    if ratio <= 0.64 * k:
        return 1.0
    return 1.415 - 0.65 * ratio / k if ratio <= 1.17 * k else 0.90 * E * kc(s) / (Fy * ratio ** 2)


def _be(b: float, t: float, f: float, share: float) -> float:
    r = math.sqrt(E / f)
    return min(b, 1.92 * t * r * (1 - share / (b / t) * r))


def _qa(s: Shape, Fy: float, f: float) -> float:
    """505.7.2: effective over gross area of the webs, and of the flanges of a box."""
    if s.kind == "box":
        lost = sum(2 * (w - _be(w, s.tf, Fy, 0.38)) * s.tf for w in (s.b, s.h) if w / s.tf >= 1.40 * math.sqrt(E / Fy))
        return 1.0 - lost / s.A
    if s.h / s.tw < 1.49 * math.sqrt(E / f):
        return 1.0
    return 1.0 - (s.h - _be(s.h, s.tw, f, 0.34)) * s.tw / s.A


def compression(s: Shape, Fy: float, Lx: float, Ly: float, Lz: float | None = None) -> Strength:
    """``Lx``, ``Ly``, ``Lz``: K L about the strong axis, the weak axis and for twisting."""
    ratios = {"x": Lx / s.rx, "y": Ly / s.ry}
    axis = max(ratios, key=ratios.get)
    slenderness = max(ratios[axis], 1e-6)
    stresses = {f"flexural buckling about {axis}": math.pi ** 2 * E / slenderness ** 2}
    if s.kind == "I":
        twist = math.pi ** 2 * E * s.Cw / max(Ly if Lz is None else Lz, 1e-3) ** 2 + G * s.J
        stresses["torsional buckling"] = twist / (s.Ix + s.Iy)                        # (505.4-4)
    elements = compression_elements(s, Fy)
    slender = [e.name for e in elements if e.kind == "slender"]
    if s.kind == "round" and s.d / s.tw >= TUBE * E / Fy:
        return Strength(0.0, "wall thinner than NSCP covers (D/t of 0.45 E/Fy)", "505.7 (AISC E7)", [("wall too thin", "505.7", 0.0)])
    states = []
    for name, Fe in stresses.items():
        clause = "505.4 (AISC E4)" if name.startswith("tors") else "505.3 (AISC E3)"
        if not slender:
            stress = _fcr(Fe, Fy)
        else:
            clause = "505.7 (AISC E7)"
            if s.kind == "round":
                Q = 0.038 * E / (Fy * s.d / s.tw) + 2 / 3
            else:
                Qs = _qs(s, Fy) if s.kind == "I" else 1.0
                Q = Qs * _qa(s, Fy, _fcr(Fe, Fy))
            stress = _fcr(Fe, Fy, Q)
        states.append((name + (f", slender {' and '.join(slender)}" if slender else ""), clause, PHI_C * stress * s.A))
    return _least(states, KLr=slenderness, KLr_x=ratios["x"], KLr_y=ratios["y"], slender=slender, Fe=min(stresses.values()))


# ---- flexure: 506.2 to 506.8 ----
def lateral_limits(s: Shape, Fy: float) -> tuple[float, float]:
    """Lp and Lr of an I-shape with a compact web (506.2-5, 506.2-6)."""
    Lp = 1.76 * s.ry * math.sqrt(E / Fy)
    x = s.J / (s.Sx * s.ho)                                                            # c = 1 for two flanges
    Lr = 1.95 * s.rts * E / (0.7 * Fy) * math.sqrt(x) * math.sqrt(1 + math.sqrt(1 + 6.76 * (0.7 * Fy / E / x) ** 2))
    return Lp, Lr


def elastic_ltb(s: Shape, Lb: float, Cb: float = 1.0) -> float:
    """Elastic lateral-torsional buckling stress (506.2-4)."""
    q = (max(Lb, 1.0) / s.rts) ** 2
    return Cb * math.pi ** 2 * E / q * math.sqrt(1 + 0.078 * s.J / (s.Sx * s.ho) * q)


def flexure(s: Shape, Fy: float, Lb: float = 0.0, Cb: float = 1.0) -> Strength:
    """About the strong axis; ``Lb``: between the points where the compression flange is held or the section cannot twist."""
    if s.kind == "round":
        return _round_flexure(s, Fy)
    if s.kind == "box":
        return _box_flexure(s, Fy, s.Zx, s.Sx, s.Ix, s.b, s.h, s.d)
    flange, web = flexural_elements(s, Fy)
    if web.kind == "slender":
        return _slender_web(s, Fy, Lb, Cb, flange)
    if web.kind == "noncompact":
        return _noncompact_web(s, Fy, Lb, Cb, flange, web)
    Mp, FL = Fy * s.Zx, 0.7 * Fy
    Lp, Lr = lateral_limits(s, Fy)
    states = [("yielding", "506.2 (AISC F2)" if flange.kind == "compact" else "506.3 (AISC F3)", PHI_B * Mp)]
    if Lb > Lp:
        Mn = Cb * (Mp - (Mp - FL * s.Sx) * (Lb - Lp) / (Lr - Lp)) if Lb <= Lr else elastic_ltb(s, Lb, Cb) * s.Sx
        states.append(("lateral-torsional buckling", "506.2 (AISC F2)", PHI_B * min(Mn, Mp)))
    if flange.kind == "noncompact":
        states.append(("flange local buckling", "506.3 (AISC F3)",
                       PHI_B * (Mp - (Mp - FL * s.Sx) * (flange.ratio - flange.compact) / (flange.slender - flange.compact))))
    elif flange.kind == "slender":
        states.append(("flange local buckling", "506.3 (AISC F3)", PHI_B * 0.9 * E * kc(s) * s.Sx / flange.ratio ** 2))
    return _least(states, Lp=Lp, Lr=Lr, Lb=Lb, Cb=Cb)


def _noncompact_web(s: Shape, Fy: float, Lb: float, Cb: float, flange: Element, web: Element) -> Strength:
    """506.4, for equal flanges (Sxt = Sxc: tension flange yielding does not apply)."""
    aw = s.h * s.tw / (s.bf * s.tf)
    rt = s.bf / math.sqrt(12 * (s.ho / s.d + aw * s.h ** 2 / (6 * s.ho * s.d)))
    My, FL = Fy * s.Sx, 0.7 * Fy
    Mp = min(Fy * s.Zx, 1.6 * My)
    top = Mp / My
    Rpc = min(top - (top - 1) * (web.ratio - web.compact) / (web.slender - web.compact), top)
    x = s.J / (s.Sx * s.ho)
    Lp = 1.1 * rt * math.sqrt(E / Fy)
    Lr = 1.95 * rt * E / FL * math.sqrt(x) * math.sqrt(1 + math.sqrt(1 + 6.76 * (FL / E / x) ** 2))
    states = [("compression flange yielding", "506.4 (AISC F4)", PHI_B * Rpc * My)]
    if Lb > Lp:
        q = (Lb / rt) ** 2
        Mn = Cb * (Rpc * My - (Rpc * My - FL * s.Sx) * (Lb - Lp) / (Lr - Lp)) if Lb <= Lr else \
            Cb * math.pi ** 2 * E / q * math.sqrt(1 + 0.078 * x * q) * s.Sx
        states.append(("lateral-torsional buckling", "506.4 (AISC F4)", PHI_B * min(Mn, Rpc * My)))
    if flange.kind == "noncompact":
        states.append(("flange local buckling", "506.4 (AISC F4)", PHI_B * (
            Rpc * My - (Rpc * My - FL * s.Sx) * (flange.ratio - flange.compact) / (flange.slender - flange.compact))))
    elif flange.kind == "slender":
        states.append(("flange local buckling", "506.4 (AISC F4)", PHI_B * 0.9 * E * kc(s) * s.Sx / flange.ratio ** 2))
    return _least(states, Lp=Lp, Lr=Lr, Lb=Lb, Cb=Cb, Rpc=Rpc)


def _slender_web(s: Shape, Fy: float, Lb: float, Cb: float, flange: Element) -> Strength:
    """506.5, for equal flanges."""
    aw = min(s.h * s.tw / (s.bf * s.tf), 10.0)
    rt = s.bf / math.sqrt(12 * (s.ho / s.d + aw * s.h ** 2 / (6 * s.ho * s.d)))
    Rpg = min(1 - aw / (1200 + 300 * aw) * (s.h / s.tw - 5.7 * math.sqrt(E / Fy)), 1.0)
    Lp, Lr = 1.1 * rt * math.sqrt(E / Fy), math.pi * rt * math.sqrt(E / (0.7 * Fy))
    states = [("compression flange yielding", "506.5 (AISC F5)", PHI_B * Rpg * Fy * s.Sx)]
    if Lb > Lp:
        stress = Cb * (Fy - 0.3 * Fy * (Lb - Lp) / (Lr - Lp)) if Lb <= Lr else Cb * math.pi ** 2 * E / (Lb / rt) ** 2
        states.append(("lateral-torsional buckling", "506.5 (AISC F5)", PHI_B * Rpg * min(stress, Fy) * s.Sx))
    if flange.kind != "compact":
        stress = Fy - 0.3 * Fy * (flange.ratio - flange.compact) / (flange.slender - flange.compact) \
            if flange.kind == "noncompact" else 0.9 * E * kc(s) / flange.ratio ** 2
        states.append(("flange local buckling", "506.5 (AISC F5)", PHI_B * Rpg * stress * s.Sx))
    return _least(states, Lp=Lp, Lr=Lr, Lb=Lb, Cb=Cb, Rpg=Rpg)


def _box_flexure(s: Shape, Fy: float, Z: float, S: float, inertia: float, b: float, h: float, depth: float) -> Strength:
    """506.7: about the axis with the flat width ``b`` in compression and the flat sides ``h`` as webs."""
    r, t = math.sqrt(E / Fy), s.tf
    Mp, clause = Fy * Z, "506.7 (AISC F7)"
    states = [("yielding", clause, PHI_B * Mp)]
    if b / t > 1.40 * r:
        lost = (b - _be(b, t, Fy, 0.38)) * t                 # taken out of both flanges: the axis stays where it is
        Seff = 2 * (inertia - 2 * lost * ((depth - t) / 2) ** 2) / depth
        states.append(("flange local buckling", clause, PHI_B * Fy * max(Seff, 0.0)))
    elif b / t > 1.12 * r:
        states.append(("flange local buckling", clause, PHI_B * min(Mp - (Mp - Fy * S) * (3.57 * b / t / r - 4.0), Mp)))
    if h / t > 5.70 * r:
        return Strength(0.0, "web more slender than NSCP covers", clause, [("web too slender", clause, 0.0)])
    if h / t > 2.42 * r:
        states.append(("web local buckling", clause, PHI_B * min(Mp - (Mp - Fy * S) * (0.305 * h / t / r - 0.738), Mp)))
    return _least(states)


def _round_flexure(s: Shape, Fy: float) -> Strength:
    ratio, clause = s.d / s.tw, "506.8 (AISC F8)"
    if ratio >= TUBE * E / Fy:
        return Strength(0.0, "wall thinner than NSCP covers (D/t of 0.45 E/Fy)", clause, [("wall too thin", clause, 0.0)])
    states = [("yielding", clause, PHI_B * Fy * s.Zx)]
    if ratio > 0.31 * E / Fy:
        states.append(("local buckling", clause, PHI_B * 0.33 * E / ratio * s.Sx))
    elif ratio > 0.07 * E / Fy:
        states.append(("local buckling", clause, PHI_B * (0.021 * E / ratio + Fy) * s.Sx))
    return _least(states)


def minor_flexure(s: Shape, Fy: float) -> Strength:
    if s.kind == "round":
        return _round_flexure(s, Fy)
    if s.kind == "box":
        return _box_flexure(s, Fy, s.Zy, s.Sy, s.Iy, s.h, s.b, s.bf)
    flange, clause = flexural_elements(s, Fy, minor=True)[0], "506.6 (AISC F6)"
    Mp = min(Fy * s.Zy, 1.6 * Fy * s.Sy)
    states = [("yielding", clause, PHI_B * Mp)]
    if flange.kind == "noncompact":
        states.append(("flange local buckling", clause, PHI_B * (
            Mp - (Mp - 0.7 * Fy * s.Sy) * (flange.ratio - flange.compact) / (flange.slender - flange.compact))))
    elif flange.kind == "slender":
        states.append(("flange local buckling", clause, PHI_B * 0.69 * E / flange.ratio ** 2 * s.Sy))
    return _least(states)


# ---- shear: 507.2, 507.5 to 507.7 ----
def _cv(ratio: float, k: float, Fy: float) -> float:
    r = math.sqrt(k * E / Fy)
    if ratio <= 1.10 * r:
        return 1.0
    return 1.10 * r / ratio if ratio <= 1.37 * r else 1.51 * E * k / (ratio ** 2 * Fy)


def shear(s: Shape, Fy: float, Lv: float = 0.0, minor: bool = False) -> Strength:
    """Along the depth, or across it with ``minor``. No stiffeners. ``Lv``: from the most to the least shear, for tubes."""
    if s.kind == "round":
        ratio, clause = s.d / s.tw, "507.6 (AISC G6)"
        stress = 0.78 * E / ratio ** 1.5
        if Lv > 0:
            stress = max(stress, 1.60 * E / (math.sqrt(Lv / s.d) * ratio ** 1.25))
        return _least([("shear yielding or buckling", clause, PHI_V * min(stress, 0.6 * Fy) * s.A / 2)])
    if s.kind == "box":
        h = s.b if minor else s.h
        return _least([("shear", "507.5 (AISC G5)", PHI_V * 0.6 * Fy * 2 * h * s.tw * _cv(h / s.tw, 5.0, Fy))])
    if minor:
        cv = _cv(s.bf / (2 * s.tf), 1.2, Fy)
        return _least([("shear", "507.7 (AISC G7)", PHI_V * 0.6 * Fy * 2 * s.bf * s.tf * cv)])
    ratio, clause = s.h / s.tw, "507.2.1 (AISC G2.1)"
    if ratio >= MOST_SLENDER_WEB:
        return Strength(0.0, "web needs stiffeners (h/tw of 260)", clause, [("web needs stiffeners", clause, 0.0)])
    full = s.rolled and ratio <= 2.24 * math.sqrt(E / Fy)
    return _least([("shear", clause, (1.0 if full else PHI_V) * 0.6 * Fy * s.d * s.tw * (1.0 if full else _cv(ratio, 5.0, Fy)))])


# ---- torsion of tubes: 508.3.1 ----
def torsion(s: Shape, Fy: float, L: float = 0.0) -> Strength:
    clause = "508.3.1 (AISC H3.1)"
    if s.kind == "round":
        ratio = s.d / s.tw
        stress = 0.60 * E / ratio ** 1.5
        if L > 0:
            stress = max(stress, 1.23 * E / (math.sqrt(L / s.d) * ratio ** 1.25))
        C = min(math.pi * (s.d - s.tw) ** 2 * s.tw / 2, 2 * s.J / s.d)       # the lesser of the user note and J / (D/2)
        return _least([("torsion", clause, PHI_T * min(stress, 0.6 * Fy) * C)])
    if s.kind != "box":
        raise ValueError("508.3.1 is for tubes")
    ratio, r, t = max(s.h, s.b) / s.tw, math.sqrt(E / Fy), s.tw
    if ratio > MOST_SLENDER_WEB:
        return Strength(0.0, "wall more slender than NSCP covers", clause, [("wall too slender", clause, 0.0)])
    stress = 0.6 * Fy if ratio <= 2.45 * r else 0.6 * Fy * 2.45 * r / ratio if ratio <= 3.07 * r else \
        0.458 * math.pi ** 2 * E / ratio ** 2
    C = 2 * (s.bf - t) * (s.d - t) * t - 4.5 * (4 - math.pi) * t ** 3
    return _least([("torsion", clause, PHI_T * stress * C)])


# ---- combined: 508.1.1, 508.3.2 ----
def interaction(p: float, mx: float, my: float) -> float:
    """508.1.1 (AISC H1.1) from the three ratios of required to design strength."""
    return p + 8 / 9 * (mx + my) if p >= 0.2 else p / 2 + mx + my


def with_torsion(p: float, m: float, v: float, t: float) -> float:
    """508.3.2 (AISC H3.2) for tubes with a torsion of more than 0.20 Tc."""
    return p + m + (v + t) ** 2


def amplifier(s: Shape, P: float, L: float, Cm: float, minor: bool = False) -> float:
    """B1 of 503.2.1.2 for a compression ``P`` (positive); infinite past the Euler load."""
    if P <= 0 or L <= 0:
        return 1.0
    Pe = math.pi ** 2 * E * (s.Iy if minor else s.Ix) / L ** 2
    return max(Cm / (1 - P / Pe), 1.0) if P < Pe else math.inf
