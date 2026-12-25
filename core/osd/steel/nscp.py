"""Strength of steel members to NSCP 2015 chapter 5, LRFD. N, mm, MPa.

Doubly symmetric I-shapes (rolled and built up), rectangular and round tubes, channels, single angles and pairs of angles back to
back. Every function returns a ``Strength``: the governing design strength, and all the limit states it was taken from with their
clauses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from osd.steel.shapes import COLD, OPEN, Shape, principal

E = 200000.0                          # 502, 505.3
G = 77200.0                           # 505.4
PHI_C = PHI_B = PHI_T = 0.90          # 505.1, 506.1, 504.2; torsion 508.3.1
PHI_V = 0.90                          # 507.1; 1.00 for the webs of most rolled I-shapes (507.2.1)
PHI_RUPTURE = 0.75
MOST_SLENDER_WEB = 260.0              # 507.2.1: h/tw of an unstiffened web, beyond which it needs stiffeners
LEG_RATIO = 1.7                       # 505.5: the most unequal legs of an angle that its slenderness ratios are for
MOST_ANGLE = 200.0                    # 505.5-2: the largest KL/r of one angle
STITCH = 0.75                         # 505.6.2: slenderness of one angle between its connectors / that of the pair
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


def outstand(s: Shape) -> float:
    """Width / thickness of a flange: half of that of an I, the whole one of a channel (502.4.1)."""
    return s.bf / s.tf if s.kind == "C" else s.bf / (2 * s.tf)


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
    if s.kind in ("L", "2L"):
        return [Element("leg", max(s.d, s.b) / s.tf, 0.54 * r, 0.91 * r)]
    outer = 1.0 * r if s.rolled else 0.95 * math.sqrt(kc(s) * E / (0.7 * Fy))
    flange = Element("flange", outstand(s), 0.38 * r, outer)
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
    if s.kind == "2L" and s.gap == 0:                         # in contact: case 3 for the outstanding legs
        return [e("outstanding leg", s.b / s.tf, 0.56 * r), e("leg", s.d / s.tf, 0.45 * r)]
    if s.kind in ("L", "2L"):
        return [e("leg", max(s.d, s.b) / s.tf, 0.45 * r)]
    return [e("flange", outstand(s), 0.56 * r if s.rolled else 0.64 * math.sqrt(kc(s) * E / Fy)),
            e("web", s.h / s.tw, 1.49 * r)]


# ---- tension: 504.2 ----
def tension(s: Shape, Fy: float, Fu: float, net: float = 1.0) -> Strength:
    """``net``: effective net area / gross area, 1.0 for welded ends without holes."""
    return _least([("yielding", "504.2 (AISC D2)", PHI_T * Fy * s.A), ("rupture", "504.2 (AISC D2)", PHI_RUPTURE * Fu * net * s.A)])


# ---- compression: 505.3, 505.4, 505.7 ----
def _fcr(Fe: float, Fy: float, Q: float = 1.0) -> float:
    return Q * 0.658 ** (Q * Fy / Fe) * Fy if Fe >= 0.44 * Q * Fy else 0.877 * Fe


def _qs(s: Shape, Fy: float) -> float:
    """505.7.1: the outstanding flanges of an I-shape or channel, the legs of angles."""
    r = math.sqrt(E / Fy)

    def flange(ratio):                                                                # (505.7-4 to 505.7-6)
        if ratio <= 0.56 * r:
            return 1.0
        return 1.415 - 0.74 * ratio / r if ratio < 1.03 * r else 0.69 * E / (Fy * ratio ** 2)

    def leg(ratio):                                                                   # (505.7-10 to 505.7-12)
        if ratio <= 0.45 * r:
            return 1.0
        return 1.34 - 0.76 * ratio / r if ratio <= 0.91 * r else 0.53 * E / (Fy * ratio ** 2)
    if s.kind in ("L", "2L"):
        return min(flange(s.b / s.tf), leg(s.d / s.tf)) if s.kind == "2L" and s.gap == 0 else leg(max(s.d, s.b) / s.tf)
    if s.rolled:
        return flange(outstand(s))
    ratio = outstand(s)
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


def connectors(s: Shape, Lx: float, Ly: float, length: float, share: float = STITCH, least: int = 0) -> tuple[int, float]:
    """(number, spacing) of the connectors between the ends of a pair of angles over ``length``, so that one angle between two of them
    is at most ``share`` as slender as the pair (505.6.2; 526.2.5: 0.4 for special braced frames) and at most L/r of 300 (504.4)."""
    one = principal(s.one)
    most = min(share * max(Lx / s.rx, Ly / s.ry), 300.0) * one.rz
    n = max(math.ceil(length / max(most, 1.0) - 1e-6) - 1, least)
    return n, length / (n + 1)


def built_up(s: Shape, KLr: float, a: float, welded: bool = True) -> float:
    """Slenderness of a pair of angles about its axis of symmetry with connectors ``a`` apart (505.6-1, 505.6-2)."""
    if not welded:
        return math.hypot(KLr, a / principal(s.one).rz)
    ratio = (2 * s.one.x + s.gap) / (2 * s.one.ry)
    return math.sqrt(KLr ** 2 + 0.82 * ratio ** 2 / (1 + ratio ** 2) * (a / s.one.ry) ** 2)


def one_leg(s: Shape, L: float, leg: str = "long") -> float:
    """KL/r of one angle held at its ends by one leg, as a web of a plane truss or a member by itself: 505.5(1). The
    eccentricity of its ends is in this ratio. ``leg``: which one is connected.
    For legs of less than 1 to ``LEG_RATIO`` and up to ``MOST_ANGLE``: the caller checks both."""
    long, short, rz = max(s.d, s.b), min(s.d, s.b), principal(s).rz
    along_long, along_short = (s.ry, s.rx) if s.d >= s.b else (s.rx, s.ry)            # radius about the axis parallel to that leg
    r = along_long if leg == "long" else along_short
    ratio = L / r
    KLr = 72 + 0.75 * ratio if ratio <= 80 else 32 + 1.25 * ratio
    if leg != "long" and long > short * 1.001:
        KLr = max(KLr + 4 * ((long / short) ** 2 - 1), 0.95 * L / rz)
    return KLr


def _together(Fa: float, Fz: float, H: float) -> float:
    """Flexural-torsional buckling of a section with one axis of symmetry, from its two parts (505.4-2, 505.4-5)."""
    return (Fa + Fz) / (2 * H) * (1 - math.sqrt(max(1 - 4 * Fa * Fz * H / (Fa + Fz) ** 2, 0.0)))


def _pair_compression(s: Shape, Fy: float, Lx: float, Ly: float, a: float | None, welded: bool) -> Strength:
    x, y = max(Lx / s.rx, 1e-6), max(Ly / s.ry, 1e-6)
    ym = built_up(s, y, max(Lx, Ly) if a is None else a, welded)
    Fex, Fey, Fez = math.pi ** 2 * E / x ** 2, math.pi ** 2 * E / ym ** 2, G * s.J / (s.A * s.ro2)
    slender = [e.name for e in compression_elements(s, Fy) if e.kind == "slender"]
    both = _together(Fey, Fez, s.H)
    if slender:
        Q, tail = _qs(s, Fy), f", slender {' and '.join(slender)}"
        states = [("flexural buckling about x" + tail, "505.7 (AISC E7)", PHI_C * _fcr(Fex, Fy, Q) * s.A),
                  ("flexural-torsional buckling" + tail, "505.7 (AISC E7)", PHI_C * _fcr(both, Fy, Q) * s.A)]
    else:
        states = [("flexural buckling about x", "505.3 (AISC E3)", PHI_C * _fcr(Fex, Fy) * s.A),
                  ("flexural-torsional buckling", "505.4 (AISC E4)", PHI_C * _together(_fcr(Fey, Fy), Fez, s.H) * s.A)]
    return _least(states, KLr=max(x, ym), KLr_x=x, KLr_y=y, KLr_m=ym, slender=slender, Fe=min(Fex, both))


def _angle_compression(s: Shape, Fy: float, Lx: float, Ly: float, leg: str) -> Strength:
    if leg:
        KLr = one_leg(s, max(Lx, Ly), leg)
        name, clause = f"flexural buckling, connected by the {leg} leg", "505.5 (AISC E5)"
    else:
        KLr, name, clause = max(max(Lx, Ly) / principal(s).rz, 1e-6), "flexural buckling about z", "505.3 (AISC E3)"
    slender = [e.name for e in compression_elements(s, Fy) if e.kind == "slender"]
    Fe = math.pi ** 2 * E / KLr ** 2
    stress = _fcr(Fe, Fy, _qs(s, Fy) if slender else 1.0)
    if slender:
        name, clause = f"{name}, slender leg", "505.5, 505.7 (AISC E5, E7)" if leg else "505.7 (AISC E7)"
    return _least([(name, clause, PHI_C * stress * s.A)], KLr=KLr, KLr_x=Lx / s.rx, KLr_y=Ly / s.ry, slender=slender, Fe=Fe)


def compression(s: Shape, Fy: float, Lx: float, Ly: float, Lz: float | None = None, a: float | None = None, welded: bool = True,
                leg: str = "") -> Strength:
    """``Lx``, ``Ly``, ``Lz``: K L about the strong axis, the weak axis and for twisting. A pair of angles: ``a`` between its
    connectors (none: at the ends only), ``welded`` or pretensioned, or snug-tight. One angle: ``leg``, long or short, is the one
    its ends are connected by; without it, it is loaded through its centroid."""
    if s.kind == "2L":
        return _pair_compression(s, Fy, Lx, Ly, a, welded)
    if s.kind == "L":
        return _angle_compression(s, Fy, Lx, Ly, leg)
    ratios = {"x": Lx / s.rx, "y": Ly / s.ry}
    axis = max(ratios, key=ratios.get)
    slenderness = max(ratios[axis], 1e-6)
    stresses = {f"flexural buckling about {axis}": math.pi ** 2 * E / slenderness ** 2}
    if s.kind == "I":
        twist = math.pi ** 2 * E * s.Cw / max(Ly if Lz is None else Lz, 1e-3) ** 2 + G * s.J
        stresses["torsional buckling"] = twist / (s.Ix + s.Iy)                        # (505.4-4)
    if s.kind == "C":                                                                 # symmetric about x
        Fez = (math.pi ** 2 * E * s.Cw / max(Ly if Lz is None else Lz, 1e-3) ** 2 + G * s.J) / (s.A * s.ro2)      # (505.4-11)
        stresses["flexural-torsional buckling"] = _together(math.pi ** 2 * E / max(ratios["x"], 1e-6) ** 2, Fez, s.H)
    elements = compression_elements(s, Fy)
    slender = [e.name for e in elements if e.kind == "slender"]
    if s.kind == "round" and s.d / s.tw >= TUBE * E / Fy:
        return Strength(0.0, "wall thinner than NSCP covers (D/t of 0.45 E/Fy)", "505.7 (AISC E7)", [("wall too thin", "505.7", 0.0)])
    states = []
    for name, Fe in stresses.items():
        clause = "505.4 (AISC E4)" if "tors" in name else "505.3 (AISC E3)"
        if not slender:
            stress = _fcr(Fe, Fy)
        else:
            clause = "505.7 (AISC E7)"
            if s.kind == "round":
                Q = 0.038 * E / (Fy * s.d / s.tw) + 2 / 3
            else:
                Qs = _qs(s, Fy) if s.kind in ("I", "C") else 1.0
                Q = Qs * _qa(s, Fy, _fcr(Fe, Fy))
            stress = _fcr(Fe, Fy, Q)
        states.append((name + (f", slender {' and '.join(slender)}" if slender else ""), clause, PHI_C * stress * s.A))
    return _least(states, KLr=slenderness, KLr_x=ratios["x"], KLr_y=ratios["y"], slender=slender, Fe=min(stresses.values()))


# ---- flexure: 506.2 to 506.8 ----
def lateral_limits(s: Shape, Fy: float) -> tuple[float, float]:
    """Lp and Lr of an I-shape or channel with a compact web (506.2-5, 506.2-6)."""
    Lp = 1.76 * s.ry * math.sqrt(E / Fy)
    x = s.J * s.c / (s.Sx * s.ho)
    Lr = 1.95 * s.rts * E / (0.7 * Fy) * math.sqrt(x) * math.sqrt(1 + math.sqrt(1 + 6.76 * (0.7 * Fy / E / x) ** 2))
    return Lp, Lr


def elastic_ltb(s: Shape, Lb: float, Cb: float = 1.0) -> float:
    """Elastic lateral-torsional buckling stress (506.2-4)."""
    q = (max(Lb, 1.0) / s.rts) ** 2
    return Cb * math.pi ** 2 * E / q * math.sqrt(1 + 0.078 * s.J * s.c / (s.Sx * s.ho) * q)


def flexure(s: Shape, Fy: float, Lb: float = 0.0, Cb: float = 1.0, tip: bool = False) -> Strength:
    """About the strong axis; ``Lb``: between the points where the compression flange is held or the section cannot twist. A pair of
    angles bends about the axis across its legs ``d``; ``tip``: with their tips in compression."""
    if s.kind == "2L":
        return _pair_flexure(s, Fy, Lb, tip)
    if s.kind == "L":
        return angle_flexure(s, Fy, Lb)[0]
    if s.kind == "round":
        return _round_flexure(s, Fy)
    if s.kind == "box":
        return _box_flexure(s, Fy, s.Zx, s.Sx, s.Ix, s.b, s.h, s.d)
    flange, web = flexural_elements(s, Fy)
    if s.kind == "C" and web.kind != "compact":
        return Strength(0.0, "web of a channel that is not compact, which NSCP does not cover", "506.2 (AISC F2)", [("web not compact", "506.2", 0.0)])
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


def _pair_flexure(s: Shape, Fy: float, Lb: float, tip: bool) -> Strength:
    """506.9, a pair of angles bent in its plane of symmetry. For the legs back to back with their tips in compression NSCP gives no
    local buckling here: that of one angle is taken (506.10.3), as AISC 360-16 F9.4 does."""
    clause, My, r = "506.9 (AISC F9)", Fy * s.Sx, math.sqrt(E / Fy)
    states = [("yielding", clause, PHI_B * (My if tip else min(Fy * s.Zx, 1.6 * My)))]
    if Lb > 0:
        B = (-1 if tip else 1) * 2.3 * s.d / Lb * math.sqrt(s.Iy / s.J)                               # (506.9-5)
        states.append(("lateral-torsional buckling", clause, PHI_B * math.pi * math.sqrt(E * s.Iy * G * s.J) / Lb * (B + math.sqrt(1 + B * B))))
    if tip:
        leg = s.d / s.tw
        if leg > 0.54 * r:
            states.append(("leg local buckling", "506.10.3 (AISC F9.4, F10.3)", PHI_B * s.Sx * _leg(leg, Fy)))
    elif s.b / s.tf > 0.38 * r:
        leg = s.b / s.tf
        stress = Fy * (1.19 - 0.50 * leg / r) if leg <= 1.0 * r else 0.69 * E / leg ** 2              # (506.9-7, 506.9-8)
        states.append(("flange local buckling", clause, PHI_B * stress * s.Ix / s.y))
    return _least(states, Lb=Lb, Cb=1.0)


def _leg(ratio: float, Fy: float) -> float:
    """506.10.3: the stress Mn / Sc of a leg whose toe is in compression, noncompact or slender."""
    r = math.sqrt(E / Fy)
    return Fy * (2.43 - 1.72 * ratio / r) if ratio <= 0.91 * r else 0.71 * E / ratio ** 2


def angle_flexure(s: Shape, Fy: float, Lb: float) -> tuple[Strength, Strength]:
    """506.10, one angle about its major and its minor principal axis, w and z. Cb = 1.0, and the long leg taken in compression."""
    p, clause, leg = principal(s), "506.10 (AISC F10)", flexural_elements(s, Fy)[0]
    out = []
    for S, major in ((p.Sw, True), (p.Sz, False)):
        My = Fy * S
        states = [("yielding", clause, PHI_B * 1.5 * My)]
        if major and Lb > 0:
            if abs(s.d - s.b) < 0.01:
                Me = 0.46 * E * s.b ** 2 * s.tf ** 2 / Lb                                             # (506.10-5)
            else:
                Me = 4.9 * E * p.Iz / Lb ** 2 * (math.sqrt(p.beta ** 2 + 0.052 * (Lb * s.tf / p.rz) ** 2) - p.beta)   # (506.10-6)
            Mn = (0.92 - 0.17 * Me / My) * Me if Me <= My else min(1.92 - 1.17 * math.sqrt(My / Me), 1.5) * My
            states.append(("lateral-torsional buckling", clause, PHI_B * Mn))
        if leg.kind != "compact":
            states.append(("leg local buckling", clause, PHI_B * _leg(leg.ratio, Fy) * S))
        out.append(_least(states, Lb=Lb, Cb=1.0))
    return out[0], out[1]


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


def minor_flexure(s: Shape, Fy: float, Lb: float = 0.0) -> Strength:
    """About the weak axis. ``Lb`` counts for angles only: a pair may be stiffer this way than the other."""
    if s.kind == "L":
        return angle_flexure(s, Fy, Lb)[1]
    if s.kind == "2L":                                       # not in the plane of symmetry: 506.12, the first yield
        clause, leg = "506.12 (AISC F12)", s.b / s.tf
        states = [("yielding", clause, PHI_B * Fy * s.Sy)]
        if s.Iy > s.Ix and Lb > 0:
            states.append(("lateral-torsional buckling", clause, PHI_B * math.pi / Lb * math.sqrt(E * s.Ix * G * s.J)))
        if leg > 0.54 * math.sqrt(E / Fy):
            states.append(("leg local buckling", clause, PHI_B * _leg(leg, Fy) * s.Sy))
        return _least(states)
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
    if s.kind in ("L", "2L"):
        area = (s.b if minor else s.d) * s.tf * (2 if s.kind == "2L" else 1)
        return _least([("shear", "507.4 (AISC G4)", PHI_V * 0.6 * Fy * area)])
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
        cv = _cv(outstand(s), 1.2, Fy)
        return _least([("shear", "507.7 (AISC G7)", PHI_V * 0.6 * Fy * 2 * s.bf * s.tf * cv)])
    ratio, clause = s.h / s.tw, "507.2.1 (AISC G2.1)"
    if ratio >= MOST_SLENDER_WEB:
        return Strength(0.0, "web needs stiffeners (h/tw of 260)", clause, [("web needs stiffeners", clause, 0.0)])
    full = s.kind == "I" and s.rolled and ratio <= 2.24 * math.sqrt(E / Fy)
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


def plain_torsion(s: Shape) -> float:
    """Shear stress under a torque of 1 in an open section that does not take it by warping."""
    if s.kind not in (*OPEN, *COLD):
        raise ValueError("for angles, channels and cold-formed shapes")
    return max(s.tf, s.tw) / s.J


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
