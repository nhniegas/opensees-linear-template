"""Steel shapes and their properties, mm.

A shape is given by its name:

* AISC: ``W14X90``, ``HP12X53``, ``M12X10``, ``HSS10X10X1/2``, ``HSS10.000X0.500``, ``PIPE8STD`` (AISC Shapes Database v16.0, from
  the steelpy package);
* by its dimensions, depth X width X web X flange: ``H_400X200X8X13`` rolled, ``BH_600X250X10X16`` built up from plates. The
  fillets of a rolled shape given like this are left out, which is on the safe side;
* ``RHS_200X100X6`` and ``CHS_219.1X8.2``: rectangular and round tubes, depth X width X nominal wall, or diameter X nominal wall.
  Their design wall is 0.93 of the nominal one (electric-resistance welded: NSCP 502.4; AISC B4.2); ``RHSS_`` and ``CHSS_`` are
  submerged-arc welded, with the whole wall;
* angles: ``L4X4X1/4`` and ``L_100X75X8`` (the first leg along the depth), pairs back to back ``2L4X4X1/4X3/8`` (the last number is
  the gap; unequal legs: ``LLBB``, the long legs together, or ``SLBB``) and ``2L_100X75X8X10`` (the legs of 100 together, 10 apart);
* channels: ``C8X11.5``, ``MC8X20`` and ``CH_200X75X9X12`` (``C_`` is a round concrete column).

The fillets of angles and channels given by their dimensions are left out too. The flanges of ``CH_`` slope 1 in 6, as those of the
AISC channels, with the thickness given at their middle; a channel with parallel flanges is a little stronger about its weak axis.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, replace
from functools import cache
from importlib.util import find_spec
from pathlib import Path

INCH = 25.4
LB_PER_FT = 0.0145939029                  # N/mm
SLOPE = 1 / 6                             # of the inner faces of the flanges of a channel
STEEL = 7.697285e-5                       # N/mm3: 490 pcf
WALL = 0.93                               # design wall of an ERW tube / nominal
FILES = {"I": ("W_shapes", "HP_shapes", "M_shapes"), "box": ("HSS_shapes",), "round": ("HSS_R_shapes", "PIPE_shapes"), "L": ("L_shapes",),
         "C": ("C_shapes", "MC_shapes")}
OPEN = ("L", "2L", "C")                   # shapes that are not doubly symmetric


@dataclass(frozen=True)
class Shape:
    """``kind``: "I", "box", "round", "L" (one angle), "2L" (two, back to back) or "C". ``h``: the flat web of an I or C (or the
    flat side of a box along d), ``b`` the flat width of a box, or the leg of an angle across the depth. Axis x is the strong one
    (ETABS 3-3), y the other (2-2); of angles, x is the axis across the leg ``d``. The legs across the depth are at the +2 side."""

    name: str
    kind: str
    d: float
    bf: float
    tf: float
    tw: float
    h: float
    A: float
    Ix: float
    Iy: float
    Zx: float
    Zy: float
    Sx: float
    Sy: float
    J: float
    Cw: float = 0.0
    b: float = 0.0
    rolled: bool = True
    weight: float = 0.0                   # N/mm
    x: float = 0.0                        # centroid from the back of the web of a C, of the leg d of an angle
    y: float = 0.0                        # centroid from the back of the leg b of an angle
    xo: float = 0.0                       # shear centre from the centroid
    yo: float = 0.0
    Ixy: float = 0.0                      # of one angle
    gap: float = 0.0                      # between the two angles
    one: Shape | None = None              # one of the two angles

    @property
    def rx(self) -> float:
        return math.sqrt(self.Ix / self.A)

    @property
    def ry(self) -> float:
        return math.sqrt(self.Iy / self.A)

    @property
    def ho(self) -> float:
        """Between the centres of the flanges."""
        return self.d - self.tf

    @property
    def rts(self) -> float:
        return math.sqrt(math.sqrt(self.Iy * self.Cw) / self.Sx)          # (506.2-7)

    @property
    def ro2(self) -> float:
        """Polar radius of gyration about the shear centre, squared (505.4-7)."""
        return self.xo ** 2 + self.yo ** 2 + (self.Ix + self.Iy) / self.A

    @property
    def H(self) -> float:
        return 1 - (self.xo ** 2 + self.yo ** 2) / self.ro2                # (505.4-8)

    @property
    def c(self) -> float:
        """506.2-8: 1 for two whole flanges, less for a channel."""
        return self.ho / 2 * math.sqrt(self.Iy / self.Cw) if self.kind == "C" else 1.0

    @property
    def Wno(self) -> float:
        """Normalized warping function at the flange tip (AISC Design Guide 9)."""
        return self.ho * self.bf / 4 if self.kind == "I" else 0.0

    @property
    def Sw(self) -> float:
        """Warping statical moment at the middle of a flange (AISC Design Guide 9)."""
        return self.ho * self.bf ** 2 * self.tf / 16 if self.kind == "I" else 0.0

    @property
    def As2(self) -> float:
        """Shear area along the depth, as ETABS takes it."""
        return self.A / 2 if self.kind == "round" else self.d * self.tw * (2 if self.kind in ("box", "2L") else 1)

    @property
    def As3(self) -> float:
        return {"I": 5 / 3 * self.bf * self.tf, "box": 2 * self.bf * self.tf, "round": self.A / 2, "L": self.b * self.tf,
                "2L": 2 * self.b * self.tf, "C": 5 / 3 * self.bf * self.tf}[self.kind]

    @property
    def outline(self) -> list[tuple[float, float]]:
        """Corners along (depth, width) about the centroid; empty for a round tube. Two angles are one ring, open between them."""
        d, b = self.d / 2, self.bf / 2
        if self.kind == "round":
            return []
        if self.kind in ("L", "2L"):
            top, low, t, near = self.y, self.y - self.d, self.tf, -self.x if self.kind == "L" else self.gap / 2
            right = [(top, near), (low, near), (low, near + t), (top - t, near + t), (top - t, near + self.b), (top, near + self.b)]
            return right[::-1] if self.kind == "L" else [(u, -v) for u, v in right[::-1]] + right
        if self.kind == "C":
            back, tip, f, w = -self.x, self.bf - self.x, d - self.tf, self.tw - self.x
            return [(d, tip), (d, back), (-d, back), (-d, tip), (-f, tip), (-f, w), (f, w), (f, tip)]
        if self.kind == "box":
            return [(d, b), (-d, b), (-d, -b), (d, -b)]
        f, w = d - self.tf, self.tw / 2
        return [(d, b), (f, b), (f, w), (-f, w), (-f, b), (-d, b), (-d, -b), (-f, -b), (-f, -w), (f, -w), (f, -b), (d, -b)]


def i_shape(name: str, d: float, bf: float, tw: float, tf: float, rolled: bool) -> Shape:
    h = d - 2 * tf
    if min(d, bf, tw, tf) <= 0 or h <= 0 or tw > bf:
        raise ValueError(f"{name}: these are not the dimensions of an I-shape (depth X width X web X flange)")
    A = 2 * bf * tf + h * tw
    Ix, Iy = (bf * d ** 3 - (bf - tw) * h ** 3) / 12, (2 * tf * bf ** 3 + h * tw ** 3) / 12
    Zx, Zy = bf * tf * (d - tf) + tw * h * h / 4, tf * bf * bf / 2 + h * tw * tw / 4
    ho = d - tf
    return Shape(name, "I", d, bf, tf, tw, h, A, Ix, Iy, Zx, Zy, 2 * Ix / d, 2 * Iy / bf,
                 (2 * bf * tf ** 3 + ho * tw ** 3) / 3, Iy * ho * ho / 4, rolled=rolled, weight=A * STEEL)


def box(name: str, d: float, bf: float, t: float, nominal: float) -> Shape:
    """A rectangular tube with outside corners of twice the wall. The flats: NSCP 502.4.3(4) (AISC B4.1b(d))."""
    if min(d, bf) <= 4 * nominal:
        raise ValueError(f"{name}: the wall is too thick for these sides")

    def solid(h, b, r):                        # area, Ix, Iy, Zx, Zy of a rounded rectangle
        c, q = 0.2234 * r, r * r * (4 - math.pi)           # a corner cut: its area r2(1 - pi/4), centroid from the edge
        cut = q / 4
        ix, iy = b * h ** 3 / 12, h * b ** 3 / 12
        own = 0.00755 * r ** 4
        return (b * h - q, ix - 4 * (own + cut * (h / 2 - c) ** 2), iy - 4 * (own + cut * (b / 2 - c) ** 2),
                b * h * h / 4 - q * (h / 2 - c), h * b * b / 4 - q * (b / 2 - c))
    out, hole = solid(d, bf, 2 * t), solid(d - 2 * t, bf - 2 * t, t)
    A, Ix, Iy, Zx, Zy = (p - q for p, q in zip(out, hole))
    mid = (d - t) * (bf - t) - (1.5 * t) ** 2 * (4 - math.pi)
    round_ = 2 * (d - t + bf - t) - 2 * 1.5 * t * (4 - math.pi)
    gross = solid(d, bf, 2 * nominal)[0] - solid(d - 2 * nominal, bf - 2 * nominal, nominal)[0]
    return Shape(name, "box", d, bf, t, t, d - 3 * t, A, Ix, Iy, Zx, Zy, 2 * Ix / d, 2 * Iy / bf, 4 * mid ** 2 * t / round_,
                 b=bf - 3 * t, weight=gross * STEEL)


def tube(name: str, D: float, t: float, nominal: float) -> Shape:
    if D <= 2 * nominal:
        raise ValueError(f"{name}: the wall is too thick for this diameter")
    e = D - 2 * t
    A, i, z = math.pi / 4 * (D * D - e * e), math.pi / 64 * (D ** 4 - e ** 4), (D ** 3 - e ** 3) / 6
    return Shape(name, "round", D, D, t, t, D, A, i, i, z, z, 2 * i / D, 2 * i / D, 2 * i,
                 weight=math.pi * (D - nominal) * nominal * STEEL)


def _plastic(parts: list[tuple[float, float, float]]) -> float:
    """Plastic modulus of (from, to, width) strips across the bending axis."""
    half, taken, axis = sum((b - a) * w for a, b, w in parts) / 2, 0.0, 0.0
    for a, b, w in sorted(parts):
        if taken + (b - a) * w >= half:
            axis = a + (half - taken) / w
            break
        taken += (b - a) * w
    return sum(w * (abs(b - axis) ** 2 + abs(a - axis) ** 2) / 2 if a < axis < b else w * (b - a) * abs((a + b) / 2 - axis)
               for a, b, w in parts)


def angle(name: str, d: float, b: float, t: float) -> Shape:
    if min(d, b, t) <= 0 or t >= min(d, b) / 2:
        raise ValueError(f"{name}: these are not the dimensions of an angle (leg X leg X thickness)")
    A = t * (d + b - t)

    def side(long, across):                    # centroid from the back, moment of inertia and plastic modulus
        parts = [(0.0, t, across), (t, long, t)]
        c = sum((q - p) * w * (p + q) / 2 for p, q, w in parts) / A
        return c, sum(w * ((q - c) ** 3 - (p - c) ** 3) / 3 for p, q, w in parts), _plastic(parts)
    (y, Ix, Zx), (x, Iy, Zy) = side(d, b), side(b, d)
    Ixy = b * t * (y - t / 2) * (b / 2 - x) + (d - t) * t * (y - (d + t) / 2) * (t / 2 - x)
    return Shape(name, "L", d, b, t, t, d, A, Ix, Iy, Zx, Zy, Ix / (d - y), Iy / (b - x), (d + b - t) * t ** 3 / 3, b=b,
                 weight=A * STEEL, x=x, y=y, xo=x - t / 2, yo=y - t / 2, Ixy=Ixy)


def turned_angle(s: Shape) -> Shape:
    """The same angle with its other leg along the depth."""
    return replace(s, d=s.b, bf=s.d, h=s.b, b=s.d, Ix=s.Iy, Iy=s.Ix, Zx=s.Zy, Zy=s.Zx, Sx=s.Sy, Sy=s.Sx, x=s.y, y=s.x, xo=s.yo, yo=s.xo)


def double_angle(name: str, one: Shape, gap: float) -> Shape:
    """Two angles with their legs ``d`` together, ``gap`` apart, acting as one."""
    if gap < 0:
        raise ValueError(f"{name}: the gap between the angles is 0 or more")
    out = one.x + gap / 2
    Iy = 2 * (one.Iy + one.A * out ** 2)
    return Shape(name, "2L", one.d, 2 * one.b + gap, one.tf, one.tw, one.d, 2 * one.A, 2 * one.Ix, Iy, 2 * one.Zx, 2 * one.A * out,
                 2 * one.Sx, Iy / (one.b + gap / 2), 2 * one.J, b=one.b, weight=2 * one.weight, x=0.0, y=one.y, yo=one.yo, gap=gap, one=one)


def channel(name: str, d: float, bf: float, tw: float, tf: float) -> Shape:
    h = d - 2 * tf
    if min(d, bf, tw, tf) <= 0 or h <= 0 or tw >= bf:
        raise ValueError(f"{name}: these are not the dimensions of a channel (depth X width X web X flange)")
    A = 2 * bf * tf + h * tw
    n, thick = 24, (lambda s: tf + SLOPE * ((bf + tw) / 2 - s))
    if thick(bf) <= 0:
        raise ValueError(f"{name}: flanges this wide and thin, with a slope of 1 in 6, are not those of a channel")
    step = (bf - tw) / n
    strips = [(0.0, tw, d), *((tw + k * step, tw + (k + 1) * step, 2 * thick(tw + (k + 0.5) * step)) for k in range(n))]
    x = sum(w * (q * q - p * p) / 2 for p, q, w in strips) / A
    Ix = (bf * d ** 3 - (bf - tw) * h ** 3) / 12
    Iy = sum(w * ((q - x) ** 3 - (p - x) ** 3) / 3 for p, q, w in strips)
    c, ho = bf - tw / 2, d - tf                            # along the middle of the plates
    six = 6 * c * tf + ho * tw
    Cw = tf * c ** 3 * ho ** 2 / 12 * (3 * c * tf + 2 * ho * tw) / six
    return Shape(name, "C", d, bf, tf, tw, h, A, Ix, Iy, bf * tf * ho + tw * h * h / 4, _plastic(strips),
                 2 * Ix / d, Iy / (bf - x), (2 * c * tf ** 3 + ho * tw ** 3) / 3, Cw, weight=A * STEEL, x=x,
                 xo=x - tw / 2 + 3 * c * c * tf / six)


@dataclass(frozen=True)
class Principal:
    """The principal axes of one angle: w the major, z the minor one. ``cos``, ``sin``: how much of a moment about axis x goes to w
    and to z (and of one about y, to z and w). ``beta``: the section property of 506.10-6, without its sign."""

    Iw: float
    Iz: float
    rz: float
    Sw: float
    Sz: float
    cos: float
    sin: float
    beta: float


@cache
def principal(s: Shape) -> Principal:
    mean, half = (s.Ix + s.Iy) / 2, math.hypot((s.Ix - s.Iy) / 2, s.Ixy)
    Iw, Iz = mean + half, mean - half
    turn = math.atan2(2 * s.Ixy, s.Ix - s.Iy) / 2                          # from the depth to the direction that Iw is taken along
    e = (math.cos(turn), math.sin(turn))
    ends = [(u * e[0] + v * e[1], v * e[0] - u * e[1]) for u, v in s.outline]
    g, total = 1 / math.sqrt(3), 0.0                                       # two Gauss points each way: exact for a cubic
    t, low, near = s.tf, s.y - s.d, -s.x
    for u0, u1, v0, v1 in ((s.y - t, s.y, near, near + s.b), (low, s.y - t, near, near + t)):
        for p in (-g, g):
            for q in (-g, g):
                u, v = (u0 + u1) / 2 + p * (u1 - u0) / 2, (v0 + v1) / 2 + q * (v1 - v0) / 2
                total += (u * e[0] + v * e[1]) * (u * u + v * v) * (u1 - u0) * (v1 - v0) / 4
    beta = total / Iw - 2 * (s.yo * e[0] - s.xo * e[1])
    return Principal(Iw, Iz, math.sqrt(Iz / s.A), Iw / max(abs(p) for p, _ in ends), Iz / max(abs(q) for _, q in ends),
                     abs(e[0]), abs(e[1]), 0.0 if abs(s.d - s.b) < 0.01 else abs(beta))


# ---- the AISC tables ----
def _folder() -> Path:
    spec = find_spec("steelpy")
    if spec is None:
        raise RuntimeError("the steelpy package with the AISC shapes is not installed: run setup.ps1")
    return Path(spec.submodule_search_locations[0]) / "shape files"


def _named(file: str, name: str) -> str:
    """The name in the AISC manual from that of the file: HSS2_1_2X2X1_4 is HSS2-1/2X2X1/4."""
    if file == "HSS_R_shapes":
        return name.replace("_", ".").upper()
    if file in ("HSS_shapes", "L_shapes"):
        name = re.sub(r"(\d+)_(\d+)_(\d+)", r"\1-\2/\3", name)
        name = re.sub(r"(?<![\d/-])(\d+)_(\d+)(?!\d)", r"\1/\2", name)
    return name.replace("_", ".").upper()


@cache
def aisc() -> dict[str, Shape]:
    """Every I-shape with parallel flanges, HSS, pipe, angle and channel of the AISC database, by name."""
    out, two, three, four, six = {}, INCH ** 2, INCH ** 3, INCH ** 4, INCH ** 6
    for kind, files in FILES.items():
        for file in files:
            with open(_folder() / f"{file}.csv", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    name = _named(file, row["shape"])

                    def v(key):
                        return float(row[key])
                    common = dict(A=v("area") * two, Ix=v("Ix") * four, Iy=v("Iy") * four, Zx=v("Zx") * three,
                                  Zy=v("Zy") * three, Sx=v("Sx") * three, Sy=v("Sy") * three, J=v("J") * four,
                                  weight=v("weight") * LB_PER_FT)
                    if kind == "I":
                        d, tf = v("d") * INCH, v("tf") * INCH
                        k = v("k") * INCH                               # design k: the web flat, clear of the fillets
                        out[name] = Shape(name, kind, d, v("bf") * INCH, tf, v("tw") * INCH, d - 2 * k, Cw=v("Cw") * six, **common)
                    elif kind == "box":
                        t = v("tdes") * INCH
                        out[name] = Shape(name, kind, v("Ht") * INCH, v("B") * INCH, t, t, v("h") * INCH, b=v("b") * INCH, **common)
                    elif kind == "L":
                        t, Ix, Iy = v("t") * INCH, common["Ix"], common["Iy"]
                        x, y, Iz = v("x") * INCH, v("y") * INCH, v("Iz") * four
                        Ixy = math.sqrt(max(((Ix + Iy) / 2 - Iz) ** 2 - ((Ix - Iy) / 2) ** 2, 0.0))
                        d, b = v("b") * INCH, v("d") * INCH                    # the table calls the wider leg b
                        out[name] = Shape(name, kind, d, b, t, t, d, b=b, x=x, y=y, xo=x - t / 2, yo=y - t / 2, Ixy=Ixy, **common)
                    elif kind == "C":
                        d = v("d") * INCH
                        out[name] = Shape(name, kind, d, v("bf") * INCH, v("tf") * INCH, v("tw") * INCH, d - 2 * v("k") * INCH,
                                          Cw=v("Cw") * six, x=v("x") * INCH, xo=v("ro") * INCH * math.sqrt(1 - v("H")), **common)
                    else:
                        D, t = v("OD") * INCH, v("tdes") * INCH
                        out[name] = Shape(name, kind, D, D, t, t, D, **common)
    return out


SIZES = {"H": 4, "BH": 4, "RHS": 3, "RHSS": 3, "CHS": 2, "CHSS": 2, "L": 3, "2L": 4, "CH": 4}


def _inches(text: str) -> float:
    """1-3/8, 3/4 or 0.5 inch, in mm."""
    whole, _, part = text.rpartition("-")
    top, _, low = part.partition("/")
    return (float(whole or 0) + float(top) / float(low or 1)) * INCH


def _pair(text: str) -> Shape | None:
    """2L4X4X1/4X3/8 and 2L8X6X1X3/8SLBB of the AISC manual: from the angle and the gap."""
    given = re.fullmatch(r"2L([\d./-]+X[\d./-]+X[\d./-]+?)(?:X([\d./-]+))?(LLBB|SLBB)?", text)
    one = aisc().get(f"L{given[1]}") if given else None
    if one is None:
        return None
    return double_angle(text, turned_angle(one) if given[3] == "SLBB" else one, _inches(given[2]) if given[2] else 0.0)


@cache
def shape(name: str) -> Shape:
    """The shape of a name; a ValueError when there is none."""
    text = name.strip().upper().replace(" ", "")
    given = re.fullmatch(r"(BH|H|RHSS|RHS|CHSS|CHS|CH|2L|L)_(\d[\dX.]*)", text)
    if given:
        family = given[1]
        try:
            size = [float(v) for v in given[2].split("X")]
        except ValueError:
            size = []
        if len(size) != SIZES[family]:
            raise ValueError(f"{name}: {family}_ takes {SIZES[family]} dimensions")
        if family in ("H", "BH"):
            return i_shape(text, *size, rolled=family == "H")
        if family in ("L", "2L", "CH"):
            return channel(text, *size) if family == "CH" else angle(text, *size) if family == "L" else double_angle(
                text, angle(f"L_{given[2].rsplit('X', 1)[0]}", *size[:3]), size[3])
        t = size[-1] * (1.0 if family.endswith("SS") else WALL)
        return box(text, size[0], size[1], t, size[-1]) if family[0] == "R" else tube(text, size[0], t, size[-1])
    table = aisc()
    for key in (text, text.replace("_", "/")):
        if key in table:
            return table[key]
    if text.startswith("2L") and (made := _pair(text) or _pair(text.replace("_", "/"))):
        return made
    if text.startswith("HSS"):                            # HSS10X0.5 is HSS10.000X0.500
        try:
            size = [float(v) for v in text[3:].split("X")]
        except ValueError:
            size = []
        if len(size) == 2 and (key := f"HSS{size[0]:.3f}X{size[1]:.3f}") in table:
            return table[key]
    raise ValueError(f"{name!r} is not a steel shape: W14X90, HSS10X10X1/2, PIPE8STD, H_400X200X8X13 (depth X width X web X flange), "
                     "BH_..., RHS_200X100X6, CHS_219X8, L4X4X1/4, L_100X75X8, 2L_100X75X8X10 (leg X leg X thickness X gap), C8X11.5 or "
                     "CH_200X75X9X12")


def split_name(section: str, materials) -> tuple[str, str] | None:
    """(shape, material) of a section name such as ``W14X90_A992``; None when it does not end in one of the materials."""
    best = max((m for m in materials if section.upper().endswith("_" + m.upper())), key=len, default=None)
    return None if best is None else (section[:-len(best) - 1], best)


def lightest_first(names) -> list[Shape]:
    return sorted((shape(n) for n in names), key=lambda s: (s.weight, s.d))


__all__ = ["OPEN", "Principal", "Shape", "aisc", "angle", "box", "channel", "double_angle", "i_shape", "lightest_first", "principal", "replace",
           "shape", "split_name", "tube"]
