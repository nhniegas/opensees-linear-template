"""Steel shapes and their properties, mm.

A shape is given by its name:

* AISC: ``W14X90``, ``HP12X53``, ``M12X10``, ``HSS10X10X1/2``, ``HSS10.000X0.500``, ``PIPE8STD`` (AISC Shapes Database v16.0, from
  the steelpy package);
* by its dimensions, depth X width X web X flange: ``H_400X200X8X13`` rolled, ``BH_600X250X10X16`` built up from plates. The
  fillets of a rolled shape given like this are left out, which is on the safe side;
* ``RHS_200X100X6`` and ``CHS_219.1X8.2``: rectangular and round tubes, depth X width X nominal wall, or diameter X nominal wall.
  Their design wall is 0.93 of the nominal one (electric-resistance welded: NSCP 502.4; AISC B4.2); ``RHSS_`` and ``CHSS_`` are
  submerged-arc welded, with the whole wall.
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
STEEL = 7.697285e-5                       # N/mm3: 490 pcf
WALL = 0.93                               # design wall of an ERW tube / nominal
FILES = {"I": ("W_shapes", "HP_shapes", "M_shapes"), "box": ("HSS_shapes",), "round": ("HSS_R_shapes", "PIPE_shapes")}


@dataclass(frozen=True)
class Shape:
    """``kind``: "I", "box" or "round". ``h``: the flat web of an I (or the flat side of a box along d), ``b`` the flat
    width of a box. Axis x is the strong one (ETABS 3-3), y the other (2-2)."""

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
        return self.A / 2 if self.kind == "round" else self.d * self.tw * (2 if self.kind == "box" else 1)

    @property
    def As3(self) -> float:
        return {"I": 5 / 3 * self.bf * self.tf, "box": 2 * self.bf * self.tf, "round": self.A / 2}[self.kind]

    @property
    def outline(self) -> list[tuple[float, float]]:
        """Corners along (depth, width) about the centre; empty for a round tube."""
        d, b = self.d / 2, self.bf / 2
        if self.kind == "round":
            return []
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
    if file == "HSS_shapes":
        name = re.sub(r"(\d+)_(\d+)_(\d+)", r"\1-\2/\3", name)
        name = re.sub(r"(?<![\d/-])(\d+)_(\d+)(?!\d)", r"\1/\2", name)
    return name.replace("_", ".").upper()


@cache
def aisc() -> dict[str, Shape]:
    """Every I-shape with parallel flanges, HSS and pipe of the AISC database, by name."""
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
                    else:
                        D, t = v("OD") * INCH, v("tdes") * INCH
                        out[name] = Shape(name, kind, D, D, t, t, D, **common)
    return out


SIZES = {"H": 4, "BH": 4, "RHS": 3, "RHSS": 3, "CHS": 2, "CHSS": 2}


@cache
def shape(name: str) -> Shape:
    """The shape of a name; a ValueError when there is none."""
    text = name.strip().upper().replace(" ", "")
    given = re.fullmatch(r"(BH|H|RHSS|RHS|CHSS|CHS)_(\d[\dX.]*)", text)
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
        t = size[-1] * (1.0 if family.endswith("SS") else WALL)
        return box(text, size[0], size[1], t, size[-1]) if family[0] == "R" else tube(text, size[0], t, size[-1])
    table = aisc()
    for key in (text, text.replace("_", "/")):
        if key in table:
            return table[key]
    if text.startswith("HSS"):                            # HSS10X0.5 is HSS10.000X0.500
        try:
            size = [float(v) for v in text[3:].split("X")]
        except ValueError:
            size = []
        if len(size) == 2 and (key := f"HSS{size[0]:.3f}X{size[1]:.3f}") in table:
            return table[key]
    raise ValueError(f"{name!r} is not a steel shape: W14X90, HSS10X10X1/2, PIPE8STD, H_400X200X8X13 (depth X width X web X flange), "
                     "BH_..., RHS_200X100X6 or CHS_219X8")


def split_name(section: str, materials) -> tuple[str, str] | None:
    """(shape, material) of a section name such as ``W14X90_A992``; None when it does not end in one of the materials."""
    best = max((m for m in materials if section.upper().endswith("_" + m.upper())), key=len, default=None)
    return None if best is None else (section[:-len(best) - 1], best)


def lightest_first(names) -> list[Shape]:
    return sorted((shape(n) for n in names), key=lambda s: (s.weight, s.d))


__all__ = ["Shape", "aisc", "box", "i_shape", "lightest_first", "replace", "shape", "split_name", "tube"]
