"""The building as data: what ``job/model.py`` fills and everything else reads.

Units N, mm, MPa (t for mass) and the ETABS local axes, so results compare directly:
local 1 along the member (I to J, columns upward); beams 2 up; columns 2 along +X turned by
``angle``. ``depth`` is the size along local 2, ``width`` along local 3.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from osd.model import curve
from osd.model.truss import Truss, layout
from osd.steel import shapes

G = 9806.65          # mm/s2, the value ETABS uses for mass from weight


@dataclass
class Story:
    name: str
    elevation: float


@dataclass
class Material:
    name: str
    fc: float
    E: float
    nu: float = 0.2
    weight: float = 2.3563121e-5      # N/mm3

    @property
    def Gs(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))


@dataclass
class Steel:
    """Structural steel: NSCP chapter 5 takes E as 200 000 MPa."""

    name: str
    fy: float
    fu: float
    E: float = 200000.0
    nu: float = 0.3
    weight: float = shapes.STEEL      # N/mm3
    ry: float | None = None           # expected yield / Fy and tensile / Fu (NSCP Table 519-1); None: read from the
    rt: float | None = None           # name of the steel and the shape (osd.steel.seismic.expected)
    steel = True

    @property
    def Gs(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))


@dataclass
class Section:
    """A solid rectangular (width x depth) or circular (depth = diameter) section."""

    name: str
    material: str
    width: float
    depth: float
    circular: bool = False
    fy: float = 414.0
    fys: float = 414.0
    cover: float = 40.0
    steel = False

    @property
    def size(self) -> str:
        return f"{self.depth:.0f} dia." if self.circular else f"{self.width:.0f} x {self.depth:.0f}"

    @property
    def area(self) -> float:
        return math.pi * self.depth ** 2 / 4 if self.circular else self.width * self.depth

    @property
    def i33(self) -> float:
        return math.pi * self.depth ** 4 / 64 if self.circular else self.width * self.depth ** 3 / 12

    @property
    def i22(self) -> float:
        return self.i33 if self.circular else self.depth * self.width ** 3 / 12

    @property
    def shear_area(self) -> float:
        return self.area * (0.9 if self.circular else 5.0 / 6.0)

    @property
    def shear_areas(self) -> tuple[float, float]:
        """Along local 2 and along local 3."""
        return self.shear_area, self.shear_area

    def line_weight(self, material) -> float:
        """N/mm."""
        return self.area * material.weight

    @property
    def j(self) -> float:
        if self.circular:
            return 2 * self.i33
        a, b = max(self.width, self.depth), min(self.width, self.depth)
        return a * b ** 3 * (1 / 3 - 0.21 * b / a * (1 - (b / a) ** 4 / 12))


@dataclass
class SteelSection:
    """A steel shape, its depth along local 2. Its name says shape and steel: ``W14X90_A992``."""

    name: str
    material: str
    shape: shapes.Shape
    steel = True

    @property
    def size(self) -> str:
        return self.shape.name

    width = property(lambda self: self.shape.bf)
    depth = property(lambda self: self.shape.d)
    circular = property(lambda self: self.shape.kind == "round")
    area = property(lambda self: self.shape.A)
    i33 = property(lambda self: self.shape.Ix)
    i22 = property(lambda self: self.shape.Iy)
    j = property(lambda self: self.shape.J)
    shear_areas = property(lambda self: (self.shape.As2, self.shape.As3))

    def line_weight(self, material) -> float:
        """N/mm: a tube weighs with its nominal wall, not with its design wall."""
        return self.shape.weight * material.weight / shapes.STEEL


@dataclass
class Frame:
    """A beam, column or brace between two joints (x, y, z). ``story`` is the ETABS story:
    the level of a beam, the level at the top of a column or brace."""

    name: str
    kind: str                         # "beam", "column" or "brace"
    story: str
    i: tuple[float, float, float]
    j: tuple[float, float, float]
    section: str
    angle: float = 0.0
    mods: dict[str, float] = field(default_factory=dict)   # A, J, I22, I33, V2, V3, W
    release_i: str = ""               # of "T M2 M3"
    release_j: str = ""
    rigid_zone: float = 0.5
    cardinal: int = 10                # 8 = top centre; stiffness is not transformed
    joined: bool = True               # False: joined to others at its two ends only, whatever crosses it
    path: list[tuple[float, float, float]] = field(default_factory=list)   # the joints of a curve between i and j
    truss: str = ""                   # the truss it belongs to, and as what: top, bottom (chords), web or post
    part: str = ""

    @property
    def called(self) -> str:
        """What it is called in tables: beam, column, brace, truss chord or truss web."""
        return self.kind if not self.truss else "truss chord" if self.chord else "truss web"

    @property
    def chord(self) -> bool:
        return self.part in ("top", "bottom")

    @property
    def points(self) -> list[tuple[float, float, float]]:
        return [self.i, *self.path, self.j]

    @property
    def length(self) -> float:
        return sum(math.dist(p, q) for p, q in zip(self.points, self.points[1:]))

    @property
    def pieces(self) -> list[tuple[tuple, tuple, float, float]]:
        """The straight pieces: (from, to, distance of its start from joint I, length). One unless curved."""
        out, at = [], 0.0
        for p, q in zip(self.points, self.points[1:]):
            out.append((p, q, at, math.dist(p, q)))
            at += out[-1][3]
        return out

    def at(self, distance: float) -> tuple:
        """The point at a distance from joint I and the direction of the member there."""
        p, q, s, long = next((k for k in reversed(self.pieces) if k[2] <= distance), self.pieces[0])
        u = tuple((b - a) / long for a, b in zip(p, q))
        return tuple(a + (distance - s) * c for a, c in zip(p, u)), u

    @property
    def level(self) -> bool:
        """Whether the whole member lies at one elevation."""
        return all(abs(p[2] - self.i[2]) < 1.0 for p in self.points)

    @property
    def curved(self) -> str:
        """"plan" (level: it twists under its own load), "elevation" (an arch) or ""."""
        return "" if not self.path else "plan" if self.level else "elevation"


@dataclass
class Wall:
    """A vertical rectangular panel over one story, from plan point ``a`` to ``b``."""

    name: str
    story: str
    a: tuple[float, float]
    b: tuple[float, float]
    z0: float
    z1: float
    thickness: float
    material: str
    pier: str = ""
    mods: dict[str, float] = field(default_factory=dict)   # f11 f22 f12 m11 m22 m12


@dataclass
class Slab:
    """A membrane floor: it carries its load to the beams and walls, and weighs."""

    name: str
    story: str
    outline: list[tuple[float, float]]
    thickness: float
    material: str
    one_way: bool = False
    span_angle: float = 0.0           # direction of the span of a one-way slab, degrees
    loads: dict[str, float] = field(default_factory=dict)  # pattern -> N/mm2, down
    diaphragm: str = "D1"
    opening: bool = False
    holes: list[list[tuple[float, float]]] = field(default_factory=list)   # openings of this slab alone


@dataclass
class Pattern:
    name: str
    kind: str                         # Dead, Super Dead, Live, Reducible Live, Roof Live, Wind, Seismic ...
    self_weight: float = 0.0


@dataclass
class LineLoad:
    """Load along a frame, N/mm, from ``a`` to ``b`` (mm from joint I). ``direction``: "down", "X" or "Y"
    (positive along the axis), or "2" or "3" (a local axis of the frame). Only its vertical part is mass."""

    frame: str
    pattern: str
    wa: float
    wb: float
    a: float = 0.0
    b: float | None = None
    direction: str = "down"

    def __post_init__(self):
        if self.direction not in ("down", "X", "Y", "2", "3"):
            raise ValueError(f"load on {self.frame}: direction is down, X, Y, 2 or 3, not {self.direction!r}")


@dataclass
class PointLoad:
    point: tuple[float, float, float]
    pattern: str
    force: tuple[float, float, float, float, float, float]


class Building:
    """Stories, members and loads. The helper methods are what a ``model.py`` calls."""

    def __init__(self, title: str = ""):
        self.title = title
        self.base = 0.0
        self.stories: list[Story] = []                 # lowest first, the base left out
        self.grids: dict[str, dict[str, float]] = {"x": {}, "y": {}}
        self.materials: dict[str, Material | Steel] = {}
        self.sections: dict[str, Section | SteelSection] = {}
        self.patterns: dict[str, Pattern] = {}
        self.frames: dict[str, Frame] = {}
        self.walls: dict[str, Wall] = {}
        self.slabs: dict[str, Slab] = {}
        self.trusses: dict[str, Truss] = {}
        self.line_loads: list[LineLoad] = []
        self.point_loads: list[PointLoad] = []
        self.supports: dict[tuple[float, float, float], str] = {}
        self.diaphragms: dict[str, str] = {}           # story -> diaphragm name (rigid)
        self.loose_joints = False                      # True: only joints on a slab belong to the diaphragm
        self.bare_edges_carry = False                  # True: as ETABS, a slab edge with no beam carries to its two ends
        self.mass_source: dict[str, float] = {}
        self.pdelta: dict[str, float] = {}
        self.wall_mesh = 1250.0
        self.default_mods = {"beam": {"J": 0.01, "I22": 0.35, "I33": 0.35},
                             "column": {"I22": 0.7, "I33": 0.7},
                             "wall": {"f11": 0.7, "f22": 0.7, "f12": 1.0, "m11": 0.25, "m22": 0.25, "m12": 0.25}}

    # ---- frame of the building ----
    def grid(self, axis: str, **coordinates: float) -> None:
        self.grids[axis].update(coordinates)

    def set_stories(self, base: float, heights: list[tuple[str, float]]) -> None:
        """``heights`` from the lowest story up."""
        self.base, z = base, base
        self.stories = []
        for name, height in heights:
            z += height
            self.stories.append(Story(name, z))

    def level(self, story: str) -> float:
        return next(s.elevation for s in self.stories if s.name == story)

    def below(self, story: str) -> float:
        z = self.level(story)
        return max([s.elevation for s in self.stories if s.elevation < z - 1e-6] or [self.base])

    def point(self, at) -> tuple[float, float]:
        """A plan point: (x, y) in mm or (grid of x, grid of y)."""
        x, y = at
        return (float(self.grids["x"][x]) if isinstance(x, str) else float(x),
                float(self.grids["y"][y]) if isinstance(y, str) else float(y))

    # ---- properties ----
    def concrete(self, name: str, fc: float, E: float | None = None, **more) -> None:
        # NSCP 419.2.2.1: Ec = 4700 sqrt(f'c) for normalweight concrete
        self.materials[name] = Material(name, fc, E if E else 4700.0 * math.sqrt(fc), **more)

    def section(self, name: str, material: str, width: float, depth: float, **more) -> None:
        self.sections[name] = Section(name, material, float(width), float(depth), **more)

    def steel(self, name: str, fy: float, fu: float, **more) -> None:
        """A structural steel, MPa. Members take it by the name of their section: ``W14X90_<name>``."""
        self.materials[name] = Steel(name, float(fy), float(fu), **more)

    def steel_section(self, name: str, shape: str, material: str) -> None:
        """A steel section under a name of its own. ``W14X90_A992`` needs no definition."""
        if not getattr(self.materials[material], "steel", False):
            raise ValueError(f"{name}: {material} is not a steel")
        self.sections[name] = SteelSection(name, material, shapes.shape(shape))

    def is_steel(self, section: str) -> bool:
        """Whether a section is of steel; one named by its shape and steel is defined on the way."""
        if section not in self.sections:
            found = shapes.split_name(section, [m.name for m in self.materials.values() if getattr(m, "steel", False)])
            if found is None:
                return False
            self.steel_section(section, *found)
        return self.sections[section].steel

    def _mods(self, kind: str, section: str) -> dict[str, float]:
        return {} if self.is_steel(section) else dict(self.default_mods[kind])

    def pattern(self, name: str, kind: str, self_weight: float = 0.0) -> None:
        self.patterns[name] = Pattern(name, kind, self_weight)

    # ---- members ----
    def column(self, name: str, at, story: str, section: str, bottom: float | None = None, **more) -> Frame:
        x, y = self.point(at)
        z = self.level(story)
        more.setdefault("mods", self._mods("column", section))
        return self._add(Frame(name, "column", story,
                               (x, y, self.below(story) if bottom is None else bottom), (x, y, z), section, **more))

    def beam(self, name: str, start, end, story: str, section: str, pinned: bool = False, elevation=None, **more) -> Frame:
        """``elevation``: of the beam, or of its two ends, when it is not at the level of the story (purlins on a roof truss)."""
        (x1, y1), (x2, y2), z = self.point(start), self.point(end), self.level(story)
        z1, z2 = elevation if isinstance(elevation, (tuple, list)) else (z if elevation is None else elevation,) * 2
        more.setdefault("mods", self._mods("beam", section))
        more.setdefault("cardinal", 8)
        if pinned:
            more.setdefault("release_i", "T M2 M3")
            more.setdefault("release_j", "M2 M3")
        return self._add(Frame(name, "beam", story, (x1, y1, float(z1)), (x2, y2, float(z2)), section, **more))

    def truss(self, name: str, start, end, story: str, top: str, bottom: str, web: str, depth: float, panels: int, post: str = "",
              kind: str = "pratt", rise: float = 0.0, depth_end: float | None = None, bearing: str = "bottom", posts: bool = True,
              closed: bool = False, size=None) -> Truss:
        """A plane steel truss between two plan points at the level of a story, on columns, beams or other trusses.

        ``top``, ``bottom``, ``web``, ``post`` (as the web when not given): sections. ``size``: the function of ``job/model.py``
        that gives each member its size by name; the members are ``<name>-TC`` (``TC1``, ``TC2`` with a ridge), ``-BC``,
        ``-D1...`` (diagonals) and ``-V1...`` (posts).
        ``depth`` between the axes of the chords at the ends (0: they meet there), ``rise``: how much higher the ridge in the
        middle is, ``depth_end``: another depth at the far end (a roof with one slope). ``bearing``: the chord that lies on the
        supports. A truss that bears on its top chord has a bottom chord from its first to its last panel point only;
        ``closed=True`` takes it to the ends, and columns there make a rigid frame of it.

        The chords run through their joints and are pinned at the supports; the diagonals and posts are pinned in the plane of
        the truss. The work points are on the axes of the chords."""
        if name in self.trusses:
            raise ValueError(f"Two trusses are named {name!r}")
        a, b = self.point(start), self.point(end)
        span = math.dist(a, b)
        if span < 1.0:
            raise ValueError(f"{name}: no span")
        joints, parts = layout(name, a, b, self.level(story), float(depth), int(panels), kind, float(rise),
                               None if depth_end is None else float(depth_end), bearing, posts, closed)
        deep = max(float(depth), float(depth if depth_end is None else depth_end), (depth + (depth if depth_end is None else depth_end)) / 2 + rise)
        made = Truss(name, story, kind, bearing, span, deep, joints)
        turn = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        sections = {"top": top, "bottom": bottom, "web": web, "post": post or web}
        bears = [*made.ends, *(p for p in (joints["bottom"][0], joints["bottom"][-1]) if closed and p)]
        for tail, part, p, q in parts:
            member = f"{name}-{tail}"
            section = sections[part] if size is None else size(member, sections[part])
            if not self.is_steel(section):
                raise ValueError(f"{member}: a truss is of steel, {section!r} is not")
            more = {"mods": {}, "rigid_zone": 0.0, "truss": name, "part": part}
            if part in ("top", "bottom"):
                pins = ["M2 M3" if any(math.dist(e, s) < 1.0 for s in bears) else "" for e in (p, q)]
                # the legs of angles that stand out are at the outer face of the truss, the others point to the web members
                frame = Frame(member, "beam", story, p, q, section, angle=180.0 if part == "bottom" else 0.0,
                              release_i=pins[0], release_j=pins[1], **more)
            else:
                frame = Frame(member, "brace", story, p, q, section, angle=turn if part == "post" else 0.0,
                              release_i="T M3", release_j="M3", joined=False, **more)
            made.members.setdefault(part, []).append(self._add(frame).name)
        self.trusses[name] = made
        return made

    def truss_joint(self, name: str, panel: int, chord: str = "top") -> tuple[float, float, float]:
        """The point (x, y, z) of a panel point, 0 at the start: where purlins and other members meet the truss."""
        p = self.trusses[name].joints[chord][panel]
        if p is None:
            raise ValueError(f"truss {name}: its {chord} chord has no joint {panel}")
        return p

    def truss_load(self, name: str, pattern: str, w: float, chord: str = "top", at_joints: bool = True) -> None:
        """A load of ``w`` N per mm of plan length on a chord, down (negative: uplift). It arrives at the panel points, as from
        purlins there, or with ``at_joints=False`` along the chord, which it then bends."""
        t = self.trusses[name]
        if not at_joints:
            for member in t.members[chord]:
                f = self.frames[member]
                self.line_load(member, pattern, w * math.dist(f.i[:2], f.j[:2]) / f.length)
            return
        points = [p for p in t.joints[chord] if p is not None]
        for k, p in enumerate(points):
            wide = sum(math.dist(p[:2], q[:2]) / 2 for q in points[max(k - 1, 0):k] + points[k + 1:k + 2])
            self.point_loads.append(PointLoad(p, pattern, (0.0, 0.0, -w * wide, 0.0, 0.0, 0.0)))

    def brace(self, name: str, low, high, story: str, section: str, bottom: float | None = None, top: float | None = None,
              pinned: bool = True, **more) -> Frame:
        """A steel diagonal from the plan point ``low`` at the level below to ``high`` at the level of the story, or between
        the elevations ``bottom`` and ``top``. Braces that cross are joined where they do, as in ETABS; not with ``joined=False``."""
        (x1, y1), (x2, y2) = self.point(low), self.point(high)
        z1, z2 = self.below(story) if bottom is None else bottom, self.level(story) if top is None else top
        if not self.is_steel(section):
            raise ValueError(f"{name}: a brace is of steel, {section!r} is not")
        if math.dist((x1, y1), (x2, y2)) < 1.0 or z2 - z1 < 1.0:
            raise ValueError(f"{name}: a brace runs up and across. Use column or beam")
        more.setdefault("mods", {})
        more.setdefault("rigid_zone", 0.0)
        if pinned:
            more.setdefault("release_i", "M2 M3")
            more.setdefault("release_j", "M2 M3")
        return self._add(Frame(name, "brace", story, (x1, y1, z1), (x2, y2, z2), section, **more))

    def curved_beam(self, name: str, start, end, story: str, section: str, through=None, radius: float | None = None,
                    side: str = "left", rise: float | None = None, joints=(), pinned: bool = False, **more) -> Frame:
        """A beam on a circular arc between two plan points.

        In plan: ``through`` (a plan point on it) or ``radius`` with the ``side`` it bulges to, seen from start
        to end. In elevation: ``rise``, the height of its crown over the level of the story (negative: it sags).
        ``joints``: where others frame into it, as plan points on the curve or as shares of its length.
        ``along`` and ``on_curve`` give its points back, for slab outlines and for the beams that meet it."""
        (x1, y1), (x2, y2), z = self.point(start), self.point(end), self.level(story)
        if rise is not None:
            if through is not None or radius is not None:
                raise ValueError(f"{name}: a beam is curved in plan (through, radius) or in elevation (rise)")
            span = math.dist((x1, y1), (x2, y2))
            crown = curve.third_point((0.0, 0.0), (span, 0.0), rise=float(rise))
            given = [q if isinstance(q, (int, float)) else self._on_arch((x1, y1), (x2, y2), crown, self.point(q)) for q in joints]
            flat = curve.arc((0.0, 0.0), crown, (span, 0.0), given)
            u = ((x2 - x1) / span, (y2 - y1) / span)
            points = [(x1 + s * u[0], y1 + s * u[1], z + h) for s, h in flat]
        else:
            middle = curve.third_point((x1, y1), (x2, y2), None if through is None else self.point(through), radius, side)
            given = [q if isinstance(q, (int, float)) else self.point(q) for q in joints]
            points = [(x, y, z) for x, y in curve.arc((x1, y1), middle, (x2, y2), given)]
        if "mods" not in more:
            # its torsion holds it up (equilibrium torsion), so GJ stays, cracked as much as its EI: ACI R6.3.1.1
            mods = self._mods("beam", section)
            more["mods"] = {**mods, "J": mods.get("I33", 1.0)} if rise is None else mods
        more.setdefault("cardinal", 8)
        if pinned:
            if rise is None:
                raise ValueError(f"{name}: a beam curved in plan turns over on pinned ends")
            more.setdefault("release_i", "M2 M3")
            more.setdefault("release_j", "M2 M3")
        return self._add(Frame(name, "beam", story, points[0], points[-1], section, path=points[1:-1], **more))

    @staticmethod
    def _on_arch(a, b, crown, p) -> tuple[float, float]:
        """A plan point under an arch as (distance along its span, height)."""
        span = math.dist(a, b)
        s = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / span
        (cx, cy), r = curve.circle((0.0, 0.0), crown, (span, 0.0))
        return s, cy + math.copysign(math.sqrt(max(r * r - (s - cx) ** 2, 0.0)), crown[1])

    def along(self, name: str, start: float = 0.0, end: float = 1.0) -> list[tuple[float, float]]:
        """The plan points of a member from one share of its length to another, as a slab outline takes
        them. ``along("CB1", 1, 0)`` runs backwards."""
        f = self.frames[name]
        at = [(s / f.length, p[:2]) for p, _, s, _ in f.pieces] + [(1.0, f.j[:2])]
        lo, hi = min(start, end), max(start, end)
        out = [p for s, p in at if lo - 1e-6 <= s <= hi + 1e-6]
        return out if start <= end else out[::-1]

    def on_curve(self, name: str, share: float) -> tuple[float, float]:
        """The joint of a curved beam at a share of its length (one of its ``joints``, or an end)."""
        f = self.frames[name]
        s, p = min(((s / f.length, p) for s, p in [(s, p) for p, _, s, _ in f.pieces] + [(f.length, f.j)]),
                   key=lambda q: abs(q[0] - share))
        if abs(s - share) * f.length > 5.0:
            raise ValueError(f"{name} has no joint at {share:g} of its length: give joints=[{share:g}] to curved_beam")
        return p[:2]

    def _add(self, frame: Frame) -> Frame:
        if frame.name in self.frames:
            raise ValueError(f"Two frames are named {frame.name!r}")
        if not self.is_steel(frame.section) and frame.section not in self.sections:
            raise ValueError(f"{frame.name}: section {frame.section!r} is not defined")
        if frame.length < 1.0:
            raise ValueError(f"{frame.name}: no length")
        self.frames[frame.name] = frame
        return frame

    def wall(self, name: str, a, b, story: str, thickness: float, material: str, pier: str = "",
             bottom: float | None = None, **more) -> Wall:
        more.setdefault("mods", dict(self.default_mods["wall"]))
        z1 = self.level(story)
        self.walls[name] = Wall(name, story, self.point(a), self.point(b),
                                self.below(story) if bottom is None else bottom, z1, float(thickness), material,
                                pier or name, **more)
        return self.walls[name]

    def slab(self, name: str, outline, story: str, thickness: float, material: str, **more) -> Slab:
        more["holes"] = [[self.point(p) for p in hole] for hole in more.get("holes", ())]
        self.slabs[name] = Slab(name, story, [self.point(p) for p in outline], float(thickness), material, **more)
        return self.slabs[name]

    def cut_outs(self, slab: Slab) -> list[list[tuple[float, float]]]:
        """What is taken out of a slab: the openings of its floor and its own holes."""
        return [s.outline for s in self.slabs.values() if s.opening and s.story == slab.story] + slab.holes

    def rigid_diaphragm(self, *stories: str, name: str = "D1") -> None:
        """Every joint of these levels moves with the floor. With ``loose_joints`` only those on a
        slab do, as in ETABS when the diaphragm is assigned to the floor objects."""
        for story in stories:
            self.diaphragms[story] = name

    def support(self, at, elevation: float | None = None, fixed: str = "UX UY UZ") -> None:
        x, y = self.point(at)
        self.supports[(x, y, self.base if elevation is None else elevation)] = fixed

    def line_load(self, frame: str, pattern: str, w: float, wb: float | None = None, a: float = 0.0,
                  b: float | None = None, direction: str = "down") -> None:
        self.line_loads.append(LineLoad(frame, pattern, w, w if wb is None else wb, a, b, direction))

    # ---- file ----
    def as_dict(self) -> dict:
        def plain(v):
            if isinstance(v, dict):
                return {str(k): plain(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [plain(x) for x in v]
            return asdict(v) if hasattr(v, "__dataclass_fields__") else v
        out = {k: plain(v) for k, v in self.__dict__.items()}
        out["supports"] = [[list(k), v] for k, v in self.supports.items()]
        return out

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.as_dict(), indent=1), "utf-8")
