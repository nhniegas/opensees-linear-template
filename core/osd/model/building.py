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
    def j(self) -> float:
        if self.circular:
            return 2 * self.i33
        a, b = max(self.width, self.depth), min(self.width, self.depth)
        return a * b ** 3 * (1 / 3 - 0.21 * b / a * (1 - (b / a) ** 4 / 12))


@dataclass
class Frame:
    """A beam or column between two joints (x, y, z). ``story`` is the ETABS story:
    the level of a beam, the level at the top of a column."""

    name: str
    kind: str                         # "beam" or "column"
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

    @property
    def length(self) -> float:
        return math.dist(self.i, self.j)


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
        self.materials: dict[str, Material] = {}
        self.sections: dict[str, Section] = {}
        self.patterns: dict[str, Pattern] = {}
        self.frames: dict[str, Frame] = {}
        self.walls: dict[str, Wall] = {}
        self.slabs: dict[str, Slab] = {}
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

    def pattern(self, name: str, kind: str, self_weight: float = 0.0) -> None:
        self.patterns[name] = Pattern(name, kind, self_weight)

    # ---- members ----
    def column(self, name: str, at, story: str, section: str, bottom: float | None = None, **more) -> Frame:
        x, y = self.point(at)
        z = self.level(story)
        more.setdefault("mods", dict(self.default_mods["column"]))
        return self._add(Frame(name, "column", story,
                               (x, y, self.below(story) if bottom is None else bottom), (x, y, z), section, **more))

    def beam(self, name: str, start, end, story: str, section: str, pinned: bool = False, **more) -> Frame:
        (x1, y1), (x2, y2), z = self.point(start), self.point(end), self.level(story)
        more.setdefault("mods", dict(self.default_mods["beam"]))
        more.setdefault("cardinal", 8)
        if pinned:
            more.setdefault("release_i", "T M2 M3")
            more.setdefault("release_j", "M2 M3")
        return self._add(Frame(name, "beam", story, (x1, y1, z), (x2, y2, z), section, **more))

    def _add(self, frame: Frame) -> Frame:
        if frame.name in self.frames:
            raise ValueError(f"Two frames are named {frame.name!r}")
        if frame.section not in self.sections:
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
