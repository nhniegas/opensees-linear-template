"""Design of the steel members of an analysed building to NSCP 2015 chapter 5 (LRFD).

The forces come straight from the load cases, not from the envelopes sdt designs concrete beams with: the axial force, the
moments and the torsion in one check belong to one combination. A spectrum has no signs, so its axial force and its strong-axis
moment are taken both ways, and its other forces with the worse sign.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from fnmatch import fnmatchcase
from itertools import product

import numpy as np
import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.steel import nscp
from osd.steel.frames import Frames, connection_table, fill_roles, joint_table
from osd.model.member import axes
from osd.steel.framing import Bracing, Framing, _widest
from osd.steel.seismic import Role, member_checks, systems
from osd.steel.shapes import COLD, OPEN, Shape, principal
from osd.steel.stability import NOTIONAL, Stability, assess, direct_analysis
from osd.steel.torsion import shear_stress, warping

FORCES = ("P", "V2", "V3", "T", "M2", "M3")
UNITS = np.array([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6])            # to kN and kN-m
SMALL_TORSION = 1.0                                               # MPa of plain Saint-Venant stress: less is not looked at
SLENDER = 200.0                                                   # 505.2, user note: preferably not more
LONG_TIE = 300.0                                                  # 504.1, user note: L/r of a member in tension
PURLINS = {"sheathing": "none", "sag_rods": 0, "bearing": 0.0, "lap": 0.0, "insulation": 0.0, "k_phi": 0.0,       # osd.steel.purlins
           "fly_braces": False}                                                                                   # osd.steel.framing
SHEATHING = ("none", "through_fastened")
OVERRIDES = ("Kx", "Ky", "Lx", "Ly", "Lb", "Cb", "net_area", "leg", "stitches", *PURLINS)
LEGS = ("long", "short", "centroid")
STITCH_SCBF = (0.4, 2)                                            # 526.2.5: slenderness of one angle / that of the pair, least number
EXACT = 1e-6
# limits of proportion, not of strength: the target ratio does not count for them
BRACES_NEEDED = ("Beam bracing", "Bracing of the beam at its braces")      # what more bracing cures, not a larger section
ANGLE = ("Slenderness of one angle", "Legs of the angle")                  # 505.5
COLD_CHECKS = ("Bending with shear", "Web crippling", "Bending with web crippling")        # 553.3
WIDTHS = "Flat widths"                                                     # 552.1
PROPORTION = (*ANGLE, WIDTHS, "Seismic width-thickness", "Brace slenderness", "Beam bracing", "Bracing of the beam at its braces", "Strong column, weak beam")


@dataclass
class SteelOptions:
    """``steel:`` in design.yaml."""

    slab_braces_beams: bool = False        # the slab holds the top flange of the beams under it all along
    live_limit: float = 360.0              # deflection under live load: span / this
    total_limit: float = 240.0             # under dead and live load
    target_ratio: float = 1.0
    net_area: float = 1.0                  # Ae / Ag at the connections, for rupture in tension
    net_area_angles: float = 0.60          # the same of braces and truss webs of angles and channels, connected by a part of them
    connectors: str = "welded"             # between the two angles of a pair: welded (or pretensioned bolts), snug
    purlins: dict = field(default_factory=dict)       # of cold-formed beams: PURLINS, mm
    members: dict = field(default_factory=dict)       # member -> {Kx, Ky, Lx, Ly, Lb (mm), Cb, net_area, leg, stitches, those of purlins}
    moment_frames: str = "auto"            # SMRF, OMRF, none; auto: from the system in criteria.yaml
    braced_frames: str = "auto"            # SCBF, OCBF, none
    omega0: float | str = "auto"           # overstrength factor; auto: Table 208-11 for the system
    hinge: float = 0.5                     # plastic hinges of moment beams: from the column face, in beam depths
    stability: str = "auto"                # nominal, direct; auto: nominal while the second-order drift is at most 1.1 of the first

    def __post_init__(self):
        systems("", self.moment_frames, self.braced_frames)
        if self.stability not in ("auto", "nominal", "direct"):
            raise ValueError(f"steel: stability is auto, nominal or direct, not {self.stability!r}")
        if self.omega0 != "auto" and not float(self.omega0) >= 1.0 or not 0 <= float(self.hinge) <= 2:
            raise ValueError("steel: omega0 is auto or at least 1.0, hinge from 0 to 2 beam depths")
        wrong = set(self.purlins or {}) - set(PURLINS)
        if wrong:
            raise ValueError(f"steel purlins: unknown {', '.join(sorted(wrong))}. Known: {', '.join(PURLINS)}")
        for name, given in (("purlins", self.purlins), *(self.members or {}).items()):
            wide = {k: v for k, v in (given or {}).items() if k in PURLINS}
            if wide.get("sheathing", "none") not in SHEATHING:
                raise ValueError(f"steel {name}: sheathing is {' or '.join(SHEATHING)}, not {wide['sheathing']!r}")
            if any(float(v) < 0 for k, v in wide.items() if k != "sheathing") or int(wide.get("sag_rods", 0)) != wide.get("sag_rods", 0):
                raise ValueError(f"steel {name}: the values of purlins are 0 or more, sag_rods a whole number")
            if not isinstance(wide.get("fly_braces", False), bool):
                raise ValueError(f"steel {name}: fly_braces is true or false, not {wide['fly_braces']!r}")
        for name, given in (self.members or {}).items():
            wrong = set(given or {}) - set(OVERRIDES)
            if wrong:
                raise ValueError(f"steel members {name}: unknown {', '.join(sorted(wrong))}. Known: {', '.join(OVERRIDES)}")
            if (given or {}).get("leg", "long") not in LEGS:
                raise ValueError(f"steel members {name}: leg is {', '.join(LEGS)}, not {given['leg']!r}")
        if self.connectors not in ("welded", "snug"):
            raise ValueError(f"steel: connectors is welded or snug, not {self.connectors!r}")
        if not 0 < self.net_area_angles <= 1 or not 0 < self.net_area <= 1 or not 0 < self.target_ratio <= 1 or min(self.live_limit, self.total_limit) <= 0:
            raise ValueError("steel: net_area and target_ratio are over 0 and at most 1, the deflection limits over 0")

    def net(self, name: str, kind: str, s: Shape) -> float:
        """Ae / Ag of a member at its connections."""
        own = self.net_area_angles if kind == "brace" and s.kind in OPEN else self.net_area
        return float(self.given(name).get("net_area", own))

    def purlin(self, name: str) -> dict:
        """The values of ``purlins`` for one member."""
        given = self.given(name)
        return {**PURLINS, **(self.purlins or {}), **{k: v for k, v in given.items() if k in PURLINS}}

    def given(self, name: str) -> dict:
        """What the engineer gives for one member: under its name, or a pattern of names such as ``2FGX-*``."""
        out: dict = {}
        for key, values in (self.members or {}).items():
            if fnmatchcase(name, str(key)):
                out |= values or {}
        return {**out, **((self.members or {}).get(name) or {})}

    @classmethod
    def read(cls, given: dict | None) -> SteelOptions:
        known = {f.name for f in fields(cls)}
        wrong = set(given or {}) - known
        if wrong:
            raise ValueError(f"steel: unknown {', '.join(sorted(wrong))}. Known: {', '.join(sorted(known))}")
        return cls(**{k: v for k, v in (given or {}).items() if v is not None})


@dataclass
class Demand:
    """One member with everything its check needs beside the shape. Arrays: (combinations, stations, 6), N and mm."""

    name: str
    kind: str
    story: str
    section: str
    length: float
    x: np.ndarray
    forces: np.ndarray
    spectral: np.ndarray                   # bool per combination
    combos: list[str]
    bracing: Bracing
    held: tuple[bool, bool]                # flanges kept from warping at the ends
    curved: str = ""
    deflection: dict = field(default_factory=dict)
    torque: tuple | None = None            # (fixed part, unsigned part) of the torsion, per combination and station
    reach: np.ndarray | None = None        # the most the strong-axis moment can be, per combination and station
    nodes: tuple[int, int] = (-1, -1)      # its joints at the two ends
    role: Role | None = None               # its part in a steel moment frame or braced frame
    soft: float = 1.0                      # EI in B1: 0.8 with the direct analysis
    unstable: str = ""                     # what the frame it stands in fails by
    truss: str = ""                        # the truss it belongs to, and its part: top, bottom, web, post
    part: str = ""
    regions: dict = field(default_factory=dict)                    # kept by osd.steel.purlins


@dataclass
class Check:
    """The result for one shape. ``ratios``: name -> (ratio, combination, station in mm, clause)."""

    ratios: dict[str, tuple[float, str, float, str]]
    values: dict                            # what the sheets print
    problems: list[str]
    notes: list[str]

    @property
    def ratio(self) -> float:
        return max((r[0] for r in self.ratios.values()), default=0.0)

    @property
    def passed(self) -> bool:
        return not self.problems


@dataclass
class SteelDesign:
    table: pd.DataFrame
    checks: dict[str, Check]
    demands: dict[str, Demand]
    end_forces: pd.DataFrame
    options: SteelOptions
    notes: list[str] = field(default_factory=list)
    frames: tuple[str, str] = ("", "")                 # steel moment frame and braced frame
    omega0: float = 1.0
    stability: Stability | None = None
    joints: pd.DataFrame | None = None                 # column-beam ratios, panel zones
    connections: pd.DataFrame | None = None            # forces that the connections of the frames are designed for
    lines: pd.DataFrame | None = None                  # share of each line of bracing in tension
    problems: list[str] = field(default_factory=list)  # of the system as a whole

    @property
    def failing(self) -> dict[str, str]:
        return {n: "; ".join(c.problems) for n, c in self.checks.items() if not c.passed}


# ---- forces ----
class CombinedForces:
    """Every strength combination of every member, as numbers for the load cases."""

    def __init__(self, analysis, connector, names: list[str], pattern_factor: float | None, reductions: dict[str, float],
                 rho: float = 1.0, stability: Stability | None = None):
        from etabs_api.workflows.analysis_forces import combination_terms

        self.a, self.reductions = analysis, reductions
        kinds = {n: p.kind for n, p in analysis.building.patterns.items()}
        static, stepped, self.spectra = {}, {}, {}
        for c in analysis.cases:
            if c.kind == "LinRespSpec":
                self.spectra[c.name] = np.abs(c.F)
            elif c.step:
                stepped.setdefault(c.name, []).append(c.F)
            else:
                static[c.name] = c.F
        self.columns = [(n, None, F) for n, F in static.items()] + [(n, k, F) for n, Fs in stepped.items() for k, F in enumerate(Fs)]
        self.live = [n for n in static if kinds.get(n) in ("Live", "Reducible Live")]
        self.reducible = {n for n, k in kinds.items() if k == "Reducible Live"}
        self.factor = pattern_factor
        place = {(n, k): q for q, (n, k, _) in enumerate(self.columns)}
        n_cases = len(self.columns)
        extra = {(n, way): n_cases + q for q, (n, way) in enumerate(product(self.live, ("pinned", "fixed")))}
        terms = combination_terms(connector._combination_table(), connector.case_types())
        first = n_cases + len(extra)
        pushes = [(n, way) for n in analysis.notional for way in "XY"]
        self.pushes = [analysis.notional[n][way] for n, way in pushes]
        size = first + len(pushes)
        rows, signs, self.names, self.arranged = [], [], [], []
        order = list(self.spectra)
        for name in names:
            t = terms[name]
            steps = [n for n in t.static if n in stepped]
            for pick in product(*(range(len(stepped[n])) for n in steps)):
                row = np.zeros(size)
                for case, factor in t.static.items():
                    row[place[case, dict(zip(steps, pick)).get(case)]] += factor
                spec = np.array([abs(t.spectral.get(s, 0.0)) for s in order])
                ways = [None] + (["pinned", "fixed"] if pattern_factor and any(n in t.static for n in self.live) else [])
                for way in ways:
                    r = row.copy()
                    if way:
                        for n in self.live:
                            if n in t.static:
                                r[extra[n, way]] = t.static[n]
                                r[place[n, None]] = 0.0
                    rows.append(r)
                    signs.append(spec)
                    self.names.append(name)
                    self.arranged.append(bool(way))
        self.rows, self.signs = np.array(rows), np.array(signs).reshape(len(rows), len(order))
        self.arranged = np.array(self.arranged)
        self._seismic(rho, kinds)
        if pushes and stability is not None:
            self._notional(first, pushes, place, stability)
        self.bounds = np.searchsorted(analysis.station_index, np.arange(len(analysis.mesh.elements) + 1))

    def _seismic(self, rho: float, kinds: dict[str, str]) -> None:
        """The combinations with an earthquake, the same with the overstrength (203-19, 203-20) and with gravity alone."""
        s = self.a.settings
        quake = np.array([n in s.seismic_cases for n, *_ in self.columns] if s.seismic else [False] * len(self.columns), bool)
        dead = np.array([kinds.get(n) in ("Dead", "Super Dead") for n, *_ in self.columns], bool)
        full = np.zeros(self.rows.shape[1], bool)
        full[:len(quake)] = quake
        own = np.flatnonzero(((self.rows[:, full] != 0).any(axis=1) | self.signs.any(axis=1)) & ~self.arranged)
        self.quake = own                                         # rows of the seismic combinations
        amplified, spectral = self.rows[own].copy(), self.signs[own].copy()
        amplified[:, full] /= rho
        at = np.flatnonzero(dead)
        amplified[:, at] = np.where(amplified[:, at] > 1.0, 1.2, np.where(amplified[:, at] > 0, 0.9, amplified[:, at]))
        self.amplified, self.amplified_signs = amplified, spectral / rho
        self.full = full
        gravity = self.rows[own].copy()                          # with Ev, as NSCP 203.3 combines them
        gravity[:, full] = 0.0
        _, keep = np.unique(np.round(gravity, 6), axis=0, return_index=True) if len(gravity) else (None, np.array([], int))
        self.still, self.still_names = gravity[np.sort(keep)], [self.names[own[k]].split(" + 1.0 ")[0] for k in np.sort(keep)]

    def _notional(self, first: int, pushes: list, place: dict, stability: Stability) -> None:
        """Rows with the notional loads both ways along X and Y: of the gravity combinations, or of all."""
        s, scale = self.a.settings, stability.notional / NOTIONAL
        lateral = [q for q, (n, *_) in enumerate(self.columns) if n in s.seismic_cases and s.seismic or n in s.wind_cases and s.wind]
        plain = ~((self.rows[:, lateral] != 0).any(axis=1) | self.signs.any(axis=1)) if len(lateral) else ~self.signs.any(axis=1)
        chosen = np.flatnonzero(~self.arranged & (plain | stability.everywhere))
        rows, signs, names = [], [], []
        for k in chosen:
            for way, sign in product("XY", (1, -1)):
                r = self.rows[k].copy()
                for q, (n, along) in enumerate(pushes):
                    if along == way:
                        r[first + q] = sign * scale * r[place[n, None]]
                rows.append(r)
                signs.append(self.signs[k])
                names.append(f"{self.names[k]}, notional load {'+' if sign > 0 else '-'}{way}")
        if rows:
            self.rows, self.signs = np.vstack([self.rows, rows]), np.vstack([self.signs, signs])
            self.names = self.names + names
            self.arranged = np.r_[self.arranged, np.zeros(len(rows), bool)]

    def patterns(self) -> list[dict[str, float]]:
        """The gravity part of every combination: pattern -> factor."""
        gravity = {q: n for q, (n, k, _) in enumerate(self.columns) if k is None and n in self.a.building.patterns}
        out = {tuple((gravity[q], round(float(r[q]), 6)) for q in gravity if r[q]) for r in self.rows[~self.arranged]}
        return [dict(p) for p in sorted(out)]

    def _values(self, f) -> np.ndarray:
        """The forces of a member at its stations: (load cases, live load arrangements and notional loads; stations; 6)."""
        from etabs_api.workflows.analysis_forces import pattern_variants

        rows, x = self.stations(f.name)
        less = self.reductions.get(f.name, 1.0)
        values = [F[rows] * (less if n in self.reducible else 1.0) for n, _, F in self.columns]
        beam, plain = _arranged(f), {n: values[q] for q, (n, k, _) in enumerate(self.columns) if k is None}
        for n in self.live:
            made = pattern_variants(x, plain[n], "M3" in f.release_i, "M3" in f.release_j) if beam else {}
            values += [made.get(way, plain[n]) * (self.factor or 1.0) for way in ("pinned", "fixed")]
        return np.array(values + [F[rows] for F in self.pushes])

    def _spectral(self, f) -> np.ndarray:
        rows, _ = self.stations(f.name)
        return np.array([F[rows] for F in self.spectra.values()]).reshape(len(self.spectra), len(rows), 6)

    def seismic_rows(self, f) -> tuple[np.ndarray, np.ndarray]:
        """(fixed, unsigned) forces of the seismic combinations without overstrength."""
        return (np.einsum("vc,cnk->vnk", self.rows[self.quake], self._values(f)),
                np.einsum("vs,snk->vnk", self.signs[self.quake], self._spectral(f)))

    def special(self, f, omega: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """The same with the horizontal seismic load times ``omega`` (NSCP 203.5, 517.1)."""
        rows = self.amplified.copy()
        rows[:, self.full] *= omega
        return (np.einsum("vc,cnk->vnk", rows, self._values(f)),
                np.einsum("vs,snk->vnk", omega * self.amplified_signs, self._spectral(f)), [self.names[k] for k in self.quake])

    def gravity(self, f) -> tuple[np.ndarray, list[str]]:
        """The gravity part of the seismic combinations."""
        return np.einsum("vc,cnk->vnk", self.still, self._values(f)), self.still_names

    def along(self, parts: list[tuple[str, float, int]]) -> tuple[np.ndarray, np.ndarray]:
        """For every combination the sum of factor x axial force over braces, (fixed, unsigned). The axial forces of a spectrum
        get the signs that they have under the static seismic load of its direction."""
        s, frames = self.a.settings, self.a.building.frames
        signs = {}
        for n, (direction, sign, _) in (s.seismic_cases.items() if s.seismic else ()):
            if sign:
                signs.setdefault(direction, n)
        fixed = loose = 0.0
        place = {n: q for q, (n, k, _) in enumerate(self.columns) if k is None}
        total = np.zeros(len(self.spectra))
        for name, factor, side in parts:
            end = 0 if side > 0 else -1
            values = self._values(frames[name])[:, end, 0]
            fixed = fixed + factor * (self.rows @ values)
            spectral = self._spectral(frames[name])[:, end, 0]
            for q, case in enumerate(self.spectra):
                own = signs.get(s.spectra.get(case, ("X",))[0])
                total[q] += factor * spectral[q] * (np.sign(values[place[own]]) if own in place else 1.0)
        loose = self.signs @ np.abs(total) if len(total) else np.zeros(len(self.rows))
        return fixed, loose

    def stations(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(rows in the force arrays, distances along the member)."""
        a, order, x = self.a, [], []
        for k in a.mesh.pieces[name]:
            rows = np.arange(self.bounds[k], self.bounds[k + 1])
            order.append(rows)
            x.append(a.mesh.elements[k].start + a.station_x[rows])
        return np.concatenate(order).astype(int), np.concatenate(x)

    def of(self, f) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """(stations, fixed part, unsigned part, names): the parts are (combinations, stations, 6)."""
        _, x = self.stations(f.name)
        keep = self.kept(f)
        fixed = np.einsum("vc,cnk->vnk", self.rows[keep], self._values(f))
        loose = np.einsum("vs,snk->vnk", self.signs[keep], self._spectral(f))
        return x, fixed, loose, [n for n, k in zip(self.names, keep) if k]

    def kept(self, f) -> np.ndarray:
        """The rows that count for a member: live load by spans is for straight beams."""
        return np.ones(len(self.rows), bool) if _arranged(f) else ~self.arranged


def _arranged(f) -> bool:
    return f.kind == "beam" and not f.curved and not f.truss


def _signed(fixed: np.ndarray, loose: np.ndarray, names: list[str]):
    """The spectrum put on the fixed forces: P and M3 both ways, the rest with the worse sign."""
    has = loose.any(axis=(1, 2))
    out, which, spectral = [fixed[~has]], [n for n, s in zip(names, has) if not s], [np.zeros((~has).sum(), bool)]
    source = [np.flatnonzero(~has)]
    if has.any():
        a, b = fixed[has], loose[has]
        worst = a + np.where(a >= 0, b, -b)
        for p, m in product((1, -1), repeat=2):
            v = worst.copy()
            v[..., 0], v[..., 5] = a[..., 0] + p * b[..., 0], a[..., 5] + m * b[..., 5]
            out.append(v)
            which += [n for n, s in zip(names, has) if s]
            spectral.append(np.ones(len(v), bool))
            source.append(np.flatnonzero(has))
    return np.concatenate(out), np.concatenate(spectral), which, np.concatenate(source)


def rafter(connector, framing: Framing, f, stations) -> list[str]:
    """The beams that span as one with this one over a ridge: where they meet they hold the joint up themselves. Where a ridge
    beam carries them, each spans by itself. ``stations(name)``: rows in the results and places."""
    from design.concrete.beams.deflection import COMBO_FULL

    line, b = framing.roof_line(f.name), framing.b
    if len(line) == 1 or COMBO_FULL not in {c.name for c in connector.combinations}:
        return [f.name]
    F = connector.results(COMBO_FULL, "F")[0][3]

    def push(name: str, node: int) -> float:              # of the end of the beam on the joint, down
        g, end = b.frames[name], int(framing.nodes[name][-1][0] == node)
        at = F[stations(name)[0][-1 if end else 0]]
        up = float(at[:3] @ np.array(axes(g.i, g.j, g.angle))[:, 2])
        return up if end else -up
    parts = [[line[0]]]
    for one, two in zip(line, line[1:]):
        node = ({framing.nodes[one][k][0] for k in (0, -1)} & {framing.nodes[two][k][0] for k in (0, -1)}).pop()
        if push(one, node) + push(two, node) > 1.0:
            parts.append([two])
        else:
            parts[-1].append(two)
    return next(p for p in parts if f.name in p)


def deflections(analysis, connector, framing: Framing, f, rows: np.ndarray, x: np.ndarray, E: float, inertia: float,
                line: list[str] | None = None) -> dict:
    """Largest deflection between the ends under live load, and under dead and live load, mm. The curve of the member is
    M / EI integrated twice between its stations; a beam curved in plan and a free end take the joints of the analysis.
    ``line``: the beams that make one rafter with it: its deflection is then from the line between the ends of all of them."""
    from design.concrete.beams.deflection import COMBO_DEAD, COMBO_FULL, COMBO_ROOF

    known = {c.name for c in connector.combinations}
    if f.kind != "beam" or COMBO_DEAD not in known or COMBO_FULL not in known:
        return {}
    if f.truss:
        return truss_deflection(analysis, connector, f, [c for c in (COMBO_DEAD, COMBO_FULL, COMBO_ROOF) if c in known])
    combos = [c for c in (COMBO_DEAD, COMBO_FULL, COMBO_ROOF) if c in known]
    forces = {c: connector.results(c, "F")[0][3][rows] for c in combos}
    moves = {c: connector.results(c, "U")[0][3][:, 2] for c in combos}
    shear = forces[COMBO_FULL][:, 1]
    carried = [framing.carried_end(f.name, 0, shear[0]), framing.carried_end(f.name, 1, shear[-1])]
    nodes = framing.nodes[f.name]
    start, end = x[0] if "M3" in f.release_i else 0.0, x[-1] if "M3" in f.release_j else f.length
    ends = {}
    if line and len(line) > 1:                            # its two outer joints, and how far along the rafter its own ones are
        mine, b = {n for n, _ in (nodes[0], nodes[-1])}, analysis.building
        first = next(k for k in (0, -1) if framing.nodes[line[0]][k][0] not in {n for n, _ in framing.nodes[line[1]]})
        last = next(k for k in (0, -1) if framing.nodes[line[-1]][k][0] not in {n for n, _ in framing.nodes[line[-2]]})
        a, z = framing.nodes[line[0]][first][0], framing.nodes[line[-1]][last][0]
        if all(framing._fixed(n) or any(b.frames[g].kind == "column" or n not in (framing.nodes[g][0][0], framing.nodes[g][-1][0])
                                        for g in framing.at[n] - set(line)) for n in (a, z)):
            p, whole = np.array(analysis.mesh.xyz[a][:2]), math.dist(analysis.mesh.xyz[a][:2], analysis.mesh.xyz[z][:2])
            ends = {n: math.dist(p, analysis.mesh.xyz[n][:2]) / whole for n in mine}
            carried = [True, True]
    span = end - start if all(carried) and not f.path else math.dist(f.i, f.j)
    if all(carried) and not f.path:                       # a beam that goes on over supports: the widest of its spans
        full = forces[COMBO_FULL][:, 1]
        near = [(p, np.flatnonzero(np.abs(x - p) < 1.0)) for p in framing.crossed(f.name)]
        span = min(span, _widest([start, *(p for p, at in near if len(at) > 1 and full[at[0]] - full[at[-1]] > 1.0), end]))

    def curve(c) -> np.ndarray:
        if f.path or not all(carried):
            down = -moves[c][[n for n, _ in nodes]]
            share = np.array([s for _, s in nodes]) / f.length
            if carried[0] and not carried[1]:
                return down - down[0]
            if carried[1] and not carried[0]:
                return down - down[-1]
            return down - (down[0] + (down[-1] - down[0]) * share)
        # the stations end at the faces of the columns: the curve goes on to the joints, but not past a pin, which is at the face
        at, V, M = np.concatenate([[start], x, [end]]), forces[c][:, 1], forces[c][:, 5]                 # dM/dx = -V2
        M = np.concatenate([[M[0] + V[0] * (x[0] - start)], M, [M[-1] - V[-1] * (end - x[-1])]])
        k, steps = M / (E * inertia), np.diff(at)
        slope = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) / 2 * steps)])
        y = np.concatenate([[0.0], np.cumsum(slope[:-1] * steps + (2 * k[:-1] + k[1:]) / 6 * steps ** 2)])
        own = -(y - y[-1] * (at - start) / (end - start))
        if ends:                                          # and the ends of this part of the rafter go down too
            down = [-(moves[c][n] - moves[c][a] - (moves[c][z] - moves[c][a]) * ends[n]) for n in (nodes[0][0], nodes[-1][0])]
            own += down[0] + (down[1] - down[0]) * (at - start) / (end - start)
        return own
    shape = {c: curve(c) for c in combos}
    most = max(float(np.abs(forces[c][:, 5]).max()) for c in combos[1:])
    if ends:
        span = whole
    live = [np.abs(shape[c] - shape[COMBO_DEAD]).max() for c in combos[1:]]
    total = [np.abs(shape[c]).max() for c in combos[1:]]
    return {"live": float(max(live)), "total": float(max(total)), "span": span if all(carried) else 2 * span,
            "inertia": inertia, "cantilever": not all(carried), "M": most}


def truss_deflection(analysis, connector, f, combos: list[str]) -> dict:
    """The joints of the truss of a chord against the line between its supports. ``combos``: dead load first."""
    t, mesh = analysis.building.trusses[f.truss], analysis.mesh
    i, j = (mesh.node(p) for p in t.ends)
    nodes = [mesh.node(p) for chord in t.joints.values() for p in chord if p is not None]
    a, e = np.array(t.ends[0][:2]), np.array(t.ends[1][:2])
    share = np.array([(np.array(mesh.xyz[n][:2]) - a) @ (e - a) / t.span ** 2 for n in nodes])
    down = {}
    for c in combos:
        u = -connector.results(c, "U")[0][3][:, 2]
        down[c] = u[nodes] - (u[i] + (u[j] - u[i]) * share)
    return {"live": float(max(np.abs(down[c] - down[combos[0]]).max() for c in combos[1:])),
            "total": float(max(np.abs(down[c]).max() for c in combos[1:])), "span": t.span,
            "inertia": analysis.building.sections[f.section].area, "cantilever": False, "truss": True}


def gather(analysis, connector, forces: CombinedForces, options: SteelOptions, frames: Frames) -> dict[str, Demand]:
    """The demand of every steel member of the model. ``forces`` may come from another analysis of it than ``analysis``, which
    gives the deflections."""
    b, framing, out = analysis.building, frames.framing, {}
    pushed = frames.push_in_beams(forces)
    for f in b.frames.values():
        if not b.sections[f.section].steel:
            continue
        x, fixed, loose, combos = forces.of(f)
        if f.name in pushed:                              # the braces push the beam, which the rigid floor does not show
            keep = forces.kept(f)
            a, q = (p[keep][:, None] for p in pushed[f.name])
            fixed[..., 0], loose[..., 0] = np.minimum(fixed[..., 0], 0.0) - np.abs(a) - q, 0.0
        rows, _ = forces.stations(f.name)
        both, spectral, which, source = _signed(fixed, loose, combos)
        # a flange that is welded on at an end cannot bend sideways there; one on a shear tab can
        held = tuple(not r and not framing.end_alone(f.name, k) for k, r in enumerate((f.release_i, f.release_j)))
        s = b.sections[f.section]
        line = rafter(connector, framing, f, forces.stations) if f.kind == "beam" else [f.name]
        bracing = framing.of(f, options.slab_braces_beams, lambda purlin: options.purlin(purlin)["fly_braces"])
        if len(line) > 1:                                 # in its plane a rafter buckles over the ridge, not between ridge and support
            bracing.x = sum(b.frames[g].length for g in line)
        out[f.name] = Demand(
            f.name, f.kind, f.story, f.section, f.length, x, both, spectral, which, bracing, held,
            f.curved, deflections(analysis, connector, framing, f, rows, x, b.materials[s.material].E, s.i33 * f.mods.get("I33", 1.0), line),
            (fixed[source][..., 3], loose[source][..., 3]), (np.abs(fixed) + loose)[source][..., 5],
            (framing.nodes[f.name][0][0], framing.nodes[f.name][-1][0]), frames.roles.get(f.name), truss=f.truss, part=f.part)
    return out


# ---- the check of one shape ----
def _lengths(d: Demand, given: dict) -> dict:
    b = d.bracing
    kx, ky = float(given.get("Kx", b.K[0])), float(given.get("Ky", b.K[1]))
    lx, ly = float(given.get("Lx", b.x)), float(given.get("Ly", b.y))
    return {"Kx": kx, "Ky": ky, "Lx": lx, "Ly": ly}


def _moment_factor(d: Demand, column: int) -> np.ndarray:
    """Cm (503.2-4): 0.6 - 0.4 M1/M2 with no load between the ends, M1/M2 positive in reverse curvature."""
    if d.bracing.loaded or d.kind == "beam":
        return np.ones(len(d.forces))
    i, j = d.forces[:, 0, column], d.forces[:, -1, column]
    big = np.where(np.abs(i) >= np.abs(j), i, j)
    small = np.where(np.abs(i) >= np.abs(j), j, i)
    ratio = np.divide(small, big, out=np.ones_like(big), where=np.abs(big) > 1.0)       # internal moments: same sign, one curvature
    return np.where(d.spectral, 1.0, 0.6 + 0.4 * ratio)


def _bending_strength(d: Demand, s: Shape, Fy: float, given: dict) -> tuple[np.ndarray, dict]:
    """phi Mn about the strong axis at every station (combinations, stations), with what the governing one came from."""
    M = d.forces[..., 5]
    plain = nscp.flexure(s, Fy)
    out = np.full(M.shape, plain.value)
    info = {"plain": plain, "Lb": 0.0, "Cb": np.ones(M.shape), "Lb_at": np.zeros(M.shape)}
    if s.kind in ("box", "round"):
        return out, info
    if s.kind == "2L":                                       # its legs d point down: their tips are pulled under a positive moment
        info["plain"] = nscp.flexure(s, Fy, tip=bool(-M.min() > M.max()))
        out = np.where(M < 0, nscp.flexure(s, Fy, tip=True).value, plain.value)
    for sign, long, inside, cb in unbraced(d, given, straight=s.kind not in ("L", "2L")):      # 506.9 has no Cb, 506.10 is taken with 1.0
        info["Lb"] = max(info["Lb"], long)
        if cb is None:
            continue
        strength = nscp.flexure(s, Fy, long, tip=sign < 0)
        ltb = next((v for name, _, v in strength.states if name.startswith("lateral")), None)
        mine = inside[None, :] & (M * sign > 0)
        top_value = nscp.flexure(s, Fy, tip=True).value if s.kind == "2L" and sign < 0 else plain.value
        value = top_value if ltb is None else np.minimum(top_value, cb * ltb)
        new = np.broadcast_to(np.reshape(value, (-1, 1)), M.shape)
        better = mine & (new <= out + 1e-9)
        out = np.where(better, new, out)
        info["Cb"] = np.where(better, cb[:, None], info["Cb"])
        info["Lb_at"] = np.where(better, long, info["Lb_at"])
    return out, info


def unbraced(d: Demand, given: dict, straight: bool = True):
    """The parts of a member between the places that hold its flange in compression: (1 top or -1 bottom, length, which stations
    are in it, Cb per combination or None without a station)."""
    x, M = d.x, d.forces[..., 5]
    for sign, places, held in ((1, d.bracing.top, d.bracing.top_held), (-1, d.bracing.bottom, False)):
        if held and "Lb" not in given:
            continue
        places = np.asarray(places, float)
        segments = [(a, b, b - a) for a, b in zip(places, places[1:]) if b > x[0] and a < x[-1]]
        if "Lb" in given:
            segments = [(places[0], places[-1], float(given["Lb"]))]
        for a, b, long in segments:
            inside = (x >= a - 1.0) & (x <= b + 1.0)
            if not inside.any():
                yield sign, long, inside, None
                continue
            free = (d.bracing.free[0] and a < 1.0) or (d.bracing.free[1] and b > d.length - 1.0)
            if not straight:
                cb = np.ones(len(M))
            elif "Cb" in given:
                cb = np.full(len(M), float(given["Cb"]))
            elif free or b - a < 1.0 or d.curved == "plan":                            # 506.1: a free end that is not braced
                cb = np.ones(len(M))                                                   # and the formula is for straight beams
            else:
                at = np.clip(a + (b - a) * np.array([0.25, 0.5, 0.75]), x[0], x[-1])
                # moments with a spectrum in them: the most they can be at each place gives the most Mu / phi Mn can be,
                # as (2.5 Mmax + 3 MA + 4 MB + 3 MC) / 12.5 grows with every one of them
                quarter = _at(x, d.reach, at)
                top = np.maximum(d.reach[:, inside].max(axis=1), quarter.max(axis=1))
                below = 2.5 * top + 3 * quarter[:, 0] + 4 * quarter[:, 1] + 3 * quarter[:, 2]
                cb = np.where(below > 1.0, np.minimum(12.5 * top / np.maximum(below, 1.0), 3.0), 1.0)
            yield sign, long, inside, cb


def _at(x: np.ndarray, M: np.ndarray, at: np.ndarray) -> np.ndarray:
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    q = (at - x[k]) / np.maximum(x[k + 1] - x[k], 1e-9)
    return M[:, k] * (1 - np.minimum(q, 1)) + M[:, k + 1] * np.minimum(q, 1)


def stitching(d: Demand, s: Shape, KLx: float, KLy: float, long: dict, given: dict, options: SteelOptions) -> dict:
    """The connectors between two angles back to back over the longest part of the member between its joints: as many as
    505.6.2 asks for, or 526.2.5 of the braces of a special frame, or as given, with what is wrong with these."""
    special = d.role is not None and d.role.braced == "SCBF" and d.role.part == "brace"
    share, least = STITCH_SCBF if special else (nscp.STITCH, 0)
    length = max(long["Lx"], 1.0) if d.kind != "column" else max(long["Lx"], long["Ly"])
    n, a = nscp.connectors(s, KLx, KLy, length, share, least)
    out = {"n": n, "a": a, "length": length, "share": share, "clause": "526.2.5 (AISC 341 13.2e)" if special else "505.6.2 (AISC E6.2)", "why": ""}
    if "stitches" in given:
        own = int(given["stitches"])
        out.update(n=own, a=length / (own + 1))
        if own < n:
            out["why"] = f"{own} CONNECTORS BETWEEN THE ANGLES: {n} needed (NSCP {out['clause']})"
    return out


def check(d: Demand, s: Shape, steel, options: SteelOptions) -> Check:
    """Every check of a member with the shape ``s``. The forces stay those of the analysed shape."""
    if s.kind in COLD:
        from osd.steel.purlins import check as cold_check

        return cold_check(d, s, steel, options)
    Fy, Fu, given = steel.fy, steel.fu, options.given(d.name)
    long, F, x = _lengths(d, given), d.forces, d.x
    KLx, KLy = long["Kx"] * long["Lx"], long["Ky"] * long["Ly"]
    problems, notes, ratios = [], list(d.bracing.notes), {}
    stitch = stitching(d, s, KLx, KLy, long, given, options) if s.kind == "2L" else None
    leg = given.get("leg", "long" if d.kind == "brace" else "centroid") if s.kind == "L" else ""
    squash = nscp.compression(s, Fy, KLx, KLy, a=stitch and stitch["a"], welded=options.connectors == "welded",
                              leg="" if leg == "centroid" else leg)
    pull = nscp.tension(s, Fy, Fu, options.net(d.name, d.kind, s))
    Mcx, ltb = _bending_strength(d, s, Fy, given)
    minor = nscp.minor_flexure(s, Fy, long["Ly"] if s.kind in ("L", "2L") else 0.0)
    P, V2, V3, T, M2, M3 = (F[..., k] for k in range(6))
    pushed = np.maximum(-P.min(axis=1), 0.0)
    Pc = np.where(P < 0, max(squash.value, 1e-9), pull.value)
    B = []
    axis = (principal(s).Iz,) * 2 if s.kind == "L" else (s.Ix, s.Iy)                      # one angle bends to its weakest side
    for column, length, inertia in ((5, long["Lx"], axis[0]), (4, long["Ly"], axis[1])):   # 503.2.1.2, K1 = 1.0
        euler = math.pi ** 2 * d.soft * nscp.E * inertia / max(length, 1.0) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            b1 = np.where(pushed < euler, _moment_factor(d, column) / (1 - pushed / euler), np.inf)
        B.append(np.where(pushed > 0, np.maximum(b1, 1.0), 1.0)[:, None])
    mx, my = (np.where(np.abs(m) > 0, b, 0.0) * np.abs(m) for b, m in zip(B, (M3, M2)))      # no moment, nothing to amplify
    if s.kind == "L":                                                                   # 506.10: about its principal axes
        q = principal(s)
        mx, my = mx * q.cos + my * q.sin, mx * q.sin + my * q.cos
    p, rx, ry = np.abs(P) / Pc, mx / np.maximum(Mcx, 1e-9), my / max(minor.value, 1e-9)
    if s.kind == "round":                                                               # one moment, whatever its direction
        rx, ry = np.hypot(rx, ry), np.zeros_like(ry)
    bend = rx + ry
    plain_sum = s.kind in ("L", "2L")                                                   # outside the shapes of 508.1.1
    together = p + bend if plain_sum else np.where(p >= 0.2, p + 8 / 9 * bend, p / 2 + bend)

    def worst(name, ratio, clause) -> tuple[int, int]:
        k = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        ratios[name] = (float(ratio[k]), d.combos[k[0]], float(x[k[1]]), clause)
        return k

    at = worst("Axial and bending", together, "508.2 (AISC H2)" if plain_sum else "508.1.1 (AISC H1.1)")
    Lv = d.length / 2
    vx, vy = nscp.shear(s, Fy, Lv), nscp.shear(s, Fy, Lv, minor=True)
    v2, v3 = np.abs(V2) / max(vx.value, 1e-9), np.abs(V3) / max(vy.value, 1e-9)
    shear = np.hypot(v2, v3) if s.kind == "round" else np.maximum(v2, v3)
    at_v = worst("Shear", shear, vx.clause if v2.max() >= v3.max() else vy.clause)
    values = {"long": long, "KLx": KLx, "KLy": KLy, "compression": squash, "tension": pull, "minor": minor, "shear2": vx, "shear3": vy,
              "plain": ltb["plain"], "Mcx": float(Mcx[at]), "Cb": float(ltb["Cb"][at]), "Lb": float(ltb["Lb_at"][at]),
              "forces": F[at], "B1": (float(B[0][at[0], 0]), float(B[1][at[0], 0])), "parts": (float(p[at]), float(rx[at]), float(ry[at])),
              "V": F[at_v], "Pc": float(Pc[at]), "push": float(pushed.max()), "pull": float(max(P.max(), 0.0)), "spectral": bool(d.spectral[at[0]])}
    if stitch:
        values["stitches"] = stitch
        if stitch["why"]:
            problems.append(stitch["why"])
        if stitch["clause"].startswith("526"):
            notes.append("connectors of a brace of a special frame, for the engineer to detail: none that is bolted in the middle quarter of the "
                         "clear length, and together at least as strong in shear as one angle in tension (NSCP 526.2.5)")
    if leg:
        values["leg"] = leg
        if leg == "centroid" and values["push"] + values["pull"] > 0.01 * Fy * s.A:
            notes.append("one angle taken as loaded through its centroid: a connection by one leg bends it (NSCP 505.5, 508.2)")
        if leg != "centroid" and values["push"] > 0.01 * Fy * s.A:
            KLr, uneven = squash.notes["KLr"], max(s.d, s.b) / min(s.d, s.b)
            ratios[ANGLE[0]] = (KLr / nscp.MOST_ANGLE, f"KL/r {KLr:.0f}, at most {nscp.MOST_ANGLE:.0f}", 0.0, "505.5(1) (AISC E5)")
            if uneven >= nscp.LEG_RATIO:                                                # its eccentricity is to be designed for
                ratios[ANGLE[1]] = (max(uneven / nscp.LEG_RATIO, 1.001), f"1 to {uneven:.2f}, less than {nscp.LEG_RATIO}", 0.0, "505.5(3) (AISC E5)")
    if values["pull"] > 0.01 * Fy * s.A:
        thin = max(long["Lx"], long["Ly"]) / principal(s).rz if s.kind == "L" else max(long["Lx"] / s.rx, long["Ly"] / s.ry)
        if thin > LONG_TIE:
            notes.append(f"L/r is {thin:.0f}: preferably not over 300 in tension (NSCP 504.1)")
    if np.abs(T).max() > 0:
        _torsion(d, s, Fy, ltb, worst, values, (p, bend, shear), (P, V2, V3, mx, my), max(squash.value, 1e-9), Mcx)
        if s.kind in OPEN and "torque" in values:
            notes.append("the warping from its torsion is not in the check: load it through its shear centre, or hold it against twisting")
    sagging(d, s.A if d.deflection.get("truss") else s.Ix, options, ratios, values)
    if d.role is not None:
        values["seismic"] = member_checks(d.role, d, s, steel, options, long, squash, pull, ratios, problems, notes, given)
    judge(d, options, ratios, problems)
    if values["push"] > 0.01 * Fy * s.A and squash.notes.get("KLr", 0) > SLENDER:
        notes.append(f"KL/r is {squash.notes['KLr']:.0f}: preferably not over 200 (NSCP 505.2)")
    if d.curved == "plan":
        notes.append("curved in plan: the unbraced length is measured along the arc")
    return Check(ratios, values, problems, notes)


def sagging(d: Demand, stiff: float, options: SteelOptions, ratios: dict, values: dict) -> None:
    """The deflections with the inertia (or the area, of a truss chord) ``stiff`` instead of the analysed one."""
    if not d.deflection:
        return
    q = d.deflection
    size = {k: q[k] * q["inertia"] / stiff for k in ("live", "total")}
    values["deflection"] = {**size, "span": q["span"], "cantilever": q["cantilever"], "truss": q.get("truss", False)}
    for name, k, limit in (("Live load deflection", "live", options.live_limit), ("Total deflection", "total", options.total_limit)):
        ratios[name] = (size[k] / (q["span"] / limit), "service loads", 0.0, f"512.3; L/{limit:g} given by the engineer")


def judge(d: Demand, options: SteelOptions, ratios: dict, problems: list[str]) -> None:
    """What is over its limit."""
    if d.unstable and d.kind == "column":
        problems.append(d.unstable)
    for name, (ratio, combo, _, clause) in ratios.items():
        limit = 1.0 if "deflection" in name or name in PROPORTION else options.target_ratio
        if not ratio <= limit + EXACT:
            problems.append(f"{name.upper()}: {'BUCKLES' if math.isinf(ratio) else f'{ratio:.2f}'} ({combo}) (NSCP {clause})")


def _torsion(d, s, Fy, ltb, worst, values, parts, forces, Pn, Mcx) -> None:
    p, bend, shear = parts
    P, V2, V3, mx, my = forces
    fixed, loose = d.torque
    T = np.abs(fixed) + loose
    if s.kind in OPEN:                                                                  # without its warping, which 508.3.3 also counts
        each = nscp.plain_torsion(s)
        if T.max() * each >= SMALL_TORSION:
            k = worst("Torsion with the shear", shear + T * each / (0.54 * Fy), "508.3.3 (AISC H3.3)")
            values["torque"] = float(T[k])
        return
    if s.kind != "I":
        strength = nscp.torsion(s, Fy, d.length)
        t = T / max(strength.value, 1e-9)
        values["torsion"] = strength
        worst("Torsion", t, "508.3.1 (AISC H3.1)")
        if (t > 0.2).any():
            k = worst("Torsion with the other forces", np.where(t > 0.2, p + bend + (shear + t) ** 2, 0.0), "508.3.2 (AISC H3.2)")
            values["torque"] = float(T[k])
        return
    if T.max() * s.tf / s.J < SMALL_TORSION:
        return
    # warping free at both ends, and held where the flanges are welded: the larger stress of the two counts
    ways = [(False, False)] + ([d.held] if any(d.held) else [])
    stress = {}
    for held in ways:
        w = warping(s, d.x, held)
        for name in ("normal", "pure_flange", "pure_web", "warping_shear"):
            m = getattr(w, name)
            v = np.abs(fixed @ m.T) + loose @ np.abs(m).T
            stress[name] = np.maximum(stress[name], v) if name in stress else v
    web, flange = shear_stress(s)
    bx, by, axial = mx / s.Sx, my / s.Sy, np.abs(P) / s.A
    # AISC Design Guide 9 (4.22): bending sideways and warping grow as the beam comes near its elastic buckling
    elastic = nscp.PHI_B * nscp.elastic_ltb(s, ltb["Lb"]) if ltb["Lb"] > 0 else math.inf
    with np.errstate(divide="ignore"):
        grow = np.where(bx < elastic, 1 / (1 - bx / elastic), np.inf)
    side = grow * (by + stress["normal"])
    limit = 0.9 * Fy
    clause = "508.3.3 (AISC H3.3)"
    k = worst("Torsion: normal stress", (axial + bx + side) / limit, clause)
    values["stress"] = {"axial": float(axial[k]), "M3": float(bx[k]), "M2": float(by[k]), "warping": float(stress["normal"][k]),
                        "grow": float(grow[k]), "torque": float(T[k]), "limit": limit}
    worst("Torsion: buckling", np.where(P < 0, np.abs(P) / Pn, axial / limit) + mx / np.maximum(Mcx, 1e-9) + side / limit, clause)
    tau = np.maximum(np.abs(V2) * web + stress["pure_web"],
                     np.abs(V2) * flange + np.abs(V3) * 0.75 / (s.bf * s.tf) + stress["pure_flange"] + stress["warping_shear"])
    k = worst("Torsion: shear stress", tau / (0.6 * limit), clause)
    values["stress"].update(shear=float(tau[k]), shear_limit=0.6 * limit)


# ---- tables ----
def end_forces(demands: dict[str, Demand]) -> pd.DataFrame:
    """For each end of each member: the combination that gives the largest of each force, with the other forces of it."""
    rows = []
    for d in demands.values():
        for end, k in (("I", 0), ("J", -1)):
            F = d.forces[:, k] * UNITS
            F = np.column_stack([F[:, :3], np.sign(F[:, 3]) * (np.abs(d.torque[0][:, k]) + d.torque[1][:, k]) * UNITS[3], F[:, 4:]])
            wanted = [("compression", -F[:, 0]), ("tension", F[:, 0]), *((f"{n}", np.abs(F[:, q])) for q, n in enumerate(FORCES) if q)]
            for what, size in wanted:
                n = int(np.argmax(size))
                if size[n] > 0.05:
                    rows.append([d.story, d.name, d.section, end, what, d.combos[n], *(np.round(F[n], 1) + 0.0)])
    return pd.DataFrame(rows, columns=["Story", "Member", "Section", "End", "Largest", "Combination", "P (kN)", "V2 (kN)", "V3 (kN)",
                                       "T (kN-m)", "M2 (kN-m)", "M3 (kN-m)"])


def member_kind(d: Demand) -> str:
    """beam, column, brace, chord or web."""
    return d.kind if not d.truss else "chord" if d.kind == "beam" else "web"


def _row(d: Demand, c: Check, material: str, shape: str) -> dict:
    v = c.values
    P, V2, _, T, M2, M3 = v["forces"] * UNITS
    seismic = v.get("seismic") or {}
    plain = {n: r for n, r in c.ratios.items() if n in ("Axial and bending", "Shear", *COLD_CHECKS) or "orsion" in n}
    rules = {n: r for n, r in c.ratios.items() if n not in plain and "deflection" not in n and n not in (*ANGLE, WIDTHS)}
    rule = max(rules, key=lambda n: rules[n][0]) if rules else ""
    combined = max((r for n, r in plain.items() if n != "Shear"), key=lambda r: r[0])
    q = v.get("deflection", {})
    governing = max(c.ratios, key=lambda n: c.ratios[n][0])
    return {"Story": d.story, "UniqueName": d.name, "Kind": member_kind(d), "Section": d.section, "Shape": shape, "Steel": material,
            "Length (mm)": round(d.length), "KLx (mm)": round(v["KLx"]), "KLy (mm)": round(v["KLy"]), "Lb (mm)": round(v["Lb"]),
            "Cb": round(v["Cb"], 2), "Pu (kN)": round(float(P), 1) + 0.0, "Mu3 (kN-m)": round(float(M3), 1) + 0.0,
            "Mu2 (kN-m)": round(float(M2), 1) + 0.0, "Tu (kN-m)": round(float(T), 2) + 0.0, "phiPn (kN)": round(v["compression"].value / 1e3, 1),
            "phiMn3 (kN-m)": round(v["Mcx"] / 1e6, 1), "phiMn2 (kN-m)": round(v["minor"].value / 1e6, 1),
            "Strength ratio": round(combined[0], 3), "Combination": combined[1], "Vu2 (kN)": round(float(abs(v["V"][1])) / 1e3, 1),
            "phiVn2 (kN)": round(v["shear2"].value / 1e3, 1), "Shear ratio": round(c.ratios["Shear"][0], 3),
            "Live deflection (mm)": round(q["live"], 1) if q else None, "Total deflection (mm)": round(q["total"], 1) if q else None,
            "Deflection ratio": round(max(r[0] for n, r in c.ratios.items() if "deflection" in n), 3) if q else None,
            "Frame": seismic.get("frame", ""), "Seismic check": rule, "Seismic ratio": round(rules[rule][0], 3) if rule else None,
            "Connectors": v["stitches"]["n"] if "stitches" in v else None, "Governed by": governing, "Ratio": round(c.ratio, 3), "Status": "OK" if c.passed else "FAIL",
            "Reason": "; ".join(c.problems), "Notes": "; ".join(c.notes)}


def overstrength(options: SteelOptions, system: str, kinds: tuple[str, str]) -> float:
    """Omega0 of the system in criteria.yaml; of the steel frames themselves when it is a system of concrete."""
    from design.criteria.code_config import ALL_SYSTEMS

    if options.omega0 != "auto":
        return float(options.omega0)
    own = {s.key: s.omega0 for s in ALL_SYSTEMS}
    if str(system).upper().startswith("S") and str(system).upper() in own:
        return own[str(system).upper()]
    return max([{"SMRF": own["SC1"], "OMRF": own["SC3"], "SCBF": own["SB3"], "OCBF": own["SB4"]}[k] for k in kinds if k], default=1.0)


def system_findings(analysis, system: str, kinds: tuple[str, str]) -> tuple[list[str], list[str]]:
    """(what is not permitted, what is to be looked at) of the system as a whole: NSCP Table 208-11B."""
    from design.criteria.code_config import ALL_SYSTEMS

    b, s, problems, notes = analysis.building, analysis.settings.seismic, [], []
    row = next((q for q in ALL_SYSTEMS if q.key == str(system).upper()), None)
    if s is None or row is None or not any(kinds):
        return problems, notes
    if not row.key.startswith("S"):
        notes.append(f"the system of criteria.yaml is of concrete ({row.name}), and the steel frames are {' and '.join(k for k in kinds if k)}: "
                     "name the system that carries the earthquake, R and Omega0 follow from it (NSCP 208.4.6)")
        return problems, notes
    height = (max(q.elevation for q in b.stories) - b.base) / 1000.0
    zone4 = s.zone_factor >= 0.3999
    limit = row.zone4 if zone4 else row.zone2
    where = f"seismic zone {4 if zone4 else 2} (NSCP Table 208-11B)"
    if limit == 0:
        problems.append(f"{row.name}: not permitted in {where}")
    elif limit is not None and height > limit:
        problems.append(f"{row.name}: {height:.1f} m high, at most {limit:.0f} m in {where}")
    if abs(s.r - row.r) > 0.05:
        notes.append(f"R = {s.r:g} in criteria.yaml, {row.r:g} in NSCP Table 208-11B for {row.name}")
    return problems, notes


def design_steel(analysis, connector, names: list[str], options: SteelOptions, pattern_factor: float | None = 0.75,
                 reductions: dict[str, float] | None = None, system: str = "", rho: float = 1.0) -> SteelDesign | None:
    """The steel members of the model; None when it has none. ``system``: the key of Table 208-11 in criteria.yaml."""
    b = analysis.building
    if not any(b.sections[f.section].steel for f in b.frames.values()):
        return None
    kinds = systems(system, options.moment_frames, options.braced_frames)
    framing = Framing(analysis)
    frames = Frames(analysis, framing, kinds)
    wrong = sorted(n for n in frames.roles if b.sections[b.frames[n].section].shape.kind in COLD)
    if wrong:
        raise ValueError(f"{', '.join(wrong)}: a cold-formed shape cannot be a member of a steel frame that carries the earthquake (NSCP Part 2A): "
                         "pin its ends, or take another shape")
    notes, stability, used = list(frames.notes), None, analysis
    forces = CombinedForces(analysis, connector, names, pattern_factor, reductions or {}, rho)
    if analysis.notional:
        stability = assess(analysis, forces.patterns(), options.stability)
        if stability.method == "direct":
            used = direct_analysis(analysis)
            notes.append(f"second-order drift up to {stability.ratio:.2f} times the first-order one: forces of the steel members from a "
                         "direct analysis with 0.8 EI and 0.8 EA and notional loads of 0.003 of the gravity load (NSCP A-7 (AISC App. 7))")
        notes += stability.notes
        forces = CombinedForces(used, connector, names, pattern_factor, reductions or {}, rho, stability)
    demands = gather(analysis, connector, forces, options, frames)
    for d in demands.values():
        if stability is not None:
            d.soft, d.unstable = 0.8 if stability.method == "direct" else 1.0, stability.problem
    omega = overstrength(options, system, kinds)
    lines = fill_roles(frames, demands, forces, options, omega)["lines"] if frames.roles else None
    broken, looked = system_findings(analysis, system, kinds)
    wrong = sorted(str(k) for k in options.members or {} if not any(fnmatchcase(n, str(k)) for n in demands))
    if wrong:
        raise ValueError(f"design.yaml steel members: {', '.join(wrong)} are not steel members of the model")
    checks, rows = {}, []
    for name, d in demands.items():
        s = b.sections[d.section]
        checks[name] = c = check(d, s.shape, b.materials[s.material], options)
        rows.append(_row(d, c, s.material, s.shape.name))
    return SteelDesign(pd.DataFrame(rows), checks, demands, end_forces(demands), options, notes + looked, kinds, omega, stability,
                       joint_table(frames, demands) if kinds[0] else None, connection_table(frames, demands) if frames.roles else None,
                       lines if lines is not None and len(lines) else None, broken)


def lightest(d: Demand, shapes: list[Shape], steel, options: SteelOptions) -> tuple[Shape | None, Check | None]:
    """The first of ``shapes`` (lightest first) that passes with these forces."""
    for s in shapes:
        c = check(d, s, steel, options)
        if c.passed:
            return s, c
    return None, None


def without_steel(tables: dict, b) -> dict:
    """The sdt tables with no section and no forces for the steel members. They stay in CONNECTIVITY: sdt then takes a steel
    beam as something that holds a concrete column sideways and does not bend it, and a steel column as a support."""
    steel = {f.name for f in b.frames.values() if b.sections[f.section].steel}
    if not steel:
        return tables
    out = dict(tables)
    for key in ("FRAME DATA", "FACTORED LOADS", "SERVICE LOADS"):
        t = out.get(key)
        if t is not None and "UniqueName" in t:
            kept = t[~t["UniqueName"].astype(str).isin(steel)].reset_index(drop=True)
            kept.attrs = t.attrs
            out[key] = kept
    return out
