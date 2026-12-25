"""One linear analysis of a building: every load case solved, forces at every station."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from osd.analysis.engine import Engine, Modes
from osd.analysis.piers import Cut, cuts, pier_forces
from osd.loads.gravity import PatternLoads
from osd.loads.lateral import (Seismic, SeismicForces, Wind, cqc, cqc_matrix, nscp_spectrum,
                               seismic_floor_forces, static_forces, wind_steps)
from osd.model.building import G, Building
from osd.model.mesh import Mesh, build_mesh
from osd.results.story import story_levels

NOTIONAL = 0.002                      # of the gravity load, sideways (NSCP 503.2.2.1)


@dataclass
class Case:
    """One load case (or one step of it). ``U``: (nodes + floors, 6). ``F``: (stations, 6),
    P V2 V3 T M2 M3. ``R``: (nodes, 6) reactions. Spectrum cases hold the positive maxima."""

    name: str
    kind: str                         # "LinStatic" or "LinRespSpec"
    U: np.ndarray
    F: np.ndarray
    R: np.ndarray
    step: int | None = None
    floor_forces: np.ndarray | None = None
    story: np.ndarray | None = None   # spectrum only: story (V along X, V along Y, T)
    W: np.ndarray | None = None       # (wall cuts, 6): pier forces P V2 V3 T M2 M3
    D: np.ndarray | None = None       # (joints with one below, 2): story drift over height in X and Y
    base: np.ndarray | None = None    # spectrum only: base shear along X and Y


@dataclass
class Settings:
    """What to run beside the gravity patterns. Names follow the ETABS model."""

    seismic: Seismic | None = None
    wind: Wind | None = None
    seismic_cases: dict[str, tuple[str, int, bool]] = field(default_factory=lambda: {
        "EQXPE": ("X", 1, True), "EQXNE": ("X", -1, True), "EQYPE": ("Y", 1, True), "EQYNE": ("Y", -1, True),
        "EQXSD": ("X", 0, False), "EQYSD": ("Y", 0, False)})      # 0: both eccentricities, two steps
    wind_cases: tuple[str, ...] = ("WX",)
    spectra: dict[str, tuple[str, float | None]] = field(default_factory=lambda: {
        "RSAX": ("X", None), "RSAY": ("Y", None), "RSAXD": ("X", None), "RSAYD": ("Y", None)})
    spectrum_ratio: float = 1.0       # of the static base shear (NSCP 208.5.3.5.4)
    modes: int = 12
    amplify: dict[str, dict[str, float]] = field(default_factory=dict)   # Ax: direction -> story -> factor
    pdelta: bool = True
    periods: dict[str, float] = field(default_factory=dict)   # direction -> period for the static forces, instead of the model's


@dataclass
class Analysis:
    building: Building
    mesh: Mesh
    loads: PatternLoads
    engine: Engine
    settings: Settings
    cases: list[Case]
    modes: Modes | None
    statics: dict[str, SeismicForces]
    scales: dict[str, float]
    station_index: np.ndarray         # element of each station
    station_x: np.ndarray             # distance from node I of the element
    piers: list[Cut] = field(default_factory=list)
    seconds: float = 0.0
    # gravity pattern -> direction -> member forces under 0.002 of its load sideways (NSCP 503.2.2.1); with steel columns only
    notional: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    loose: np.ndarray = field(default_factory=lambda: np.zeros(0, int))      # joints with mass on no floor
    floor_chords: list = field(default_factory=list)      # rows of the stations of truss chords in a rigid floor: P from the webs

    def case(self, name: str, step: int | None = None) -> Case:
        return next(c for c in self.cases if c.name == name and (step is None or c.step == step))

    def names(self) -> list[str]:
        return list(dict.fromkeys(c.name for c in self.cases))


class Recovery:
    """Member forces at all stations from joint displacements, in one matrix product."""

    def __init__(self, mesh: Mesh):
        self.elements, self.b, self.pieces = mesh.elements, mesh.building, mesh.pieces
        rows, index, x = [], [], []
        self.first = []
        for k, e in enumerate(mesh.elements):
            self.first.append(len(index))
            rows.append(e.recovery())
            index += [k] * len(e.stations)
            x += e.stations.tolist()
        self.matrix = np.concatenate(rows) if rows else np.zeros((0, 6, 12))
        self.index, self.x = np.array(index, int), np.array(x)
        self.ends = np.array([[e.ni, e.nj] for e in mesh.elements])
        ends = []                                     # P at the lower end, for P-Delta
        for e in mesh.elements:
            k, _ = e.stiffness()
            ends.append(-(k[0] @ e.rigid() @ e.turn()))
        self.axial = np.array(ends)
        self.hidden = []                              # what a rigid floor takes out of the chords of trusses in it

    def chords_in_floors(self, floors) -> None:
        """A chord in a rigid floor has no axial force in the analysis: the floor has it. It is worked out from the webs of the
        truss, joint by joint from the free end of the chord. Other forces of the floor in this chord are not in it."""
        b, on = self.b, {}
        for k, f in enumerate(floors):
            on.update({int(n): k for n in f.nodes})
        for t in b.trusses.values():
            webs: dict[int, list[tuple[int, np.ndarray]]] = {}
            for name in (*t.members.get("web", ()), *t.members.get("post", ())):
                own = self.pieces[name]
                e, last = self.elements[own[0]], self.elements[own[-1]]
                webs.setdefault(e.ni, []).append((self.first[own[0]], e.R[0]))
                webs.setdefault(last.nj, []).append((self.first[own[-1]] + len(last.stations) - 1, -last.R[0]))
            for part in ("top", "bottom"):
                terms: list[tuple[int, float]] = []
                for k in (k for name in t.members.get(part, ()) for k in self.pieces[name]):
                    e = self.elements[k]
                    if on.get(e.ni, -1) != on.get(e.nj, -2):
                        terms = []
                        continue
                    terms = terms + [(row, -float(way @ e.R[0])) for row, way in webs.get(e.ni, ())]
                    if len(e.stations):
                        self.hidden.append((slice(self.first[k], self.first[k] + len(e.stations)), terms))

    def report_pdelta(self, springs) -> None:
        """Column shears are reported with the P-Delta part (as ETABS): they add up to the story
        shear, while the slope of the moments is the shear of the member alone."""
        rate: dict[tuple[int, int], float] = {}
        for low, high, r, *_ in springs:
            rate[low, high] = r
        for k, e in enumerate(self.elements):
            r = rate.get((e.ni, e.nj)) or rate.get((e.nj, e.ni))
            if r and len(e.stations):
                turn = e.turn()
                a = slice(self.first[k], self.first[k] + len(e.stations))
                self.matrix[a, 1] -= r * (turn[7] - turn[1])
                self.matrix[a, 2] -= r * (turn[8] - turn[2])

    def _member_u(self, U: np.ndarray) -> np.ndarray:
        return U[self.ends].reshape(len(self.elements), 12)

    def forces(self, U: np.ndarray, pieces: dict | None = None) -> np.ndarray:
        out = np.einsum("sij,sj->si", self.matrix, self._member_u(U)[self.index])
        for k, local in (pieces or {}).items():
            e = self.elements[k]
            if len(e.stations):
                a = self.first[k]
                out[a:a + len(e.stations)] += e.loaded(local)
        for rows, terms in self.hidden:
            out[rows, 0] = sum((c * out[row, 0] for row, c in terms), 0.0)
        return out

    def axial_start(self, U: np.ndarray, pieces: dict) -> np.ndarray:
        out = np.einsum("ej,ej->e", self.axial, self._member_u(U))
        for k, local in pieces.items():
            _, f0 = self.elements[k].stiffness(local)
            out[k] -= f0[0]
        return out


class JointDrift:
    """Story drift over height of every joint with a joint straight below, top story first."""

    def __init__(self, mesh: Mesh):
        levels = story_levels(mesh.building, np.array(mesh.xyz))
        self.top = np.concatenate([s.joints[s.below >= 0] for s in levels]).astype(int)
        self.below = np.concatenate([s.below[s.below >= 0] for s in levels]).astype(int)
        self.height = np.concatenate([np.full(int((s.below >= 0).sum()), s.height) for s in levels])[:, None]

    def __call__(self, U: np.ndarray) -> np.ndarray:
        return (U[self.top, :2] - U[self.below, :2]) / self.height


def merge(loads: PatternLoads, factors: dict[str, float]) -> dict[int, tuple]:
    out: dict[int, tuple] = {}
    for name, factor in factors.items():
        for k, local in loads.pieces[name].items():
            lists = out.setdefault(k, ([], [], []))
            for d in range(3):
                lists[d].extend((a, b, factor * p, factor * q) for a, b, p, q in local[d])
    return out


def analyze(b: Building, settings: Settings, log=lambda text: None) -> Analysis:
    start = time.perf_counter()
    mesh = build_mesh(b)
    loads = PatternLoads(mesh)
    for warning in loads.warnings:
        log("WARNING " + warning)
    engine = Engine(mesh, loads.mass(b.mass_source))
    by_story = {s.name: s.elevation for s in b.stories}
    recovery = Recovery(mesh)
    recovery.chords_in_floors(engine.floors)
    log(f"{len(mesh.xyz)} nodes, {len(mesh.elements)} members, {len(mesh.shells)} shells")
    if settings.pdelta and b.pdelta:
        pieces = merge(loads, b.pdelta)
        rounds = engine.set_pdelta(loads.combine(b.pdelta), lambda U: recovery.axial_start(U, pieces))
        log(f"P-Delta settled in {rounds} rounds. The structure buckles at {engine.buckling:.1f} times its loads" if np.isfinite(engine.buckling)
            else f"P-Delta settled in {rounds} rounds")
        recovery.report_pdelta(engine.springs)
    engine.build()
    high = engine.xyz[:, 2] > b.base + 1.0
    modes = engine.modes(settings.modes) if engine.floors or engine.node_mass[high].any() else None      # a shed has no floor
    engine.build()

    cases: list[Case] = []
    piers = cuts(mesh)
    drift = JointDrift(mesh)
    reactions = [np.zeros((len(mesh.xyz), 6))]

    def static(name, nodal, floor=None, pieces=None, step=None):
        U = engine.solve(nodal, floor)
        shells = engine.shell_forces
        if name in loads.shell_weight:                # the weight of a shell acts inside it, not on its joints
            shells = shells.copy()
            shells[:, :, 2] += loads.shell_weight[name][:, None] / 4
        total = engine.reactions()
        R, reactions[0] = total - reactions[0], total
        case = Case(name, "LinStatic", U, recovery.forces(U, pieces), R, step, floor,
                    W=pier_forces(mesh, piers, shells), D=drift(U))
        cases.append(case)
        return case

    empty = np.zeros((len(mesh.xyz), 6))
    for name, pattern in b.patterns.items():
        if pattern.kind not in ("Seismic", "Wind", "Seismic (Drift)"):
            static(name, loads.nodal[name], None, loads.pieces[name])
    notional: dict[str, dict[str, np.ndarray]] = {}
    if any(f.kind == "column" and b.sections[f.section].steel for f in b.frames.values()):
        for name in [c.name for c in cases]:
            down = np.maximum(-loads.nodal[name][:, 2], 0.0)
            for column, direction in enumerate("XY"):
                nodal = empty.copy()
                nodal[:, column] = NOTIONAL * down
                notional.setdefault(name, {})[direction] = static("notional", nodal).F
                cases.pop()

    statics: dict[str, SeismicForces] = {}
    loose = np.zeros(0, int)
    if settings.seismic and modes is not None:
        s = settings.seismic
        base = by_story.get(s.bottom, b.base)
        on_floor = np.zeros(len(mesh.xyz), bool)
        for f in engine.floors:
            on_floor[f.nodes] = True
        loose = np.flatnonzero(~on_floor & (engine.node_mass > 0) & (engine.xyz[:, 2] > base + 1.0))
        for name, (direction, sign, capped) in settings.seismic_cases.items():
            column = 0 if direction == "X" else 1
            period = settings.periods.get(direction) or float(modes.periods[int(np.argmax(modes.mass_ratio[:, column]))])
            force = static_forces(s, direction, period, engine.floors, base, capped, by_story.get(s.top),
                                  (engine.xyz[loose, 2], engine.node_mass[loose]))
            statics[name] = force
            nodal = empty.copy()
            nodal[loose, column] = force.loose
            for n, e in enumerate([sign] if sign else [1, -1]):
                floor = seismic_floor_forces(force, engine.floors, e * s.eccentricity, settings.amplify.get(direction))
                static(name, nodal, floor, step=None if sign else n + 1)
    # wind: the forces on the floors of the four steps, with the loads that the model gives in a pattern of this name (roof
    # uplift, pressure on a shed) in each of them
    given = [n for n, p in b.patterns.items() if p.kind == "Wind" and (np.abs(loads.nodal[n]).max() > 0 or loads.pieces[n])]
    if settings.wind and engine.floors:
        w = settings.wind
        steps = wind_steps(w, engine.floors, by_story.get(w.bottom, b.base), [(z, n) for n, z in by_story.items()])
        for name in settings.wind_cases:
            nodal, pieces = (loads.nodal[name], loads.pieces[name]) if name in given else (empty, None)
            for n, (_, floor) in enumerate(steps):
                static(name, nodal, floor, pieces, step=n + 1)
    if settings.wind:
        top = max((f.z for f in engine.floors), default=b.base)
        crown = max(engine.xyz[:, 2])
        if not engine.floors and not given:
            log("WARNING no wind on the building: it has no floor to push at. Give the wind as loads in patterns WX and WY "
                "of the model, that on a roof in WUP and WDOWN")
        elif not engine.floors and len(given) < len(settings.wind_cases) + 1:
            log(f"WARNING the only wind is that of the loads in {', '.join(given)}: the building has no floor that the calculated wind pushes at")
        elif crown > top + 1000.0:
            log(f"WARNING the calculated wind stops at the top floor, {(crown - top) / 1e3:.1f} m under the highest joint: give the wind on what "
                "is above as loads in the patterns WX and WY of the model, that on a roof in WUP and WDOWN")
    for name in given:
        if not any(c.name == name for c in cases):
            static(name, loads.nodal[name], None, loads.pieces[name])
    scales = {}
    if settings.seismic and modes is not None and settings.spectra:
        scales = _spectra(settings, engine, modes, recovery, statics, cases, static, piers, drift)
    return Analysis(b, mesh, loads, engine, settings, cases, modes, statics, scales, recovery.index, recovery.x, piers,
                    time.perf_counter() - start, notional, loose, [rows for rows, _ in recovery.hidden])


def _spectra(settings, engine, modes, recovery, statics, cases, static, piers, drift) -> dict[str, float]:
    """Response spectrum cases: modes by CQC, then the accidental torsion added as absolute values."""
    s = settings.seismic
    periods, values = nscp_spectrum(s.ca, s.cv)
    omega = np.sqrt(modes.omega2)
    rho = cqc_matrix(omega, 0.05)
    sa = np.interp(modes.periods, periods, values)                  # g, straight lines as ETABS
    modal_F = np.array([recovery.forces(shape) for shape in modes.shapes])
    n = len(engine.xyz)
    out = {}
    m = engine.mass_matrix
    inertia = modes.shapes[:, :, [0, 1, 5]] * m[None] * modes.omega2[:, None, None]   # force per unit amplitude
    levels = np.array([f.z for f in engine.floors])
    twist = ([], [], [], [], [])                                            # response to a unit torque on each floor
    for k in range(len(engine.floors)):
        floor = np.zeros((len(engine.floors), 3))
        floor[k, 2] = 1e9
        c = static("torque", np.zeros((n, 6)), floor)
        cases.pop()
        for store, value in zip(twist, (c.U, c.F, c.R, c.W, c.D)):
            store.append(value / 1e9)
    if not engine.floors:                                                   # no floor to turn
        twist = tuple([np.zeros_like(x)] for x in (cases[0].U, cases[0].F, cases[0].R, cases[0].W, cases[0].D))
    twist = tuple(np.array(x) for x in twist)
    modal_D = np.array([drift(shape) for shape in modes.shapes])
    modal_R, modal_W = [], []
    for shape, w in zip(modes.shapes, modes.omega2):
        modal_R.append(engine.modal_reactions(shape, w))
        modal_W.append(pier_forces(engine.mesh, piers, engine.shell_forces))
    modal_R, modal_W = np.array(modal_R), np.array(modal_W)
    for name, (direction, scale) in settings.spectra.items():
        column = 0 if direction == "X" else 1
        amplitude = modes.participation[:, column] * sa / modes.omega2  # for a scale of 1 mm/s2 per g
        force = inertia * amplitude[:, None, None]                   # (modes, nodes + floors, 3)
        shear = force.sum(axis=1)
        dynamic = cqc(shear, rho)[column]
        if scale is None:
            drift = name.endswith("D")
            target = next(f.base_shear for f in statics.values() if f.direction == direction and
                          drift == (f.period > 1.3 * f.period_a + 1e-9 or f is statics.get(f"EQ{direction}SD")))
            scale = max(settings.spectrum_ratio * target / dynamic, G * s.importance / s.r)
        out[name] = scale
        U = cqc(modes.shapes * amplitude[:, None, None], rho) * scale
        F = cqc(modal_F * amplitude[:, None, None], rho) * scale
        # accidental torsion: story torques (floor force times eccentricity, summed down) are combined
        # over the modes; their steps are applied to the floors as one static load, added in absolute value
        across = np.array([f.width[1 if direction == "X" else 0] for f in engine.floors])
        amplify = settings.amplify.get(direction, {})
        arm = across * s.eccentricity * np.array([amplify.get(f.story, 1.0) for f in engine.floors])
        torque = force[:, n:, column] * arm                          # (modes, floors)
        below = levels[None, :] >= levels[:, None] - 1.0             # (story, floors at or above it)
        story_torque = cqc(torque @ below.T, rho) * scale
        order = np.argsort(-levels)
        steps = np.zeros(len(levels))
        steps[order] = np.diff(story_torque[order], prepend=0.0)
        if not len(levels):
            steps = np.zeros(1)
        tU, tF, tR, tW, tD = (np.abs(np.einsum("f,f...->...", steps, x)) for x in twist)
        story = np.zeros((len(levels), 3))
        for k, z in enumerate(levels):
            above = np.concatenate([engine.xyz[:, 2] >= z - 1.0, levels >= z - 1.0])
            xy = np.concatenate([engine.xyz[:, :2], [[f.x, f.y] for f in engine.floors]])
            fx, fy = force[:, above, 0], force[:, above, 1]
            t = force[:, above, 2].sum(1) + (fy * xy[above, 0] - fx * xy[above, 1]).sum(1)
            story[k] = cqc(np.stack([fx.sum(1), fy.sum(1), t], axis=1), rho) * scale
            story[k, 2] += story_torque[k]
        R = cqc(modal_R * amplitude[:, None, None], rho) * scale
        cases.append(Case(name, "LinRespSpec", U + tU, F + tF, R + tR, None, steps, story,
                          cqc(modal_W * amplitude[:, None, None], rho) * scale + tW,
                          cqc(modal_D * amplitude[:, None, None], rho) * scale + tD,
                          base=cqc(shear[:, :2], rho) * scale))
    return out
