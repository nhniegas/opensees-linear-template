"""Design of the steel members of an analysed building to NSCP 2015 chapter 5 (LRFD).

The forces come straight from the load cases, not from the envelopes sdt designs concrete beams with: the axial force, the
moments and the torsion in one check belong to one combination. A spectrum has no signs, so its axial force and its strong-axis
moment are taken both ways, and its other forces with the worse sign.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from itertools import product

import numpy as np
import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.steel import nscp
from osd.steel.framing import Bracing, Framing
from osd.steel.shapes import Shape
from osd.steel.torsion import shear_stress, warping

FORCES = ("P", "V2", "V3", "T", "M2", "M3")
UNITS = np.array([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6])            # to kN and kN-m
SMALL_TORSION = 1.0                                               # MPa of plain Saint-Venant stress: less is not looked at
SLENDER = 200.0                                                   # 505.2, user note: preferably not more
OVERRIDES = ("Kx", "Ky", "Lx", "Ly", "Lb", "Cb")
EXACT = 1e-6


@dataclass
class SteelOptions:
    """``steel:`` in design.yaml."""

    slab_braces_beams: bool = False        # the slab holds the top flange of the beams under it all along
    live_limit: float = 360.0              # deflection under live load: span / this
    total_limit: float = 240.0             # under dead and live load
    target_ratio: float = 1.0
    net_area: float = 1.0                  # Ae / Ag at the connections, for rupture in tension
    members: dict = field(default_factory=dict)       # member -> {Kx, Ky, Lx, Ly, Lb (mm), Cb}

    def __post_init__(self):
        for name, given in (self.members or {}).items():
            wrong = set(given or {}) - set(OVERRIDES)
            if wrong:
                raise ValueError(f"steel members {name}: unknown {', '.join(sorted(wrong))}. Known: {', '.join(OVERRIDES)}")
        if not 0 < self.net_area <= 1 or not 0 < self.target_ratio <= 1 or min(self.live_limit, self.total_limit) <= 0:
            raise ValueError("steel: net_area and target_ratio are over 0 and at most 1, the deflection limits over 0")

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

    @property
    def failing(self) -> dict[str, str]:
        return {n: "; ".join(c.problems) for n, c in self.checks.items() if not c.passed}


# ---- forces ----
class CombinedForces:
    """Every strength combination of every member, as numbers for the load cases."""

    def __init__(self, analysis, connector, names: list[str], pattern_factor: float | None, reductions: dict[str, float]):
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
        rows, signs, self.names, self.arranged = [], [], [], []
        order = list(self.spectra)
        for name in names:
            t = terms[name]
            steps = [n for n in t.static if n in stepped]
            for pick in product(*(range(len(stepped[n])) for n in steps)):
                row = np.zeros(n_cases + len(extra))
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
        self.bounds = np.searchsorted(analysis.station_index, np.arange(len(analysis.mesh.elements) + 1))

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
        from etabs_api.workflows.analysis_forces import pattern_variants

        rows, x = self.stations(f.name)
        less = self.reductions.get(f.name, 1.0)
        values = [F[rows] * (less if n in self.reducible else 1.0) for n, _, F in self.columns]
        beam, plain = f.kind == "beam" and not f.curved, {n: values[q] for q, (n, k, _) in enumerate(self.columns) if k is None}
        for n in self.live:
            made = pattern_variants(x, plain[n], "M3" in f.release_i, "M3" in f.release_j) if beam else {}
            values += [made.get(way, plain[n]) * (self.factor or 1.0) for way in ("pinned", "fixed")]
        keep = np.ones(len(self.rows), bool) if beam else ~self.arranged
        fixed = np.einsum("vc,cnk->vnk", self.rows[keep], np.array(values))
        spectra = [F[rows] for F in self.spectra.values()]
        loose = np.einsum("vs,snk->vnk", self.signs[keep], np.array(spectra)) if spectra else np.zeros_like(fixed)
        return x, fixed, loose, [n for n, k in zip(self.names, keep) if k]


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


def deflections(analysis, connector, framing: Framing, f, rows: np.ndarray, x: np.ndarray, E: float, inertia: float) -> dict:
    """Largest deflection between the ends under live load, and under dead and live load, mm. The curve of the member is
    M / EI integrated twice between its stations; a beam curved in plan and a free end take the joints of the analysis."""
    from design.concrete.beams.deflection import COMBO_DEAD, COMBO_FULL, COMBO_ROOF

    known = {c.name for c in connector.combinations}
    if f.kind != "beam" or COMBO_DEAD not in known or COMBO_FULL not in known:
        return {}
    combos = [c for c in (COMBO_DEAD, COMBO_FULL, COMBO_ROOF) if c in known]
    forces = {c: connector.results(c, "F")[0][3][rows] for c in combos}
    moves = {c: connector.results(c, "U")[0][3][:, 2] for c in combos}
    shear = forces[COMBO_FULL][:, 1]
    carried = [framing.carried_end(f.name, 0, shear[0]), framing.carried_end(f.name, 1, shear[-1])]
    nodes = framing.nodes[f.name]
    span = math.dist(f.i, f.j)

    def curve(c) -> np.ndarray:
        if f.path or not all(carried):
            down = -moves[c][[n for n, _ in nodes]]
            share = np.array([s for _, s in nodes]) / f.length
            if carried[0] and not carried[1]:
                return down - down[0]
            if carried[1] and not carried[0]:
                return down - down[-1]
            return down - (down[0] + (down[-1] - down[0]) * share)
        # the stations end at the faces of the columns: the curve goes on to the joints, as the span does
        at, V, M = np.concatenate([[0.0], x, [f.length]]), forces[c][:, 1], forces[c][:, 5]              # dM/dx = -V2
        M = np.concatenate([[M[0] + V[0] * x[0]], M, [M[-1] - V[-1] * (f.length - x[-1])]])
        k, steps = M / (E * inertia), np.diff(at)
        slope = np.concatenate([[0.0], np.cumsum((k[1:] + k[:-1]) / 2 * steps)])
        y = np.concatenate([[0.0], np.cumsum(slope[:-1] * steps + (2 * k[:-1] + k[1:]) / 6 * steps ** 2)])
        return -(y - y[-1] * at / f.length)
    shape = {c: curve(c) for c in combos}
    live = [np.abs(shape[c] - shape[COMBO_DEAD]).max() for c in combos[1:]]
    total = [np.abs(shape[c]).max() for c in combos[1:]]
    return {"live": float(max(live)), "total": float(max(total)), "span": span if all(carried) else 2 * span,
            "inertia": inertia, "cantilever": not all(carried)}


def gather(analysis, connector, names: list[str], options: SteelOptions, pattern_factor: float | None = 0.75,
           reductions: dict[str, float] | None = None) -> dict[str, Demand]:
    """The demand of every steel member of the model."""
    b = analysis.building
    steel = [f for f in b.frames.values() if b.sections[f.section].steel]
    if not steel:
        return {}
    forces, framing, out = CombinedForces(analysis, connector, names, pattern_factor, reductions or {}), Framing(analysis), {}
    for f in steel:
        x, fixed, loose, combos = forces.of(f)
        rows, _ = forces.stations(f.name)
        both, spectral, which, source = _signed(fixed, loose, combos)
        # a flange that is welded on at an end cannot bend sideways there; one on a shear tab can
        held = tuple(not r and not framing.end_alone(f.name, k) for k, r in enumerate((f.release_i, f.release_j)))
        s = b.sections[f.section]
        out[f.name] = Demand(
            f.name, f.kind, f.story, f.section, f.length, x, both, spectral, which, framing.of(f, options.slab_braces_beams), held,
            f.curved, deflections(analysis, connector, framing, f, rows, x, b.materials[s.material].E, s.i33 * f.mods.get("I33", 1.0)),
            (fixed[source][..., 3], loose[source][..., 3]), (np.abs(fixed) + loose)[source][..., 5])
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
    x, M = d.x, d.forces[..., 5]
    plain = nscp.flexure(s, Fy)
    out = np.full(M.shape, plain.value)
    info = {"plain": plain, "Lb": 0.0, "Cb": np.ones(M.shape), "Lb_at": np.zeros(M.shape)}
    if s.kind != "I":
        return out, info
    for sign, places, held in ((1, d.bracing.top, d.bracing.top_held), (-1, d.bracing.bottom, False)):
        if held and "Lb" not in given:
            continue
        places = np.asarray(places, float)
        segments = [(a, b, b - a) for a, b in zip(places, places[1:]) if b > x[0] and a < x[-1]]
        if "Lb" in given:
            segments = [(places[0], places[-1], float(given["Lb"]))]
        for a, b, long in segments:
            info["Lb"] = max(info["Lb"], long)
            inside = (x >= a - 1.0) & (x <= b + 1.0)
            if not inside.any():
                continue
            strength = nscp.flexure(s, Fy, long)
            ltb = next((v for name, _, v in strength.states if name.startswith("lateral")), None)
            free = (d.bracing.free[0] and a < 1.0) or (d.bracing.free[1] and b > d.length - 1.0)
            if "Cb" in given:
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
            mine = inside[None, :] & (M * sign > 0)
            value = plain.value if ltb is None else np.minimum(plain.value, cb * ltb)
            new = np.broadcast_to(np.reshape(value, (-1, 1)), M.shape)
            better = mine & (new <= out + 1e-9)
            out = np.where(better, new, out)
            info["Cb"] = np.where(better, cb[:, None], info["Cb"])
            info["Lb_at"] = np.where(better, long, info["Lb_at"])
    return out, info


def _at(x: np.ndarray, M: np.ndarray, at: np.ndarray) -> np.ndarray:
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    q = (at - x[k]) / np.maximum(x[k + 1] - x[k], 1e-9)
    return M[:, k] * (1 - np.minimum(q, 1)) + M[:, k + 1] * np.minimum(q, 1)


def check(d: Demand, s: Shape, steel, options: SteelOptions) -> Check:
    """Every check of a member with the shape ``s``. The forces stay those of the analysed shape."""
    Fy, Fu, given = steel.fy, steel.fu, (options.members or {}).get(d.name) or {}
    long, F, x = _lengths(d, given), d.forces, d.x
    KLx, KLy = long["Kx"] * long["Lx"], long["Ky"] * long["Ly"]
    squash = nscp.compression(s, Fy, KLx, KLy)
    pull = nscp.tension(s, Fy, Fu, options.net_area)
    Mcx, ltb = _bending_strength(d, s, Fy, given)
    minor = nscp.minor_flexure(s, Fy)
    problems, notes, ratios = [], list(d.bracing.notes), {}
    P, V2, V3, T, M2, M3 = (F[..., k] for k in range(6))
    pushed = np.maximum(-P.min(axis=1), 0.0)
    Pc = np.where(P < 0, max(squash.value, 1e-9), pull.value)
    B = []
    for column, length, inertia in ((5, long["Lx"], s.Ix), (4, long["Ly"], s.Iy)):       # 503.2.1.2, K1 = 1.0
        euler = math.pi ** 2 * nscp.E * inertia / max(length, 1.0) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            b1 = np.where(pushed < euler, _moment_factor(d, column) / (1 - pushed / euler), np.inf)
        B.append(np.where(pushed > 0, np.maximum(b1, 1.0), 1.0)[:, None])
    mx, my = B[0] * np.abs(M3), B[1] * np.abs(M2)
    p, rx, ry = np.abs(P) / Pc, mx / np.maximum(Mcx, 1e-9), my / max(minor.value, 1e-9)
    if s.kind == "round":                                                               # one moment, whatever its direction
        rx, ry = np.hypot(rx, ry), np.zeros_like(ry)
    bend = rx + ry
    together = np.where(p >= 0.2, p + 8 / 9 * bend, p / 2 + bend)

    def worst(name, ratio, clause) -> tuple[int, int]:
        k = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        ratios[name] = (float(ratio[k]), d.combos[k[0]], float(x[k[1]]), clause)
        return k

    at = worst("Axial and bending", together, "508.1.1 (AISC H1.1)")
    Lv = d.length / 2
    vx, vy = nscp.shear(s, Fy, Lv), nscp.shear(s, Fy, Lv, minor=True)
    v2, v3 = np.abs(V2) / max(vx.value, 1e-9), np.abs(V3) / max(vy.value, 1e-9)
    shear = np.hypot(v2, v3) if s.kind == "round" else np.maximum(v2, v3)
    at_v = worst("Shear", shear, vx.clause if v2.max() >= v3.max() else vy.clause)
    values = {"long": long, "KLx": KLx, "KLy": KLy, "compression": squash, "tension": pull, "minor": minor, "shear2": vx, "shear3": vy,
              "plain": ltb["plain"], "Mcx": float(Mcx[at]), "Cb": float(ltb["Cb"][at]), "Lb": float(ltb["Lb_at"][at]),
              "forces": F[at], "B1": (float(B[0][at[0], 0]), float(B[1][at[0], 0])), "parts": (float(p[at]), float(rx[at]), float(ry[at])),
              "V": F[at_v], "Pc": float(Pc[at]), "push": float(pushed.max()), "pull": float(max(P.max(), 0.0)), "spectral": bool(d.spectral[at[0]])}
    if np.abs(T).max() > 0:
        _torsion(d, s, Fy, ltb, worst, values, (p, bend, shear), (P, V2, V3, mx, my), max(squash.value, 1e-9), Mcx)
    if d.deflection:
        q = d.deflection
        size = {k: q[k] * q["inertia"] / s.Ix for k in ("live", "total")}
        values["deflection"] = {**size, "span": q["span"], "cantilever": q["cantilever"]}
        for name, k, limit in (("Live load deflection", "live", options.live_limit), ("Total deflection", "total", options.total_limit)):
            ratios[name] = (size[k] / (q["span"] / limit), "service loads", 0.0, f"512.3; L/{limit:g} given by the engineer")
    for name, (ratio, combo, _, clause) in ratios.items():
        limit = 1.0 if "deflection" in name else options.target_ratio
        if not ratio <= limit + EXACT:
            problems.append(f"{name.upper()}: {'BUCKLES' if math.isinf(ratio) else f'{ratio:.2f}'} ({combo}) (NSCP {clause})")
    if values["push"] > 0.01 * Fy * s.A and squash.notes.get("KLr", 0) > SLENDER:
        notes.append(f"KL/r is {squash.notes['KLr']:.0f}: preferably not over 200 (NSCP 505.2)")
    if d.curved == "plan":
        notes.append("curved in plan: the unbraced length is measured along the arc")
    return Check(ratios, values, problems, notes)


def _torsion(d, s, Fy, ltb, worst, values, parts, forces, Pn, Mcx) -> None:
    p, bend, shear = parts
    P, V2, V3, mx, my = forces
    fixed, loose = d.torque
    T = np.abs(fixed) + loose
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


def _row(d: Demand, c: Check, material: str, shape: str) -> dict:
    v = c.values
    P, V2, _, T, M2, M3 = v["forces"] * UNITS
    combined = max((r for n, r in c.ratios.items() if n != "Shear" and "deflection" not in n.lower()), key=lambda r: r[0])
    q = v.get("deflection", {})
    governing = max(c.ratios, key=lambda n: c.ratios[n][0])
    return {"Story": d.story, "UniqueName": d.name, "Kind": d.kind, "Section": d.section, "Shape": shape, "Steel": material,
            "Length (mm)": round(d.length), "KLx (mm)": round(v["KLx"]), "KLy (mm)": round(v["KLy"]), "Lb (mm)": round(v["Lb"]),
            "Cb": round(v["Cb"], 2), "Pu (kN)": round(float(P), 1) + 0.0, "Mu3 (kN-m)": round(float(M3), 1) + 0.0,
            "Mu2 (kN-m)": round(float(M2), 1) + 0.0, "Tu (kN-m)": round(float(T), 2) + 0.0, "phiPn (kN)": round(v["compression"].value / 1e3, 1),
            "phiMn3 (kN-m)": round(v["Mcx"] / 1e6, 1), "phiMn2 (kN-m)": round(v["minor"].value / 1e6, 1),
            "Strength ratio": round(combined[0], 3), "Combination": combined[1], "Vu2 (kN)": round(float(abs(v["V"][1])) / 1e3, 1),
            "phiVn2 (kN)": round(v["shear2"].value / 1e3, 1), "Shear ratio": round(c.ratios["Shear"][0], 3),
            "Live deflection (mm)": round(q["live"], 1) if q else None, "Total deflection (mm)": round(q["total"], 1) if q else None,
            "Deflection ratio": round(max(r[0] for n, r in c.ratios.items() if "deflection" in n), 3) if q else None,
            "Governed by": governing, "Ratio": round(c.ratio, 3), "Status": "OK" if c.passed else "FAIL",
            "Reason": "; ".join(c.problems), "Notes": "; ".join(c.notes)}


def design_steel(analysis, connector, names: list[str], options: SteelOptions, pattern_factor: float | None = 0.75,
                 reductions: dict[str, float] | None = None) -> SteelDesign | None:
    """The steel members of the model; None when it has none."""
    b = analysis.building
    demands = gather(analysis, connector, names, options, pattern_factor, reductions)
    if not demands:
        return None
    wrong = sorted(set(options.members or {}) - set(demands))
    if wrong:
        raise ValueError(f"design.yaml steel members: {', '.join(wrong)} are not steel members of the model")
    checks, rows = {}, []
    for name, d in demands.items():
        s = b.sections[d.section]
        checks[name] = c = check(d, s.shape, b.materials[s.material], options)
        rows.append(_row(d, c, s.material, s.shape.name))
    return SteelDesign(pd.DataFrame(rows), checks, demands, end_forces(demands), options)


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
