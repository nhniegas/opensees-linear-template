"""What the pictures show: displacements, member forces and design ratios of an analysis.

``load`` is the name of a load case, or a combination as {case: factor}. A spectrum has no
sign, so it can be drawn as forces (both signs) but not as a deflected shape.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

FORCES = {"P": (0, 1e3, "kN"), "V2": (1, 1e3, "kN"), "V3": (2, 1e3, "kN"),
          "T": (3, 1e6, "kN-m"), "M2": (4, 1e6, "kN-m"), "M3": (5, 1e6, "kN-m")}


def factors(load) -> dict[str, float]:
    return dict(load) if isinstance(load, dict) else {load: 1.0}


def label(load) -> str:
    return " + ".join(f"{f:g} {n}" if f != 1 else n for n, f in factors(load).items()).replace("+ -", "- ")


def combined(analysis, load, what: str, step: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Largest and smallest values of ``what`` ("U", "F") over the steps, spectra added both ways."""
    fixed, spectral, stepped = 0.0, 0.0, {}
    for name, factor in factors(load).items():
        found = [c for c in analysis.cases if c.name == name]
        if not found:
            raise ValueError(f"No load case {name!r}. There are: {', '.join(analysis.names())}")
        for c in found:
            value = factor * getattr(c, what)
            if c.kind == "LinRespSpec":
                spectral = spectral + np.abs(value)
            elif c.step is None:
                fixed = fixed + value
            elif step in (None, c.step):
                stepped[c.step] = stepped.get(c.step, 0.0) + value
    each = [fixed + v for v in stepped.values()] or [np.asarray(fixed)]
    return np.max(each, axis=0) + spectral, np.min(each, axis=0) - spectral


def envelope(analysis, connector, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Largest and smallest member forces over combinations of ``osd.design.members.connect``."""
    high, low = None, None
    for name in names:
        up, down = combined(analysis, connector.expand(name), "F")
        high = up if high is None else np.maximum(high, up)
        low = down if low is None else np.minimum(low, down)
    return high, low


def displacements(analysis, load, step: int | None = None):
    """(U, F) of one static load. A case of several steps gives its first unless ``step`` says."""
    names = factors(load)
    cases = [c for c in analysis.cases if c.name in names]
    if any(c.kind == "LinRespSpec" for c in cases):
        raise ValueError("A response spectrum gives maxima without signs: it has no deflected shape. "
                         "Use a static case or a mode shape.")
    if step is None:
        step = min((c.step for c in cases if c.step), default=None)
    return combined(analysis, load, "U", step)[0], combined(analysis, load, "F", step)[0]


# ---- deflected members ----
def _second_integral(x, curvature):
    slope = np.concatenate([[0.0], np.cumsum(np.diff(x) * (curvature[1:] + curvature[:-1]) / 2)])
    return np.concatenate([[0.0], np.cumsum(np.diff(x) * (slope[1:] + slope[:-1]) / 2)])


def _bent(x, L, v1, v2, t1, t2):
    """The cubic with these end displacements and slopes."""
    s = x / L
    return (v1 * (1 - 3 * s ** 2 + 2 * s ** 3) + t1 * L * (s - 2 * s ** 2 + s ** 3) +
            v2 * (3 * s ** 2 - 2 * s ** 3) + t2 * L * (s ** 3 - s ** 2))


def curves(analysis, U: np.ndarray, F: np.ndarray | None = None, points: int = 11):
    """Every element as a line: (undeformed (elements, points, 3), displacement of the same points).

    With the forces ``F`` the line is the bending moment integrated twice between the joints, so
    span loads and pinned ends show; without (mode shapes) it is the cubic through the joints."""
    mesh, xyz = analysis.mesh, np.array(analysis.mesh.xyz)
    line = np.empty((len(mesh.elements), points, 3))
    moved = np.empty_like(line)
    first = np.searchsorted(analysis.station_index, np.arange(len(mesh.elements) + 1))
    for k, e in enumerate(mesh.elements):
        x = np.linspace(0, e.L, points)
        s = (x / e.L)[:, None]
        line[k] = xyz[e.ni] + x[:, None] * e.R[0]
        a, b = U[e.ni], U[e.nj]
        d = (e.R @ a[:3]) * (1 - s) + (e.R @ b[:3]) * s                      # straight between the joints
        st = analysis.station_x[first[k]:first[k + 1]]
        if F is not None and len(st) > 1:
            fine = np.linspace(0, e.L, 41)
            M = F[first[k]:first[k + 1]]
            for col, moment, EI in ((1, M[:, 5], e.E * e.I33), (2, M[:, 4], e.E * e.I22)):
                m = np.interp(fine, st, moment)
                left, right = fine < st[0], fine > st[-1]
                m[left] = moment[0] + (moment[1] - moment[0]) / (st[1] - st[0]) * (fine[left] - st[0])
                m[right] = moment[-1] + (moment[-1] - moment[-2]) / (st[-1] - st[-2]) * (fine[right] - st[-1])
                m[(fine < e.ri) | (fine > e.L - e.rj)] = 0.0                 # rigid zones stay straight
                bow = _second_integral(fine, m / EI)
                d[:, col] += np.interp(x, fine, bow - bow[-1] * fine / e.L)
        else:
            ra, rb = e.R @ a[3:], e.R @ b[3:]
            for col, turn, sign, rel in ((1, 2, 1.0, "M3"), (2, 1, -1.0, "M2")):
                v1, v2 = d[0, col], d[-1, col]
                chord = (v2 - v1) / e.L
                t1 = chord if rel in e.rel_i else sign * ra[turn]
                t2 = chord if rel in e.rel_j else sign * rb[turn]
                d[:, col] = _bent(x, e.L, v1, v2, t1, t2)
        moved[k] = d @ e.R
    return line, moved


def auto_scale(analysis, moved: np.ndarray) -> float:
    """A round scale that makes the largest displacement about a twentieth of the building."""
    xyz = np.array(analysis.mesh.xyz)
    size = float(np.linalg.norm(np.ptp(xyz, axis=0)))
    top = float(np.linalg.norm(moved, axis=-1).max())
    if top <= 0:
        return 1.0
    want = 0.05 * size / top
    ten = 10 ** math.floor(math.log10(want))
    return float(max(s * ten for s in (1, 2, 5) if s * ten <= want + 1e-12))


# ---- design ratios ----
@dataclass
class Ratio:
    value: float                 # columns: demand over capacity; beams: use of the section's limits; or nan
    check: str                   # which one it is
    failed: bool
    reason: str = ""


def _worst(checks: dict[str, float]) -> tuple[float, str]:
    good = {k: v for k, v in checks.items() if v is not None and np.isfinite(v)}
    if not good:
        return float("nan"), ""
    name = max(good, key=good.get)
    return float(good[name]), name


def beam_ratios(beams: pd.DataFrame) -> dict[str, Ratio]:
    """How much of what the section can do is used, by the measures of sdt's design loop: steel
    against the tension-controlled (SMRF: 0.025) limit, shear against phi (Vc + largest Vs),
    deflection against its limit. A designed beam gets the bars it needs, so the ratio is of the
    concrete section, not of the bars."""
    from design.concrete.beams.supports import smrf_applies
    from etabs_api.workflows.design_loop import SMRF_RHO_LIMIT, _beam_rho, _tension_controlled_rho

    out = {}
    for name, rows in beams.groupby(beams["UniqueName"].astype(str), sort=False):
        top = rows.iloc[0]
        fc, limit = float(top["f'c"]), _tension_controlled_rho(float(top["f'c"]), float(top["fy"]))
        if "SMRF_Rho_Check" in rows and not str(top["SMRF_Rho_Check"]).startswith("N/A") and smrf_applies(top):
            limit = min(limit, SMRF_RHO_LIMIT)
        steel = max(_beam_rho(r, z) for _, r in rows.iterrows() for z in ("left", "mid", "right")) / limit
        d = float(top["Depth"]) - float(top.get("cc", 40) or 40) - 30.0
        shear = max(float(top.get(k, 0) or 0) for k in ("Vu_left", "Vu_right", "Vu_mid_2h"))
        shear /= 0.75 * 0.83 * math.sqrt(fc) * float(top["Width"]) * d / 1e3
        value, check = _worst({"flexure": steel, "shear": shear,
                               "deflection": pd.to_numeric(top.get("Defl_ratio"), errors="coerce")})
        status = "; ".join(dict.fromkeys(rows["Design_Status"].astype(str)))
        out[name] = Ratio(value, check, status.strip().upper() != "OK", "" if status == "OK" else status)
    return out


def column_ratios(columns: pd.DataFrame) -> dict[str, Ratio]:
    """The largest of the P-M, shear and joint shear ratios over all combinations; a column also
    fails by its other checks (strong column, confinement, slenderness)."""
    checks = {"P-M": ["Flexure_Utilization"], "shear": ["Shear_Utilization"],
              "joint shear": ["Joint_Shear_Utilization_X", "Joint_Shear_Utilization_Y"]}
    numbers = pd.DataFrame({name: columns[[c for c in cols if c in columns]].apply(pd.to_numeric, errors="coerce")
                            .max(axis=1) for name, cols in checks.items()})
    numbers["failed"] = columns["Column_Design_Status"].astype(str).str.upper().str.contains("FAIL")
    most = numbers.groupby(columns["UniqueName"].astype(str), sort=False).max()
    why = columns[numbers["failed"]].groupby(columns["UniqueName"].astype(str))["Design_Status_Reason"].first()
    return {name: Ratio(*_worst({k: r[k] for k in checks}), bool(r["failed"]), str(why.get(name, "")))
            for name, r in most.iterrows()}


def ratios(design) -> dict[str, Ratio]:
    """Every designed member. ``design``: a ``MemberDesign``."""
    out = beam_ratios(design.beams) if design.beams is not None and len(design.beams) else {}
    if design.columns is not None and len(design.columns):
        out.update(column_ratios(design.columns))
    if getattr(design, "steel", None) is not None:
        for name, c in design.steel.checks.items():
            check, r = max(c.ratios.items(), key=lambda x: x[1][0])
            out[name] = Ratio(min(r[0], 9.99), check, not c.passed)
    return out
