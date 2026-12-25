"""The check of a member of a cold-formed C or Z: NSCP 2015, Sections 552 to 554.

A purlin or girt is a beam with ``purlins:`` of design.yaml (or its own values under ``members``):

* ``sheathing: through_fastened``: metal sheets screwed to its upper flange. They hold that flange (554.6.1). When the lower
  flange is the one in compression between the supports (wind uplift), the strength is R Se Fy (554.6.1.1) if the shape and the
  span are within its limits, else that of a beam whose lower flange is free between the supports. Next to an inner support the lower
  flange is free from the end of the lap to the point where the moment changes sign, with Cb = 1.0.
* ``sag_rods``: how many hold it sideways in each span. The weak-axis moment is then that of a beam over them.
* ``lap``: how far it goes on over an inner support, each side: both members then work together there. The analysis has one of them.
* ``bearing``: length of the support its flange rests on and is bolted to. 0: it hangs by its web from a cleat, no web crippling.
* ``insulation``: thickness between the sheets and the flange. ``k_phi``: stiffness of the sheets against turning of the flange
  (553.3.1.4), N-mm/rad per mm of purlin; 0 leaves it out.

The loads are taken through the shear centre: a member without sheets needs the braces of 554.3.2 against twisting.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from osd.steel import cold
from osd.steel.members import LONG_TIE, SLENDER, SMALL_TORSION, WIDTHS, Check, Demand, SteelOptions, _at, _lengths, _moment_factor, judge, sagging, unbraced
from osd.steel.nscp import plain_torsion
from osd.steel.shapes import Shape

CONFIRM = ("sheets at least 0.45 mm thick, Fy 340 MPa, ribs 30 mm deep, joined at their sides; No. 12 screws or 5 mm rivets at most 300 mm apart, not of the "
           "standoff kind, through the middle of the flange; both flanges held at the supports (NSCP 554.6.1.1)")
SMALL = 1e3                                  # N-mm: no moment
STATES = ("yielding of the effective section", "distortional buckling", "lateral-torsional buckling", "one flange screwed to sheets",
          "two members over the support")


def kept(d: Demand, key, make):
    """What does not depend on the shape is found once for a member."""
    if key not in d.regions:
        d.regions[key] = make()
    return d.regions[key]


def rods(n: int) -> float:
    """Weak-axis moment of a beam over ``n`` rods in equal parts / that of the simple span, under a uniform load."""
    return {0: 1.0, 1: 1 / 4, 2: 0.1 * 8 / 9}.get(n, 0.107 * 8 / (n + 1) ** 2)


def inner(d: Demand) -> list[float]:
    """Places where the member goes on over a support: ends with a moment, and what crosses it in between and pushes it up."""
    out, M, V, x = [], d.forces[..., 5], d.forces[..., 1], d.x
    if np.abs(M[:, 0]).max() > SMALL and not d.bracing.free[0]:
        out.append(0.0)
    for p in d.bracing.bottom[1:-1]:
        at = np.flatnonzero(np.abs(x - p) < 1.0)
        if len(at) > 1 and (V[:, at[0]] - V[:, at[-1]]).max() > 1.0:
            out.append(p)
    if np.abs(M[:, -1]).max() > SMALL and not d.bracing.free[1]:
        out.append(d.length)
    return out


def with_stations(d: Demand, places: list[float]) -> Demand:
    """The same demand with stations at these places too."""
    new = np.array([p for p in places if d.x[0] < p < d.x[-1] and np.abs(d.x - p).min() > 1e-6])
    if not len(new):
        return d
    order = np.argsort(np.r_[d.x, new], kind="stable")

    def more(a):
        return np.concatenate([a, _at(d.x, a, new)], axis=1)[:, order]
    forces = np.stack([more(d.forces[..., k]) for k in range(6)], axis=-1)
    return replace(d, x=np.r_[d.x, new][order], forces=forces, reach=None if d.reach is None else more(d.reach),
                   torque=d.torque and tuple(more(a) for a in d.torque), regions={})


def regions(d: Demand, supports: list[float], lap: float) -> list[tuple[int, int, int, float]]:
    """Where the lower flange is in compression next to an inner support: (combination, first station, last station, longest part
    of the flange that nothing holds: from the end of the lap to the point without moment, or to the next support)."""
    out, x, M = [], d.x, d.forces[..., 5]
    if not supports:
        return out
    low = M < -SMALL
    for k in np.flatnonzero(low.any(axis=1)):
        edge = np.flatnonzero(np.diff(np.r_[False, low[k], False].astype(int)))
        for i, j in zip(edge[::2], edge[1::2] - 1):
            def nil(a, b):                                       # between station a in the region and b outside it
                gap = M[k, a] - M[k, b]
                return x[a] + (x[b] - x[a]) * (M[k, a] / gap if gap else 0.0)
            start = 0.0 if i == 0 else nil(i, i - 1)
            end = d.length if j == len(x) - 1 else nil(j, j + 1)
            own = [p for p in supports if start - 1.0 <= p <= end + 1.0]
            if own:
                cuts = [start, *(q for p in own for q in (p - lap, p + lap)), end]
                out.append((int(k), int(i), int(j), max(max(b - a for a, b in zip(cuts[::2], cuts[1::2])), 0.0)))
    return out


def bending(d: Demand, s: Shape, Fy: float, given: dict, own: dict, lapped: np.ndarray, supports: list[float], up: cold.Uplift | None) -> tuple:
    """phi Mn about the strong axis at every station, which limit state it is, Lb and Cb there."""
    M = d.forces[..., 5]
    plain = cold.flexure(s, Fy, 0.0)
    held = cold.flexure(s, Fy, float(own["k_phi"])) if up is not None and own["k_phi"] else plain
    top = np.where(M > 0, held.value, plain.value)
    first = {q.state: STATES.index(q.state) for q in (plain, held)}
    state = np.where(M > 0, first[held.state], first[plain.state])
    out, Lb, Cb = top.astype(float), np.zeros(M.shape), np.ones(M.shape)
    for sign, long, inside, cb in unbraced(d, given):
        if cb is None or (sign > 0 and up is not None):          # the sheets hold the upper flange
            continue
        new = np.broadcast_to(cold.buckled(s, Fy, cb * cold.lateral(s, long))[:, None], M.shape)
        mine = inside[None, :] & (M * sign > 0) & (new <= out + 1e-9)
        out, state = np.where(mine, new, out), np.where(mine, 2, state)
        Lb, Cb = np.where(mine, long, Lb), np.where(mine, cb[:, None], Cb)
    if up is not None:
        if up.R > 0:                                             # without distortional buckling
            low = M < 0
            e = cold.effective(s, Fy)
            out = np.where(low, cold.PHI_B * up.R * e.S * Fy, out)
            state, Lb, Cb = np.where(low, 3, state), np.where(low, 0.0, Lb), np.where(low, 1.0, Cb)
        parts = kept(d, "parts", lambda: regions(d, supports, float(own["lap"])))
        if parts:
            most = np.array([q[3] for q in parts])
            if "Lb" in given:
                most = np.minimum(most, float(given["Lb"]))
            factor = float(given.get("Cb", 1.0))
            value = cold.buckled(s, Fy, factor * np.array([cold.lateral(s, max(q, 1.0)) for q in most]))
            for (k, i, j, _), long, v in zip(parts, most, value):
                less = v < plain.value
                out[k, i:j + 1], state[k, i:j + 1] = (v, 2) if less else (plain.value, first[plain.state])
                Lb[k, i:j + 1], Cb[k, i:j + 1] = long, factor
    if lapped.any():                                             # two members, each to its yield strength: nothing buckles there
        both = 2 * cold.PHI_YIELD * cold.effective(s, Fy).S * Fy
        out, state = np.where(lapped[None, :], both, out), np.where(lapped[None, :], 4, state)
        Lb = np.where(lapped[None, :], 0.0, Lb)
    return out, state, Lb, Cb, plain, held


def reactions(d: Demand, supports: list[float]) -> list[tuple[float, int, bool, np.ndarray]]:
    """(place, station, whether it is an end of the purlin, force of the support on the flange per combination)."""
    V, x, out = d.forces[..., 1], d.x, []
    if not d.bracing.free[0]:
        out.append((0.0, 0, 0.0 not in supports, -V[:, 0]))
    for p in d.bracing.bottom[1:-1]:
        if p in supports:
            at = np.flatnonzero(np.abs(x - p) < 1.0)
            out.append((p, int(at[0]), False, V[:, at[0]] - V[:, at[-1]]))
    if not d.bracing.free[1]:
        out.append((d.length, len(x) - 1, d.length not in supports, V[:, -1]))
    return [(p, k, end, np.maximum(R, 0.0)) for p, k, end, R in out]


def check(d: Demand, s: Shape, steel, options: SteelOptions) -> Check:
    Fy, Fu, given, own = steel.fy, steel.fu, options.given(d.name), options.purlin(d.name)
    beam = d.kind == "beam" and not d.truss
    sheets = beam and own["sheathing"] == "through_fastened"
    lap, n = float(own["lap"]) if beam else 0.0, int(own["sag_rods"]) if beam else 0
    supports = kept(d, "inner", lambda: inner(d)) if beam else []
    if lap and supports:                                                        # the forces where a lap ends count too
        whole = d
        d = kept(d, ("lap", lap), lambda: with_stations(whole, [p + way * lap for p in supports for way in (1, -1)]))
    x, F = d.x, d.forces
    lapped = np.zeros(len(x), bool)
    if lap:
        for p in supports:
            lapped |= np.abs(x - p) < lap - 1e-3
    long = _lengths(d, given)
    if n and "Ly" not in given:
        long["Ly"] /= n + 1
    KLx, KLy = long["Kx"] * long["Lx"], long["Ky"] * long["Ly"]
    KLt = KLy if "Ly" in given else long["Ky"] * d.bracing.y                     # the rods do not keep it from twisting
    span = max(b - a for a, b in zip(d.bracing.bottom, d.bracing.bottom[1:])) if len(d.bracing.bottom) > 1 else d.length
    up = cold.uplift(s, Fy, span, bool(supports), lap, float(own["insulation"])) if sheets else None
    squash = cold.compression(s, Fy, KLx, KLy, KLt, screwed=span if sheets else None)
    pull = cold.tension(s, Fy, Fu, options.net(d.name, d.kind, s))
    minor = cold.minor_flexure(s, Fy)
    Mcx, state, Lb, Cb, plain, held = bending(d, s, Fy, given, own, lapped, supports, up)
    problems, notes, ratios = [], list(d.bracing.notes), {}

    P, V2, V3, T, M2, M3 = (F[..., k] for k in range(6))
    if n:                                                                       # a beam over the rods instead of the whole span
        M2 = np.broadcast_to((rods(n) * (M2.max(axis=1) - M2.min(axis=1)))[:, None], M2.shape)
    mx, my = np.abs(M3), np.abs(M2)
    twice = np.where(lapped, 2.0, 1.0)[None, :]
    pushed = np.maximum(-P.min(axis=1), 0.0)
    B = []
    for column, length, inertia in ((5, KLx, s.Ix), (4, KLy, s.Iy)):            # 553.5.2: Cm / alpha, at least 1
        elastic = math.pi ** 2 * cold.E * d.soft * inertia / max(length, 1.0) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(pushed < elastic, _moment_factor(d, column) / (1 - pushed / elastic), np.inf)
        B.append(np.where(pushed > 0.15 * squash.value, np.maximum(b, 1.0), 1.0)[:, None])        # 553.5-7: not up to 0.15
    Mcy = minor.value * twice
    rx, ry = np.where(mx > 0, B[0], 0.0) * mx / np.maximum(Mcx, 1e-9), np.where(my > 0, B[1], 0.0) * my / Mcy
    Pc = np.where(P < 0, max(squash.value, 1e-9), pull.value)
    p = np.abs(P) / Pc
    gross = cold.PHI_YIELD * Fy * twice                                         # the edge in tension, whole section
    together = np.where(P < 0, np.maximum(p + rx + ry, np.abs(P) / squash.notes["Pno"] + mx / Mcx + my / Mcy),
                        np.maximum(p + mx / (gross * s.Sx) + my / (gross * s.Sy), mx / Mcx + my / Mcy - p))

    def worst(name, ratio, clause) -> tuple[int, int]:
        k = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        ratios[name] = (float(ratio[k]), d.combos[k[0]], float(x[k[1]]), clause)
        return k

    k = np.unravel_index(int(np.argmax(together)), together.shape)
    at = worst("Axial and bending", together, "553.3.1 (AISI C3.1)" if p[k] < 1e-3 else "553.5.2 (AISI C5.2)" if P[k] < 0 else "553.5.1 (AISI C5.1)")
    vx, vy = cold.shear(s, Fy), cold.shear(s, Fy, minor=True)
    v2, v3 = np.abs(V2) / (vx.value * twice), np.abs(V3) / (vy.value * twice)
    at_v = worst("Shear", np.maximum(v2, v3), vx.clause)
    full = cold.PHI_YIELD * cold.effective(s, Fy).S * Fy
    at_mv = worst("Bending with shear", np.hypot(mx / (full * twice), v2), "553.3.3.2 (AISI C3.3.2)")
    ratios[WIDTHS] = max(((v / most, f"{name} {v:.2f}, at most {most:g}" if most < 1 else f"{name} {v:.0f}, at most {most:g}", 0.0, "552.1 (AISI B1)")
                          for name, (v, most) in cold.widths(s).items()), key=lambda q: q[0])
    values = {"long": long, "KLx": KLx, "KLy": KLy, "KLt": KLt, "compression": squash, "tension": pull, "minor": minor, "shear2": vx, "shear3": vy, "plain": plain,
              "held": held, "Mcx": float(Mcx[at]), "Mcy": float(Mcy[0, at[1]]), "Cb": float(Cb[at]), "Lb": float(Lb[at]), "how": STATES[state[at]], "forces": F[at].copy(),
              "B1": (float(B[0][at[0], 0]), float(B[1][at[0], 0])), "parts": (float(p[at]), float(rx[at]), float(ry[at])), "V": F[at_v],
              "Pc": float(Pc[at]), "push": float(pushed.max()), "pull": float(max(P.max(), 0.0)), "spectral": bool(d.spectral[at[0]]),
              "purlin": own if beam else None, "uplift": up, "supports": supports, "lapped": bool(lapped[at[1]]), "full": full,
              "with_shear": (float(mx[at_mv]), float(np.abs(V2[at_mv])), bool(lapped[at_mv[1]]))}
    values["forces"][4] = M2[at]
    if beam and own["bearing"]:
        _supports(d, s, Fy, own, lap, supports, mx, ratios, values, problems)
    if np.abs(T).max() > 0:
        fixed, loose = d.torque
        t = (np.abs(fixed) + loose) * plain_torsion(s)
        if t.max() >= SMALL_TORSION:
            i = worst("Torsion with the shear", np.maximum(v2, v3) + t / (cold.PHI_V * 0.6 * Fy), "553.3.2 (AISI C3.2), with NSCP 508.3.3")
            values["torque"] = float((np.abs(fixed) + loose)[i])
            notes.append("the warping from its torsion is not in the check: hold it against twisting")
    if d.deflection:
        q = d.deflection
        e = cold.service(s, q.get("M", 0.0), Fy)
        values["service"] = e
        sagging(d, s.A if q.get("truss") else min(e.I, s.Ix), options, ratios, values)
    if beam:
        if sheets:
            notes.append(CONFIRM)
            if up.outside and (M3 < -SMALL).any():
                notes.append("uplift: its lower flange counts as free between the supports, as the shape is outside NSCP 554.6.1.1: " + "; ".join(up.outside))
        else:
            notes.append("no sheets counted: its flanges are held only where other members cross it" + (", or as Lb is given" if "Lb" in given else "") +
                         f". Brace both flanges against twisting (NSCP 554.3.2){'; a Z bends in the plane of its web only when it is held so' if s.kind == 'LZ' else ''}")
        if d.curved == "plan":
            notes.append("curved in plan: the unbraced length is measured along the arc")
    if values["pull"] > 0.01 * Fy * s.A and (thin := max(long["Lx"] / s.rx, long["Ly"] / cold.least_radius(s))) > LONG_TIE:
        notes.append(f"L/r is {thin:.0f}: preferably not over 300 in tension (NSCP 504.1)")
    if values["push"] > 0.01 * Fy * s.A and squash.notes["KLr"] > SLENDER:
        notes.append(f"KL/r is {squash.notes['KLr']:.0f}: preferably not over 200")
    judge(d, options, ratios, problems)
    return Check(ratios, values, problems, notes)


def _supports(d: Demand, s: Shape, Fy: float, own: dict, lap: float, supports: list[float], mx: np.ndarray, ratios: dict, values: dict, problems: list) -> None:
    """553.3.4.1 and 553.3.5 at each support that the flange rests on. A purlin that ends over an inner support has its neighbour
    there, taken as loaded like it: lapped, each web takes its own reaction; not lapped, one web takes both."""
    N, rows, outside = float(own["bearing"]), [], []
    M0 = cold.effective(s, Fy).S * Fy
    nested = s.kind == "LZ" and lap and s.h / s.tf <= 150 and N / s.tf <= 140 and Fy <= 483 and s.R / s.tf <= 5.5
    for place, k, end, R in reactions(d, supports):
        strength, wrong = cold.crippling(s, Fy, N, end)
        outside += [w for w in wrong if w not in outside]
        through = 0.0 < place < d.length
        force = R * (1.0 if end or (lap and not through) else 0.5 if lap else 1.0 if through else 2.0)        # on one web
        both, Pn = force / strength.value, strength.value / strength.notes["phi"]
        n = int(np.argmax(both))
        rows.append([place, "end" if end else "inner, lapped" if lap else "inner", float(force[n]), strength.value, float(both[n])])
        if float(both[n]) > ratios.get("Web crippling", (-1.0,))[0]:
            ratios["Web crippling"] = (float(both[n]), d.combos[n], place, strength.clause)
        if not end:
            m = mx[:, k] / (M0 * (2 if lap else 1))
            q = (0.86 * force / Pn + m) / (1.65 * cold.PHI_B) if nested else (0.91 * force / Pn + m) / (1.33 * cold.PHI_B)
            n = int(np.argmax(q))
            if float(q[n]) > ratios.get("Bending with web crippling", (-1.0,))[0]:
                ratios["Bending with web crippling"] = (float(q[n]), d.combos[n], place, "553.3.5 (AISI C3.5.2)")
    values["crippling"] = {"N": N, "rows": rows, "nested": bool(nested)}
    if outside:
        problems.append(f"WEB CRIPPLING: outside the tested range of NSCP Tables 553-2 and 553-3: {'; '.join(outside)}")


__all__ = ["bending", "check", "inner", "reactions", "regions", "rods", "with_stations"]
