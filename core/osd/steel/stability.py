"""Stability of the frames that steel columns stand in: NSCP 503 (AISC 360-05 C2) and Appendix A-7 (direct analysis).

The analysis has the P-Delta stiffness of one gravity combination. From its story shears and drifts the stiffness without
P-Delta is found, and from this the ratio of second-order to first-order drift under the largest gravity load of the strength
combinations. Up to 1.1 the members are checked with K = 1.0 (503.2.2.1); above it with a second analysis of reduced stiffness
(A-7); above 1.5 only this one is permitted, with the notional loads in every combination.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from osd.results.story import StoryResults

PLAIN, LARGE = 1.1, 1.5                   # 503.2.2
RM = 0.85                                 # 503.2: buildings with moment frames; 1.0 is for braced frames only
NOTIONAL = 0.002                          # of the gravity load of the level (503.2.2.1, A-7.3)
EXTRA = 0.001                             # more of it, for tau_b = 1.0 in every member (A-7.3)
SOFT = 0.8                                # EI and EA of the direct analysis (A-7-2, A-7-3)


@dataclass
class Stability:
    table: pd.DataFrame
    ratio: float = 1.0                    # the largest second-order over first-order drift
    method: str = "nominal"               # nominal or direct
    notional: float = NOTIONAL
    everywhere: bool = False              # notional loads in every combination, not only in those of gravity
    problem: str = ""
    notes: list[str] = field(default_factory=list)


def assess(analysis, factors: list[dict[str, float]], method: str = "auto") -> Stability:
    """``factors``: load pattern -> factor, for every strength combination."""
    results, rows = StoryResults(analysis), []
    b = analysis.building
    patterns = sorted({n for f in factors for n in f} | set(b.pdelta))
    axial = {p: results.axial([p]) for p in patterns}
    preset = b.pdelta if analysis.settings.pdelta else {}
    levels = {s.name: s for s in results.levels}
    worst: dict[tuple[str, str], tuple] = {}
    for story, case, direction, _, average in results.drifts():
        s = levels[story]
        V = abs(float(results.shear(case, s)["XY".index(direction)]))
        if V < 1.0 or average < 1e-6:
            continue
        P0 = sum(k * axial[p][story] for p, k in preset.items())
        K = V / average + P0 / s.height                                    # without P-Delta
        P = max((sum(k * axial[p][story] for p, k in f.items()) for f in factors), default=0.0)
        share = P / (RM * K * s.height)
        ratio = 1 / (1 - share) if share < 1 else math.inf
        if ratio > worst.get((story, direction), (0.0,))[0]:
            worst[story, direction] = (ratio, V, average, P)
    for (story, direction), (ratio, V, drift, P) in worst.items():
        rows.append({"Story": story, "Direction": direction, "Story shear (kN)": round(V / 1e3, 1), "Drift (mm)": round(drift, 2),
                     "Gravity load (kN)": round(P / 1e3), "2nd / 1st order drift": round(ratio, 3) if math.isfinite(ratio) else None})
    table = pd.DataFrame(rows, columns=["Story", "Direction", "Story shear (kN)", "Drift (mm)", "Gravity load (kN)", "2nd / 1st order drift"])
    out = Stability(table, max((w[0] for w in worst.values()), default=1.0))
    if not worst:
        out.notes.append("no seismic case to read the story stiffness from: the ratio of second-order to first-order drift is not known, "
                         "taken as not over 1.1 (NSCP 503.2.2.1)")
    if math.isinf(out.ratio):
        out.problem = "THE FRAME BUCKLES SIDEWAYS UNDER ITS GRAVITY LOAD (NSCP 503.2)"
    elif method == "direct" or method == "auto" and out.ratio > PLAIN:
        out.method, out.notional, out.everywhere = "direct", NOTIONAL + EXTRA, out.ratio > LARGE
    elif out.ratio > PLAIN:
        out.problem = f"SECOND-ORDER DRIFT {out.ratio:.2f} TIMES THE FIRST-ORDER ONE: K = 1.0 is for 1.1 at most; use stability: auto (NSCP 503.2.2.1)"
    return out


def direct_analysis(analysis):
    """The building analysed again with 0.8 EI and 0.8 EA in the steel members, under the lateral loads of the first analysis."""
    from osd.analysis.run import analyze

    b = copy.copy(analysis.building)
    b.frames = {n: replace(f, mods={**f.mods, **{k: SOFT * f.mods.get(k, 1.0) for k in ("A", "I22", "I33")}})
                if b.sections[f.section].steel else f for n, f in b.frames.items()}
    periods = {}
    if analysis.modes is not None:
        for column, direction in enumerate("XY"):
            periods[direction] = float(analysis.modes.periods[int(np.argmax(analysis.modes.mass_ratio[:, column]))])
    return analyze(b, replace(analysis.settings, periods=periods))


__all__ = ["NOTIONAL", "Stability", "assess", "direct_analysis"]
