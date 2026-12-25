"""The seismic rules for steel of NSCP 2015 chapter 5, Part 2A (AISC 341-05): sections, members and connections. N, mm, MPa.

``osd.steel.frames`` reads from the model which member has which part in a frame and gathers its forces; here are the rules
themselves. Where the printed NSCP has a misprint, the reading used here is said at the place.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from osd.steel import nscp
from osd.steel.shapes import Shape

E = nscp.E
MOMENT = {"SMF": "SMRF", "SMRF": "SMRF", "OMF": "OMRF", "OMRF": "OMRF"}
BRACED = {"SCBF": "SCBF", "OCBF": "OCBF"}
NAMES = {"SMRF": "special moment frame", "OMRF": "ordinary moment frame", "SCBF": "special concentrically braced frame",
         "OCBF": "ordinary concentrically braced frame"}
# key of NSCP Table 208-11B in sdt -> (moment frame, braced frame)
SYSTEMS = {"SC1": ("SMRF", ""), "SC3": ("OMRF", ""), "SB3": ("", "SCBF"), "SB4": ("", "OCBF"), "SD2": ("SMRF", "SCBF"),
           "SD11": ("SMRF", "SCBF"), "SD12": ("OMRF", "SCBF")}
MOST_FY = {"SMRF": 345.0, "SCBF": 345.0, "OMRF": 380.0, "OCBF": 380.0}          # 519.1
SMRF_LB = 0.06                  # 522.8 as NSCP prints it; AISC 341-16 D1.2b gives 0.086 for Ry = 1.1. The stricter NSCP value is used
BUCKLED = 0.3                   # 526.4.1, 527.3: a brace after buckling, of Pn
WEB_COMPRESSION = 1.12          # Table 521-1: NSCP prints 1.14 (E/Fy)^0.5 (2.33 Ca), and 3.76 in its note j: read as 1.12 (2.33 - Ca)


def systems(system: str, moment: str = "auto", braced: str = "auto") -> tuple[str, str]:
    """The kind of steel moment frame and of braced frame, "" for none. ``system``: the key of Table 208-11 in criteria.yaml."""
    auto = SYSTEMS.get(str(system or "").upper(), ("", ""))
    out = []
    for given, known, own in ((moment, MOMENT, auto[0]), (braced, BRACED, auto[1])):
        given = str(given or "none")
        if given.lower() == "auto":
            out.append(own)
        elif given.lower() in ("none", "false"):
            out.append("")
        elif given.upper() in known:
            out.append(known[given.upper()])
        else:
            raise ValueError(f"steel: {given!r} is not a frame this template covers: auto, none, {', '.join(sorted(known))}")
    return out[0], out[1]


# ---- expected strength: Table 519-1 ----
SHAPES = ((r"A36", 1.5, 1.2), (r"A572.*(42|290)", 1.3, 1.1), (r"A572|A913|A588|A992|A1011", 1.1, 1.1),
          (r"A529.*(55|380)", 1.1, 1.2), (r"A529", 1.2, 1.2))
TUBES = ((r"A500|A501", 1.4, 1.3), (r"A53", 1.6, 1.2))
PLATES = ((r"A36", 1.3, 1.2), (r"A572|A588", 1.1, 1.2))


def expected(material, s: Shape) -> tuple[float, float]:
    """(Ry, Rt): given with the material, or from the name of the steel and the way the shape is made."""
    if material.ry and material.rt:
        return float(material.ry), float(material.rt)
    table = TUBES if s.kind in ("box", "round") else SHAPES if s.rolled else PLATES
    for pattern, ry, rt in table:
        if re.search(pattern, material.name.upper()):
            return float(material.ry or ry), float(material.rt or rt)
    raise ValueError(f"steel {material.name}: NSCP Table 519-1 gives no Ry and Rt that this template knows for {s.name}. "
                     f"Give them in model.py: b.steel({material.name!r}, fy, fu, ry=..., rt=...)")


# ---- width-thickness: Table 521-1 ----
def seismic_limits(s: Shape, Fy: float, use: str, Ca: float = 0.0, relaxed: bool = False) -> list[tuple[str, float, float]]:
    """(part, ratio, limit). ``use``: "beam" (SMRF), "column" or "brace". ``Ca``: Pu / phi Py. ``relaxed``: a column whose joints
    all have a column-beam ratio over 2.0, which keeps the limits of Table 502.4.1."""
    r = math.sqrt(E / Fy)
    if s.kind == "round":
        return [("wall", s.d / s.tw, 0.044 * E / Fy)]          # NSCP prints 0.044 (E/Fy)^0.5, which no pipe meets: read as 0.044 E/Fy
    if s.kind == "box":
        return [("flange", s.b / s.tf, 0.64 * r), ("web", s.h / s.tw, 0.64 * r)]
    if s.kind in ("L", "2L"):
        return [("leg", max(s.d, s.b) / s.tf, 0.30 * r)]
    flange = ("flange", nscp.outstand(s), (0.38 if relaxed else 0.30) * r)
    if use == "beam":
        return [flange, ("web", s.h / s.tw, 2.45 * r)]
    if relaxed:
        web = 3.76 * r * (1 - 2.75 * Ca) if Ca <= 0.125 else max(WEB_COMPRESSION * r * (2.33 - Ca), 1.49 * r)
    else:
        web = 3.14 * r * (1 - 1.54 * Ca) if Ca <= 0.125 else max(WEB_COMPRESSION * r * (2.33 - Ca), 1.49 * r)
    return [flange, ("web", s.h / s.tw, 1.49 * r if use == "brace" else web)]


def plastic_spacing(s: Shape, Fy: float, ratio: float = 0.0) -> float:
    """Lpd (A-1-7, A-1-8); ``ratio``: M1/M2, positive in reverse curvature. Infinite for round and square tubes."""
    if s.kind == "round" or s.kind == "box" and abs(s.d - s.bf) < 1.0:
        return math.inf
    if s.kind == "box":
        return max(0.17 + 0.10 * ratio, 0.10) * E / Fy * s.ry
    return (0.12 + 0.076 * ratio) * E / Fy * s.ry


# ---- what a frame asks of one member ----
@dataclass
class Joint:
    """A moment connection of a column, in one direction. Lengths in mm, forces in N."""

    node: int
    direction: str                        # of the beams
    strong: bool                          # the beams bend the column about its strong axis
    beams: list[dict]                     # name, Mpr, V, sh, face (half of the column), Mpb (at the centre of the column)
    columns: dict[str, float]             # column -> its largest compression in the seismic combinations (not amplified)
    heights: float                        # average of the stories above and below
    top: bool                             # the topmost joint of the column
    others: dict[str, tuple] = field(default_factory=dict)      # column -> (Shape, Fy)

    @property
    def demand(self) -> float:
        return sum(q["Mpb"] for q in self.beams)

    def capacity(self, shapes: dict[str, tuple]) -> float:
        total = 0.0
        for name, P in self.columns.items():
            s, Fy = shapes.get(name, self.others[name])
            total += (s.Zx if self.strong else s.Zy) * max(Fy - P / s.A, 0.0)
        return total

    def exempt(self, shapes: dict[str, tuple]) -> bool:
        """522.6, exception 1a: the top story (or a one-story building) with less than 0.3 Pc in the column."""
        if not self.top:
            return False
        return all(P < 0.3 * shapes.get(n, self.others[n])[1] * shapes.get(n, self.others[n])[0].A for n, P in self.columns.items())


@dataclass
class Chevron:
    """Braces that meet a beam between its columns (526.4.1, 527.3)."""

    at: float                             # from joint I of the beam
    M: float                              # largest moment, no support by the braces, with one brace pulling and one buckled
    V: float
    N: float                              # axial force in half of the beam
    Q: float                              # vertical force of the braces on the beam, down
    H: float
    held: bool                            # something holds the beam sideways there
    combo: str
    parts: list[str] = field(default_factory=list)


@dataclass
class Role:
    """What a member is in the lateral frames. Forces: with the overstrength Omega0 (517.1), N and N-mm."""

    moment: str = ""                      # SMRF or OMRF, when it is a beam or column of one
    braced: str = ""                      # SCBF or OCBF
    part: str = ""                        # beam, column, brace
    omega: float = 1.0
    push: float = 0.0                     # largest compression and tension
    pull: float = 0.0
    combos: tuple[str, str] = ("", "")
    ends: np.ndarray | None = None        # (2, 6): largest of each force at the two ends, unsigned
    plain_push: float = 0.0               # the same without overstrength, in the seismic combinations
    joints: list[Joint] = field(default_factory=list)
    hinge: dict = field(default_factory=dict)                   # moment beams: Lh, sh of each end, gravity shear
    chevrons: list[Chevron] = field(default_factory=list)
    one_way: str = ""                     # why its line of bracing is outside the 30 to 70 percent of 526.2.3
    chevron: bool = False                 # a brace that meets a beam between its columns
    wrong: list[str] = field(default_factory=list)              # arrangements that are not permitted or not covered
    remarks: list[str] = field(default_factory=list)

    @property
    def lateral(self) -> bool:
        return bool(self.moment or self.braced)


def hinge_forces(s: Shape, Fy: float, Ry: float, hinge: dict) -> dict:
    """Moment and shear where a beam yields: Mpr = 1.1 Ry Mp, V = 2 Mpr / Lh + gravity (522-1, 524-1)."""
    Mpr = 1.1 * Ry * Fy * s.Zx
    V = (2 if hinge["both"] else 1) * Mpr / hinge["Lh"]
    return {"Mpr": Mpr, "Vh": V, "V": V + hinge["gravity"]}


def member_checks(role: Role, d, s: Shape, steel, options, long: dict, squash, pull, worst: dict, problems: list, notes: list,
                  given: dict) -> dict:
    """Adds the seismic checks of a member with the shape ``s`` to ``worst`` (name -> ratio, combination, station, clause).
    ``squash``, ``pull``: its strengths in compression and tension. Returns what the sheets print."""
    if not role.lateral:
        return {}
    Fy, frames = steel.fy, [f for f in (role.moment, role.braced) if f]
    out = {"frame": " and ".join(frames), "part": role.part}
    special = [f for f in frames if f in ("SMRF", "SCBF")]
    most = min(MOST_FY[f] for f in frames)
    if Fy > most + 0.5:
        problems.append(f"FY OF {Fy:.0f} MPA: at most {most:.0f} MPa in a {frames[0]} (NSCP 519.1 (AISC 341 6.1))")
    Ry, Rt = expected(steel, s)
    out.update(Ry=Ry, Rt=Rt, Fu=steel.fu)

    # width-thickness
    use = ""
    if role.part == "brace":
        use = "brace"
    elif role.part == "beam" and role.moment == "SMRF" or role.part == "column" and special:
        use = role.part
    if use:
        Ca = max(role.plain_push, 0.0) / (0.9 * Fy * s.A)
        mine = {d.name: (s, Fy)}
        relaxed = use == "column" and "SCBF" not in frames and bool(role.joints) and all(
            j.capacity(mine) > 2.0 * j.demand for j in role.joints)
        parts = seismic_limits(s, Fy, use, Ca, relaxed)
        part, ratio, limit = max(parts, key=lambda q: q[1] / max(q[2], 1e-9))
        worst["Seismic width-thickness"] = (ratio / max(limit, 1e-9), f"{part} {ratio:.1f}, limit {limit:.1f}", 0.0,
                                            "521.2, Table 521-1 (AISC 341 8.2)")
        out["elements"], out["Ca"] = parts, Ca

    if role.part == "brace":
        _brace(role, s, Fy, Ry, Rt, options.net(d.name, d.kind, s), squash, worst, notes, out)
    if role.part == "column":
        _column(role, d, s, Fy, squash, pull, worst, out)
    if role.part == "beam" and role.moment:
        _moment_beam(role, d, s, Fy, Ry, worst, given, out)
    if role.chevrons:
        _chevron(role, d, s, Fy, long, squash, worst, problems, given, out)
    problems += role.wrong
    notes += role.remarks
    return out


def _brace(role, s, Fy, Ry, Rt, net, squash, worst, notes, out) -> None:
    slender, limit = squash.notes.get("KLr", 0.0), 4.0 * math.sqrt(E / Fy)
    if role.braced == "SCBF":
        worst["Brace slenderness"] = (slender / limit, f"KL/r {slender:.0f}, limit {limit:.0f}", 0.0, "526.2.1 (AISC 341 13.2a)")
    elif role.chevron:
        worst["Brace slenderness"] = (slender / limit, f"KL/r {slender:.0f}, limit {limit:.0f}", 0.0, "527.2 (AISC 341 14.2)")
    if role.one_way:
        worst["Brace compression with overstrength"] = (role.push / max(squash.value, 1e-9), role.combos[0], 0.0,
                                                        "526.2.3 (AISC 341 13.2c)")
        notes.append(role.one_way)
    out["yield"], out["net"] = Ry * Fy * s.A, None
    if role.braced == "SCBF" and net < 1.0:
        # 526.2.2 where the net area is less than the gross one: the ends are reinforced, a larger brace does not help
        out["net"] = Ry * Fy * s.A / (0.75 * Rt * out["Fu"])
        notes.append("net section less than the gross one: reinforce the ends for Ry Fy Ag (NSCP 526.2.2 (AISC 341 13.2b))")


def _column(role, d, s, Fy, squash, pull, worst, out) -> None:
    ratio = role.plain_push / max(squash.value, 1e-9)
    out["share"] = ratio
    if ratio > 0.4:                                     # 521.3: axial force alone, the moments left out
        a, b = role.push / max(squash.value, 1e-9), role.pull / max(pull.value, 1e-9)
        k = 0 if a >= b else 1
        worst["Column with overstrength"] = (max(a, b), role.combos[k], 0.0, "521.3 (AISC 341 8.3)")
    mine, least = {d.name: (s, Fy)}, None
    for j in role.joints:
        if role.moment != "SMRF" or j.exempt(mine):
            continue
        ratio = j.demand / max(j.capacity(_alike(j, d, mine)), 1e-9)
        if least is None or ratio > least[0]:
            least = (ratio, j)
    if least:
        # the clause asks for a sum of column strengths over that of the beams of more than 1.0
        ratio, j = least
        worst["Strong column, weak beam"] = (ratio, f"beams along {j.direction}, column-beam ratio {1 / max(ratio, 1e-9):.2f}",
                                             0.0 if j.node == d.nodes[0] else d.length, "522.6 (AISC 341 9.6)")


def _alike(j: Joint, d, mine: dict) -> dict:
    """The other column of the joint grows with this one when the two have one section now."""
    own = j.others[d.name][0].name
    return {**{n: mine[d.name] for n, (s, _) in j.others.items() if s.name == own}, **mine}


def _moment_beam(role, d, s, Fy, Ry, worst, given, out) -> None:
    if role.moment == "SMRF":
        places = [d.bracing.bottom] + ([] if d.bracing.top_held else [d.bracing.top])
        Lb = float(given["Lb"]) if "Lb" in given else max(b - a for p in places for a, b in zip(p, p[1:]))
        limit = SMRF_LB * s.ry * E / Fy
        worst["Beam bracing"] = (Lb / limit, f"Lb {Lb:.0f} mm, limit {limit:.0f} mm", 0.0, "522.8 (AISC 341 9.8)")
    if role.hinge:
        q = hinge_forces(s, Fy, Ry, role.hinge)
        out["hinge"] = q
        if role.moment == "SMRF":
            worst["Shear with plastic hinges"] = (q["V"] / max(nscp.shear(s, Fy).value, 1e-9), "1.2D + f1L + 2(1.1RyMp)/Lh", 0.0,
                                                  "522.2.1 (AISC 341 9.2a)")


def _chevron(role, d, s, Fy, long, squash, worst, problems, given, out) -> None:
    clause = "526.4.1 (AISC 341 13.4a)" if role.braced == "SCBF" else "527.3 (AISC 341 14.3)"
    inside = sorted({0.0, *d.bracing.bottom, d.length})
    Lb = float(given["Lb"]) if "Lb" in given else max(b - a for a, b in zip(inside, inside[1:]))
    strength = nscp.flexure(s, Fy, Lb)
    for c in role.chevrons:
        p, m = c.N / max(squash.value, 1e-9), c.M / max(strength.value, 1e-9)
        ratio = nscp.interaction(p, m, 0.0)
        if ratio > worst.get("Beam at the braces", (0.0,))[0]:
            worst["Beam at the braces"] = (ratio, c.combo, c.at, clause)
            out["chevron"] = {"M": c.M, "V": c.V, "N": c.N, "Q": c.Q, "Lb": Lb, "phiMn": strength.value, "parts": c.parts}
        v = c.V / max(nscp.shear(s, Fy).value, 1e-9)
        if v > worst.get("Beam shear at the braces", (0.0,))[0]:
            worst["Beam shear at the braces"] = (v, c.combo, c.at, clause)
        if not c.held and "Lb" not in given:
            problems.append(f"NOTHING HOLDS THE BEAM SIDEWAYS AT ITS BRACES ({c.at:.0f} mm): add a beam there, or give Lb (NSCP {clause})")
    limit = plastic_spacing(s, Fy)
    if math.isfinite(limit):
        worst["Bracing of the beam at its braces"] = (Lb / limit, f"Lb {Lb:.0f} mm, Lpd {limit:.0f} mm", 0.0, clause)


# ---- panel zones and continuity plates ----
def panel_zone(j: Joint, column: Shape, Fyc: float, P: float, beams: dict[str, tuple[Shape, float]], special: bool) -> dict:
    """The web of a column at its beams: 522.3 and 510.10.6, the panel left stiff in the analysis (510.10-9, 510.10-10)."""
    faces = sum(q["Mf"] / (beams[q["name"]][0].d - beams[q["name"]][0].tf) for q in j.beams)
    shear = faces - j.demand / j.heights
    Pc = Fyc * column.A
    basic = 0.60 * Fyc * column.d * column.tw
    phi = 1.0 if special else 0.90
    Rn = phi * basic * (1.0 if P <= 0.4 * Pc else 1.4 - P / Pc)
    deep = max(beams[q["name"]][0].d - 2 * beams[q["name"]][0].tf for q in j.beams)
    out = {"Ru": shear, "Rn": Rn, "ratio": shear / max(Rn, 1e-9),
           "doubler": max(shear - Rn, 0.0) / (phi * 0.60 * Fyc * column.d), "least": (deep + column.d - 2 * column.tf) / 90.0}
    need = 0.0
    for q in j.beams:                                               # 524.5; for SMRF the qualified connection decides (522.5)
        s, Fyb = beams[q["name"]]
        need = max(need, 0.54 * math.sqrt(s.bf * s.tf * Fyb / Fyc), s.bf / 6)
    out["continuity"] = column.tf < need
    out["flange_needed"] = need
    return out


__all__ = ["Chevron", "Joint", "Role", "SYSTEMS", "expected", "hinge_forces", "member_checks", "panel_zone", "plastic_spacing",
           "seismic_limits", "systems"]
