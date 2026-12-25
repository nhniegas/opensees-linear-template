"""The steel moment frames and braced frames of a building, read from the model, and what NSCP Part 2A asks of each member.

* a moment frame: steel beams welded (not pinned) to steel columns, with these columns;
* a braced frame: braces, with the beams and columns they meet.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from osd.model.member import axes
from osd.steel import nscp
from osd.steel.seismic import BUCKLED, NAMES, Chevron, Joint, Role, expected, hinge_forces, panel_zone

LINE_OFFSET = 0.10                 # 526.2.3: parallel braces this share of the building width apart are one line
SHARE = (0.30, 0.70)
ALIKE = math.cos(math.radians(45.0))


def horizontal(f) -> np.ndarray:
    d = np.subtract(f.j, f.i)[:2].astype(float)
    return d / max(np.linalg.norm(d), 1e-9)


class Frames:
    """Which steel member is what. ``kinds``: (moment frame, braced frame), "" for none."""

    def __init__(self, analysis, framing, kinds: tuple[str, str]):
        self.a, self.b, self.framing, self.kinds = analysis, analysis.building, framing, kinds
        b = self.b
        self.steel = {f.name for f in b.frames.values() if b.sections[f.section].steel}
        between = [f for f in b.frames.values() if f.kind == "brace" and not f.truss]
        self.roof = {f.name for f in between if self._of_trusses(f)}
        self.braces = [f for f in between if f.name not in self.roof]
        self.notes: list[str] = []
        # beam -> its ends (0, 1) that are welded to a steel column, with a column there
        self.welded: dict[str, dict[int, list[str]]] = {}
        for f in b.frames.values():
            if f.kind == "beam" and f.name in self.steel and not f.path and not f.truss:
                ends = {}
                for end, release in enumerate((f.release_i, f.release_j)):
                    node = framing.nodes[f.name][-end][0] if end else framing.nodes[f.name][0][0]
                    here = [g for g in framing.at[node] if b.frames[g].kind == "column" and g in self.steel]
                    if here and "M3" not in release.split():
                        ends[end] = here
                if ends:
                    self.welded[f.name] = ends
        self.roles: dict[str, Role] = {}
        moment, braced = kinds
        if moment:
            for name, ends in self.welded.items():
                self._role(name, "beam").moment = moment
                for columns in ends.values():
                    for c in columns:
                        self._role(c, "column").moment = moment
        if braced:
            for f in self.braces:
                self._role(f.name, "brace").braced = braced
                for end, node in ((0, framing.nodes[f.name][0][0]), (1, framing.nodes[f.name][-1][0])):
                    for g in framing.at[node]:
                        other = b.frames[g]
                        if g in self.steel and not other.truss and (other.kind == "column" or other.kind == "beam" and self._in_plane(f, other)):
                            self._role(g, other.kind).braced = braced
        if self.welded and not moment:
            self.notes.append(f"{len(self.welded)} steel beams are welded to steel columns, and design.yaml names no steel moment frame: "
                              "these frames are checked without the rules of NSCP Part 2A")
        if braced and self.roof:
            self.notes.append(f"{len(self.roof)} braces join trusses to each other, in a roof or across it: they are checked without the rules "
                              "of the braced frames")
        if self.braces and not braced:
            self.notes.append("the braces are checked without the rules of NSCP Part 2A: no steel braced frame in design.yaml or criteria.yaml")
        self.meets = self._chevrons() if self.braces else {}

    def _of_trusses(self, f) -> bool:
        """Bracing of a roof or between trusses: both ends at joints of trusses."""
        ends = self.framing.nodes[f.name]
        return all(any(self.b.frames[g].truss for g in self.framing.at[node]) for node in (ends[0][0], ends[-1][0]))

    def _role(self, name: str, part: str) -> Role:
        return self.roles.setdefault(name, Role(part=part))

    @staticmethod
    def _in_plane(brace, beam) -> bool:
        return abs(float(horizontal(brace) @ horizontal(beam))) > 0.98

    # ---- braces ----
    def braces_at(self, node: int) -> list[tuple]:
        """(brace, +1 when this is its low end, -1 at its high end) at a node; a crossing of braces is not an end."""
        out = []
        for g in self.framing.at[node]:
            f = self.b.frames[g]
            if f.kind == "brace" and not f.truss and g not in self.roof:
                ends = self.framing.nodes[g]
                if node == ends[0][0]:
                    out.append((f, 1))
                elif node == ends[-1][0]:
                    out.append((f, -1))
        return out

    def _chevrons(self) -> dict[str, list[tuple[int, float]]]:
        """Beam -> (node, distance) of the places between its columns where braces meet it. K-bracing is named."""
        out = defaultdict(list)
        for f in self.b.frames.values():
            if f.kind == "brace" or f.truss:
                continue
            for node, s in self.framing.nodes[f.name][1:-1]:
                own = self.braces_at(node)
                if not own:
                    continue
                if f.kind == "column":
                    if any(self.b.frames[g].kind == "beam" for g in self.framing.at[node]):
                        continue
                    for brace, _ in own:
                        if self.kinds[1]:
                            self.roles[brace.name].wrong.append(
                                f"K-BRACING: it meets column {f.name} between floors, " + (
                                    "not permitted (NSCP 526.4.2 (AISC 341 13.4b))" if self.kinds[1] == "SCBF" else
                                    "which this template does not cover (NSCP 527.3 (AISC 341 14.3))"))
                elif any(self._in_plane(g, f) for g, _ in own):
                    out[f.name].append((node, s))
        if self.kinds[1]:
            for f in self.braces:
                for node in (self.framing.nodes[f.name][0][0], self.framing.nodes[f.name][-1][0]):
                    here = [self.b.frames[g] for g in self.framing.at[node]]
                    if any(g.kind == "column" for g in here) or node in self.a.mesh.supports:
                        continue
                    beams = [g for g in here if g.kind == "beam" and self._in_plane(f, g)]
                    if any(node == n for g in beams for n, _ in out.get(g.name, ())):
                        self.roles[f.name].chevron = True
                    elif beams:
                        self.roles[f.name].chevron = True
                        self.roles[f.name].wrong.append(f"BEAM {' AND '.join(sorted(g.name for g in beams))} ENDS AT THE BRACES: it is to run "
                                                        "through between its columns (NSCP 526.4.1, 527.3 (AISC 341 13.4a, 14.3))")
                    else:
                        self.roles[f.name].wrong.append("AN END OF IT MEETS NO COLUMN AND NO BEAM IN ITS PLANE")
        return dict(out)

    # ---- the axial force the floor hides ----
    def push_in_beams(self, forces) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Beam -> (fixed, unsigned) axial force of each combination from the horizontal force of the braces at its joints.

        A rigid floor takes this force out of the beams in the analysis. All of it is given to the beam at its end, half to each
        side where the braces meet it between its columns."""
        out = {}
        for f in self.b.frames.values():
            if f.kind != "beam" or f.name not in self.steel or not self.braces or f.truss:
                continue
            u, best = horizontal(f), None
            last = len(self.framing.nodes[f.name]) - 1
            for k, (node, _) in enumerate(self.framing.nodes[f.name]):
                own = [(g, side) for g, side in self.braces_at(node) if self._in_plane(g, f)]
                if not own:
                    continue
                static, spectral = forces.along([(g.name, side * float(horizontal(g) @ u) * math.cos(slope(g)), side) for g, side in own])
                share = 1.0 if k in (0, last) else 0.5
                pair = share * static, share * spectral
                best = pair if best is None else tuple(np.maximum(np.abs(p), np.abs(q)) for p, q in zip(best, pair))
            if best is not None and (np.abs(best[0]).max() + np.abs(best[1]).max()) > 1.0:
                out[f.name] = best
        return out

    # ---- lines of bracing ----
    def lines(self) -> pd.DataFrame:
        """The share of the horizontal force of each line of bracing that its braces take in tension, under the static seismic
        cases (526.2.3)."""
        rows, xy = [], np.array(self.a.mesh.xyz)[:, :2]
        cases = {}
        s = self.a.settings
        for name, (direction, sign, capped) in (s.seismic_cases.items() if s.seismic else ()):
            if sign and capped:
                cases.setdefault(direction, []).append(self.a.case(name))
        groups: list[dict] = []
        for f in self.braces:
            u = horizontal(f)
            u = u if (u[0] > 1e-6 or abs(u[0]) <= 1e-6 and u[1] > 0) else -u
            across = np.array([-u[1], u[0]])
            offset, wide = float(np.dot(f.i[:2], across)), float(np.ptp(xy @ across))
            for g in groups:
                if g["story"] == f.story and abs(float(u @ g["u"])) > 0.98 and abs(offset - g["offset"]) <= LINE_OFFSET * wide:
                    g["braces"].append(f)
                    break
            else:
                groups.append({"story": f.story, "u": u, "offset": offset, "braces": [f]})
        for g in groups:
            direction = "X" if abs(g["u"][0]) >= ALIKE else "Y"
            for case in cases.get(direction, ())[:1]:                            # the other way round the shares are swapped
                parts = []
                for f in g["braces"]:
                    row = self._row(f.name)
                    parts.append(float(case.F[row, 0]) * math.cos(slope(f)))
                total = sum(abs(p) for p in parts)
                share = sum(p for p in parts if p > 0) / total if total > 1.0 else 0.5
                rows.append({"Story": g["story"], "Direction": direction, "Braces": " ".join(f.name for f in g["braces"]),
                             "Horizontal force (kN)": round(total / 1e3, 1), "In tension (%)": round(100 * share, 1),
                             "In tension, other way (%)": round(100 * (1 - share), 1),
                             "Status": "OK" if SHARE[0] - 5e-3 <= share <= SHARE[1] + 5e-3 else "overstrength"})
        return pd.DataFrame(rows, columns=["Story", "Direction", "Braces", "Horizontal force (kN)", "In tension (%)",
                                           "In tension, other way (%)", "Status"])

    def _row(self, name: str) -> int:
        """A station in the lowest piece of a member."""
        k = self.a.mesh.pieces[name][0]
        return int(np.searchsorted(self.a.station_index, k))


def slope(f) -> float:
    return math.asin(abs(f.j[2] - f.i[2]) / f.length)


def fill_roles(frames: Frames, demands: dict, forces, options, omega: float) -> dict:
    """Puts on every member of a frame what the seismic checks need, and gives the tables of the frames."""
    b, roles = frames.b, frames.roles
    lines = frames.lines() if frames.kinds[1] else pd.DataFrame()
    for name, role in roles.items():
        d = demands[name]
        role.omega = omega
        fixed, loose, names = forces.special(b.frames[name], omega)
        if not len(names):
            continue
        low, high = fixed[..., 0] - loose[..., 0], fixed[..., 0] + loose[..., 0]
        n, m = np.unravel_index(low.argmin(), low.shape)[0], np.unravel_index(high.argmax(), high.shape)[0]
        role.push, role.pull = max(-float(low.min()), 0.0), max(float(high.max()), 0.0)
        role.combos = tuple(f"{names[k]}, with overstrength" for k in (n, m))
        both = np.abs(fixed) + loose
        role.ends = np.stack([both[:, 0].max(axis=0), both[:, -1].max(axis=0)])
        plain = forces.seismic_rows(b.frames[name])
        role.plain_push = max(-float((plain[0][..., 0] - plain[1][..., 0]).min()), 0.0)
        if name in frames.welded and role.moment:
            role.hinge = _hinge(frames, d, forces, options)
    if frames.kinds[0]:
        _joints(frames, demands, options)
    if frames.kinds[1]:
        for row in lines.to_dict("records"):
            if row["Status"] != "OK" and frames.kinds[1] == "SCBF":
                for name in row["Braces"].split():
                    roles[name].one_way = (f"its line has {row['In tension (%)']:.0f} % of the force in tension, outside 30 to 70 %: "
                                           "each brace is to take the overstrength force in compression (NSCP 526.2.3 (AISC 341 13.2c))")
        for name, places in frames.meets.items():
            if name in demands:
                roles[name].chevrons = [_chevron(frames, demands, forces, name, node, s) for node, s in places]
    return {"lines": lines}


def _face(b, column: str, beam) -> float:
    from osd.model.mesh import _column_reach

    g = b.frames[column]
    return _column_reach(b.sections[g.section], g.angle, np.subtract(beam.j, beam.i))


def _hinge(frames: Frames, d, forces, options) -> dict:
    """Where the beam yields, and the gravity shear with it. The hinges are at half the depth of the beam from the column
    unless design.yaml says otherwise."""
    b, f, ends = frames.b, frames.b.frames[d.name], frames.welded[d.name]
    depth = b.sections[f.section].depth
    away = options.hinge * depth
    face = {end: max(_face(b, c, f) for c in columns) for end, columns in ends.items()}
    pinned = [frames.a.mesh.offsets[d.name][e] for e in (0, 1) if e not in ends]
    Lh = f.length - sum(face.values()) - away * len(ends) - sum(pinned)
    fixed, names = forces.gravity(f)
    V = float(np.abs(fixed[:, [0, -1], 1]).max()) if len(names) else 0.0
    return {"Lh": max(Lh, 1.0), "sh": away, "face": face, "gravity": V, "both": len(ends) == 2}


def _joints(frames: Frames, demands: dict, options) -> None:
    b, framing = frames.b, frames.framing
    by_node = defaultdict(list)
    for beam, ends in frames.welded.items():
        for end in ends:
            by_node[framing.nodes[beam][-end][0] if end else framing.nodes[beam][0][0]].append((beam, end))
    for node, own in by_node.items():
        columns = [g for g in framing.at[node] if b.frames[g].kind == "column" and g in frames.steel]
        first = b.frames[columns[0]]
        depth_axis = axes(first.i, first.j, first.angle)[1][:2]
        for direction in ("X", "Y"):
            beams = []
            for name, end in own:
                f = b.frames[name]
                u = horizontal(f)
                if ("X" if abs(u[0]) >= ALIKE else "Y") != direction:
                    continue
                s, steel = b.sections[f.section], b.materials[b.sections[f.section].material]
                q = demands[name].role.hinge
                h = hinge_forces(s.shape, steel.fy, expected(steel, s.shape)[0], q)
                arm = q["sh"] + q["face"][end]
                beams.append({"name": name, "Mpr": h["Mpr"], "V": h["V"], "sh": q["sh"], "face": q["face"][end],
                              "Mf": h["Mpr"] + h["V"] * q["sh"], "Mpb": h["Mpr"] + h["V"] * arm, "u": u})
            if not beams:
                continue
            strong = abs(float(beams[0]["u"] @ depth_axis)) >= ALIKE
            above = [c for c in columns if framing.nodes[c][0][0] == node]
            heights = [b.frames[c].length for c in columns]
            others = {c: (b.sections[b.frames[c].section].shape, b.materials[b.sections[b.frames[c].section].material].fy) for c in columns}
            push = {c: demands[c].role.plain_push for c in columns}
            j = Joint(node, direction, strong, beams, push, sum(heights) / len(heights), not above, others)
            for c in columns:
                demands[c].role.joints.append(j)


def _chevron(frames: Frames, demands: dict, forces, name: str, node: int, at: float) -> Chevron:
    """The beam at braces that meet it between its columns: gravity with no help from the braces, one brace pulling with its
    expected strength and the other buckled, both ways of the sway. The beam is taken as simply supported."""
    b, f, d = frames.b, frames.b.frames[name], demands[name]
    L, u = f.length, horizontal(f)
    own = [(g, side) for g, side in frames.braces_at(node) if frames._in_plane(g, f)]
    x = np.asarray(d.x, float)
    hat = np.where(x <= at, x / max(at, 1.0), (L - x) / max(L - at, 1.0))
    force, names = forces.gravity(f)
    M, V = force[..., 5], force[..., 1]
    lift = np.zeros(len(names))
    for g, side in own:
        P = forces.gravity(b.frames[g.name])[0][:, 0, 0]
        lift += side * P * math.sin(slope(g))               # a brace below in compression, or one above in tension, holds it up
    ends = M[:, :1] + V[:, :1] * x[0], M[:, -1:] - V[:, -1:] * (L - x[-1])               # at the joints: dM/dx = -V2
    plain = M - (ends[0] * (1 - x / L) + ends[1] * x / L) + lift[:, None] * hat * at * (L - at) / L
    # shear of the simply supported beam at its two ends
    far = [plain[:, 0] / max(x[0], 1.0) if x[0] > 1 else -np.gradient(plain, x, axis=1)[:, 0] * -1,
           plain[:, -1] / max(L - x[-1], 1.0) if L - x[-1] > 1 else -np.gradient(plain, x, axis=1)[:, -1]]
    ordinary = frames.kinds[1] == "OCBF"
    best = None
    for way in (1.0, -1.0):
        Q = H = 0.0
        text = []
        for g, side in own:
            s, steel = b.sections[g.section], b.materials[b.sections[g.section].material]
            towards = float(horizontal(g) @ u)                     # from its low to its high end
            if towards * way > 0:                                  # the floor above moves with its high end: it gets longer
                T = expected(steel, s.shape)[0] * steel.fy * s.shape.A
                if ordinary and demands[g.name].role.pull > 0:     # 527.3: no more than the system can develop
                    T = min(T, demands[g.name].role.pull)
                N = T
                text.append(f"{g.name} {T / 1e3:.0f} kN tension")
            else:
                br = demands[g.name].bracing
                Pn = nscp.compression(s.shape, steel.fy, br.K[0] * br.x, br.K[1] * br.y).value / nscp.PHI_C
                N = -BUCKLED * Pn
                text.append(f"{g.name} {-N / 1e3:.0f} kN compression")
            Q -= side * N * math.sin(slope(g))                     # down is positive: a brace below that pulls
            H += side * N * towards * math.cos(slope(g))
        for k, combo in enumerate(names):
            m = plain[k] + Q * hat * at * (L - at) / L
            v = max(abs(far[0][k] + Q * (L - at) / L), abs(far[1][k] + Q * at / L))
            worst = float(np.abs(m).max())
            if best is None or worst > best.M:
                best = Chevron(at, worst, float(v), abs(H) / 2, Q, H, False, combo, text)
            else:
                best.V = max(best.V, float(v))
                best.N = max(best.N, abs(H) / 2)
    best.held = any(abs(at - s) < 1.0 for s in framing_places(frames, name))
    return best


def framing_places(frames: Frames, name: str) -> list[float]:
    return frames.framing.crossed(name)


# ---- tables ----
def joint_table(frames: Frames, demands: dict) -> pd.DataFrame:
    """Column-beam ratios, panel zones and continuity plates of the moment connections."""
    b, rows, seen = frames.b, [], set()
    special = frames.kinds[0] == "SMRF"
    for d in demands.values():
        for j in d.role.joints if d.role else ():
            if (j.node, j.direction) in seen:
                continue
            seen.add((j.node, j.direction))
            below = [c for c in j.columns if frames.framing.nodes[c][-1][0] == j.node] or list(j.columns)
            s, Fy = j.others[below[0]]
            beams = {q["name"]: (b.sections[b.frames[q["name"]].section].shape, b.materials[b.sections[b.frames[q["name"]].section].material].fy)
                     for q in j.beams}
            ratio, exempt = j.capacity({}) / max(j.demand, 1e-9), j.exempt({})
            row = {"Story": b.frames[below[0]].story, "Column": below[0], "Section": b.frames[below[0]].section, "Beams along": j.direction,
                   "Beams": " ".join(q["name"] for q in j.beams), "Sum Mpc (kN-m)": round(j.capacity({}) / 1e6, 1),
                   "Sum Mpb (kN-m)": round(j.demand / 1e6, 1), "Column / beam": round(ratio, 2),
                   "Column status": "not required" if not special or exempt else "OK" if ratio > 1.0 else "FAIL"}
            if j.strong and s.kind == "I":
                z = panel_zone(j, s, Fy, max(j.columns.values()), beams, special)
                thick = max(z["doubler"], z["least"]) if z["doubler"] > 0 else 0.0
                row.update({"Panel Ru (kN)": round(z["Ru"] / 1e3, 1), "Panel phiRn (kN)": round(z["Rn"] / 1e3, 1),
                            "Panel ratio": round(z["ratio"], 2), "Doubler plates (mm, total)": math.ceil(thick),
                            "Web at least (mm)": round(z["least"], 1),
                            "Web": "OK" if s.tw >= z["least"] else "too thin alone",
                            "Continuity plates": "needed" if z["continuity"] else "not needed by 524.5"})
            row["Brace beam flanges at the joint"] = "" if not special else "top" if ratio > 2.0 else "both"
            rows.append(row)
    columns = ["Story", "Column", "Section", "Beams along", "Beams", "Sum Mpc (kN-m)", "Sum Mpb (kN-m)", "Column / beam", "Column status",
               "Panel Ru (kN)", "Panel phiRn (kN)", "Panel ratio", "Doubler plates (mm, total)", "Web at least (mm)", "Web",
               "Continuity plates", "Brace beam flanges at the joint"]
    return pd.DataFrame(rows, columns=columns)


def connection_table(frames: Frames, demands: dict) -> pd.DataFrame:
    """The forces that the connections of the lateral frames are designed for (522.2, 524.2, 526.3, 527.4, 521.5)."""
    b, rows = frames.b, []

    def add(d, where, P=None, C=None, V=None, M=None, M2=None, rule=""):
        kn = [None if v is None else round(v / u, 1) for v, u in ((P, 1e3), (C, 1e3), (V, 1e3), (M, 1e6), (M2, 1e6))]
        rows.append([d.story, d.name, d.section, d.role.braced if d.kind == "brace" else d.role.moment or d.role.braced, where, *kn, rule])
    for d in demands.values():
        r = d.role
        if not r or not r.lateral or r.ends is None:
            continue
        s, steel = b.sections[d.section].shape, b.materials[b.sections[d.section].material]
        Ry, _ = expected(steel, s)
        if r.part == "beam" and r.moment and r.hinge:
            q = hinge_forces(s, steel.fy, Ry, r.hinge)
            for end in frames.welded[d.name]:
                if r.moment == "SMRF":
                    add(d, f"end {'IJ'[end]}", V=q["V"], M=q["Mpr"] + q["V"] * r.hinge["sh"], rule="1.1RyMp at the hinge, taken to the column face (NSCP 522.2.1)")
                else:
                    V = min(q["V"], max(r.ends[end, 1], r.hinge["gravity"]))
                    add(d, f"end {'IJ'[end]}", V=V, M=q["Mpr"], rule="1.1RyMp; shear at most with overstrength (NSCP 524.2.1)")
        elif r.part == "brace":
            Pn = nscp.compression(s, steel.fy, d.bracing.K[0] * d.bracing.x, d.bracing.K[1] * d.bracing.y).value / nscp.PHI_C
            T = Ry * steel.fy * s.A
            if r.braced == "SCBF":
                add(d, "both ends", P=T, C=1.1 * Ry * Pn, M=1.1 * Ry * steel.fy * min(s.Zx, s.Zy),
                    rule="RyFyAg, 1.1RyPn, 1.1RyMp unless the gusset lets the brace rotate (NSCP 526.3)")
            else:
                add(d, "both ends", P=min(T, r.pull), C=min(1.1 * Ry * Pn, r.push),
                    rule="RyFyAg, at most the force with overstrength (NSCP 527.4)")
        elif r.part == "column" and d.nodes[0] in frames.a.mesh.supports:
            H = d.length
            V2 = min(2 * Ry * steel.fy * s.Zx / H, r.ends[0, 1])
            V3 = min(2 * Ry * steel.fy * s.Zy / H, r.ends[0, 2])
            held = frames.a.mesh.supports[d.nodes[0]]
            M3 = min(1.1 * Ry * steel.fy * s.Zx, r.ends[0, 5])
            M2 = min(1.1 * Ry * steel.fy * s.Zy, r.ends[0, 4])
            extra = [g.name for g, _ in frames.braces_at(d.nodes[0])]
            add(d, "base", P=r.pull, C=r.push, V=math.hypot(V2, V3), M=M3 if {"RX", "RY"} & set(held) else 0.0,
                M2=M2 if {"RX", "RY"} & set(held) else 0.0,
                rule="with overstrength, at most the strength of the column (NSCP 521.5)" + (
                    f"; add the forces of the connection of {' '.join(extra)}" if extra else ""))
    return pd.DataFrame(rows, columns=["Story", "Member", "Section", "Frame", "Place", "Tension (kN)", "Compression (kN)", "Shear (kN)",
                                       "M3 (kN-m)", "M2 (kN-m)", "Rule"])


def frame_text(kinds: tuple[str, str]) -> str:
    return " and ".join(NAMES[k] for k in kinds if k)


__all__ = ["Frames", "connection_table", "fill_roles", "frame_text", "joint_table", "slope"]
