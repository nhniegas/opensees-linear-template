"""The calculation of one steel member as tables, for the review page, the report and the calculation sheets."""
from __future__ import annotations

import math
from dataclasses import dataclass

from osd.steel import nscp
from osd.steel.members import SMALL_TORSION, UNITS, SteelDesign

KN, KNM = 1e3, 1e6


@dataclass
class Table:
    title: str
    header: list[str]
    rows: list[list]
    note: str = ""


def _n(v: float, places: int = 1) -> str:
    return "over all limits" if math.isinf(v) else f"{round(v, places) + 0.0:,.{places}f}"


def member_tables(design: SteelDesign, name: str, b) -> list[Table]:
    d, c = design.demands[name], design.checks[name]
    section = b.sections[d.section]
    s, m, v, o = section.shape, b.materials[section.material], c.values, design.options
    P, V2, V3, T, M2, M3 = v["forces"] * UNITS
    p, rx, ry = v["parts"]
    out = [Table("Section and steel", ["Item", "Value"], [
        ["Shape", s.name], ["Steel", f"{m.name}: Fy = {m.fy:g} MPa, Fu = {m.fu:g} MPa, E = {nscp.E:,.0f} MPa"],
        ["Size (mm)", f"d = {s.d:.1f}, bf = {s.bf:.1f}, tw = {s.tw:.1f}, tf = {s.tf:.1f}" if s.kind == "I" else
         f"{s.d:.1f} outside, design wall {s.tw:.2f}" if s.kind == "round" else f"{s.d:.1f} x {s.bf:.1f}, design wall {s.tw:.2f}"],
        ["A (mm2)", _n(s.A, 0)], ["Ix, Iy (10^6 mm4)", f"{_n(s.Ix / 1e6)}, {_n(s.Iy / 1e6)}"],
        ["Sx, Zx (10^3 mm3)", f"{_n(s.Sx / 1e3)}, {_n(s.Zx / 1e3)}"], ["Sy, Zy (10^3 mm3)", f"{_n(s.Sy / 1e3)}, {_n(s.Zy / 1e3)}"],
        ["rx, ry (mm)", f"{_n(s.rx)}, {_n(s.ry)}"], ["J (10^3 mm4)", _n(s.J / 1e3)],
        *([["Cw (10^9 mm6)", _n(s.Cw / 1e9)]] if s.kind == "I" else [])])]
    long, br = v["long"], d.bracing
    rows = [["Length (mm)", _n(d.length, 0)], ["K Lx (mm)", f"{long['Kx']:g} x {_n(long['Lx'], 0)} = {_n(v['KLx'], 0)}"],
            ["K Ly (mm)", f"{long['Ky']:g} x {_n(long['Ly'], 0)} = {_n(v['KLy'], 0)}"]]
    if s.kind == "I":
        places = ", ".join(f"{x / 1e3:.2f}" for x in br.top)
        rows += [["Flanges braced at (m)", places], ["Top flange along the slab", "held all along (given in design.yaml)" if br.top_held else "not counted"]]
    out.append(Table("Unbraced lengths", ["Item", "Value"], rows,
                     "Braced where another member meets it at 30 degrees or more, and at its ends." if d.kind == "beam" else
                     "Between its joints: a brace that crosses it holds it in their plane only." if d.kind == "brace" else
                     "Between the floors that hold the column line each way."))
    flex, comp = nscp.flexural_elements(s, m.fy), nscp.compression_elements(s, m.fy)
    out.append(Table("Local buckling (NSCP Tables 502.4.1 and 502.4.2)", ["Element", "Width / thickness", "Limits", "Class"], [
        *[[f"{e.name}, bending", _n(e.ratio), f"{e.compact:.1f} / {e.slender:.1f}", e.kind] for e in flex],
        *[[f"{e.name}, compression", _n(e.ratio), _n(e.slender), "slender" if e.kind == "slender" else "not slender"] for e in comp]]))

    def states(q, unit, mark=""):
        return [[f"{mark}{state}", _n(value / unit), f"NSCP {clause}"] for state, clause, value in q.states]

    out.append(Table("Compression", ["Limit state", "phi Pn (kN)", "Clause"], states(v["compression"], KN),
                     f"KL/r = {v['compression'].notes.get('KLr', 0):.0f}. Largest compression {_n(v['push'] / KN)} kN."))
    out.append(Table("Tension", ["Limit state", "phi Pn (kN)", "Clause"], states(v["tension"], KN),
                     f"Largest tension {_n(v['pull'] / KN)} kN. Net area {o.net_area:g} of the gross one: a value of design.yaml, "
                     "to be checked with the connection."))
    bending = nscp.flexure(s, m.fy, v["Lb"], v["Cb"])
    note = ""
    if s.kind == "I":
        q = bending.notes
        note = f"At the governing section: Lb = {_n(v['Lb'], 0)} mm, Cb = {v['Cb']:.2f}" + (
            f", Lp = {_n(q['Lp'], 0)} mm, Lr = {_n(q['Lr'], 0)} mm." if "Lp" in q else ".")
    out.append(Table("Bending about the strong axis", ["Limit state", "phi Mn (kN-m)", "Clause"], states(bending, KNM), note))
    out.append(Table("Bending about the weak axis", ["Limit state", "phi Mn (kN-m)", "Clause"], states(v["minor"], KNM)))
    q = c.ratios["Axial and bending"]
    form = "Pr/Pc + 8/9 (Mrx/Mcx + Mry/Mcy)" if p >= 0.2 else "Pr/(2 Pc) + Mrx/Mcx + Mry/Mcy"
    if s.kind == "round":
        form = form.replace("Mrx/Mcx + Mry/Mcy", "Mr/Mc")
    numbers = f"{p:.3f} + 8/9 ({rx:.3f} + {ry:.3f})" if p >= 0.2 else f"{p:.3f}/2 + {rx:.3f} + {ry:.3f}"
    out.append(Table("Axial force with bending", ["Item", "Value"], [
        ["Combination", q[1] + (" (spectrum: signs taken both ways)" if v["spectral"] else "")], ["At (m from the start)", f"{q[2] / 1e3:.2f}"],
        ["Pu, Mu3, Mu2", f"{_n(P)} kN, {_n(M3)} kN-m, {_n(M2)} kN-m"], ["B1 about the strong and weak axis", " and ".join(f"{x:.2f}" for x in v["B1"])],
        ["phi Pn, phi Mn3, phi Mn2", f"{_n(v['Pc'] / KN)} kN, {_n(v['Mcx'] / KNM)} kN-m, {_n(v['minor'].value / KNM)} kN-m"],
        [form, f"{numbers} = {q[0]:.2f}"]], f"NSCP {q[3]}; B1: NSCP 503.2.1.2. The P-Delta of the building is in the analysis."
        + (" Direct analysis: 0.8 EI and 0.8 EA, notional loads (NSCP A-7)." if d.soft < 1 else "")))
    q, at = c.ratios["Shear"], v["V"]
    out.append(Table("Shear", ["Item", "Value"], [
        ["Combination", q[1]], ["Vu2 / phi Vn2 (kN)", f"{_n(abs(at[1]) / KN)} / {_n(v['shear2'].value / KN)}"],
        ["Vu3 / phi Vn3 (kN)", f"{_n(abs(at[2]) / KN)} / {_n(v['shear3'].value / KN)}"], ["Ratio", f"{q[0]:.2f}"]],
        f"NSCP {v['shear2'].clause} and {v['shear3'].clause}. No stiffeners."))
    if "torsion" in v:
        rows = [[n, f"{r[0]:.2f}", r[1], f"NSCP {r[3]}"] for n, r in c.ratios.items() if n.startswith("Torsion")]
        out.append(Table("Torsion", ["Check", "Ratio", "Combination", "Clause"], rows,
                         f"phi Tn = {_n(v['torsion'].value / KNM)} kN-m. Below 0.20 phi Tn torsion is left out of the other checks (NSCP 508.3.2)."))
    elif "stress" in v:
        q = v["stress"]
        rows = [["Tu (kN-m)", _n(q["torque"] / KNM, 2)], ["Axial stress (MPa)", _n(q["axial"])], ["Strong-axis bending (MPa)", _n(q["M3"])],
                ["Weak-axis bending (MPa)", _n(q["M2"])], ["Warping (MPa)", _n(q["warping"])],
                ["Growth of the last two", _n(q["grow"], 2)], ["Normal stress / limit (MPa)", f"{_n(q['axial'] + q['M3'] + q['grow'] * (q['M2'] + q['warping']))} / {_n(q['limit'])}"],
                ["Shear stress / limit (MPa)", f"{_n(q['shear'])} / {_n(q['shear_limit'])}"]]
        rows += [[n, f"{r[0]:.2f} ({r[1]})"] for n, r in c.ratios.items() if n.startswith("Torsion")]
        out.append(Table("Torsion with warping", ["Item", "Value"], rows,
                         "NSCP 508.3.3 (AISC H3.3): elastic stresses, warping free and held at the welded ends, the larger. Growth and the "
                         "buckling check after AISC Design Guide 9, 4.7."))
    elif abs(d.forces[..., 3]).max() > 0:
        out[-1].note += f" Torsion gives under {SMALL_TORSION:g} MPa and is left out."
    if "deflection" in v:
        q = v["deflection"]
        out.append(Table("Deflection", ["Load", "Deflection (mm)", "Limit (mm)", "Ratio"], [
            [w, _n(q[k]), f"{_n(q['span'] / x)} (L/{x:g})", f"{c.ratios[f'{w} deflection'][0]:.2f}"]
            for w, k, x in (("Live load", "live", o.live_limit), ("Total", "total", o.total_limit))],
            f"L = {_n(q['span'], 0)} mm" + (", twice the overhang." if q["cantilever"] else ".")
            + " NSCP 512.3 leaves the limits to the engineer: they are values of design.yaml."))
    out += _seismic(design, d, c, b)
    if c.notes:
        out.append(Table("Notes", ["Note"], [[x] for x in c.notes]))
    return out


STRENGTH = ("Axial and bending", "Shear", "Live load deflection", "Total deflection")


def _seismic(design: SteelDesign, d, c, b) -> list[Table]:
    """The rules of Part 2A for a member of a steel frame that carries the earthquake."""
    q = c.values.get("seismic")
    if not q:
        return []
    out = [Table(f"Seismic rules, {q['frame']} (NSCP Part 2A)", ["Check", "Ratio", "Governing", "Clause"], [
        [name, f"{r[0]:.2f}", r[1], f"NSCP {r[3]}"] for name, r in c.ratios.items() if name not in STRENGTH and not name.startswith("Torsion")],
        f"Ry = {q['Ry']:g}, Rt = {q['Rt']:g}. Overstrength factor {d.role.omega:g}: largest compression {_n(d.role.push / KN)} kN, "
        f"tension {_n(d.role.pull / KN)} kN.")]
    if "chevron" in q:
        v = q["chevron"]
        out.append(Table("Beam at its braces (NSCP 526.4.1, 527.3)", ["Item", "Value"], [
            ["Braces", "; ".join(v["parts"])], ["Force of the braces on the beam, down (kN)", _n(v["Q"] / KN)],
            ["Mu, Vu, Nu", f"{_n(v['M'] / KNM)} kN-m, {_n(v['V'] / KN)} kN, {_n(v['N'] / KN)} kN"],
            ["phi Mn (kN-m)", f"{_n(v['phiMn'] / KNM)} with Lb = {_n(v['Lb'], 0)} mm"]],
            "The braces give no support to dead and live load. The beam is taken as simply supported."))
    t = design.connections
    rows = [] if t is None else t[t["Member"] == d.name].to_dict("records")
    if rows:
        keys = ["Place", "Tension (kN)", "Compression (kN)", "Shear (kN)", "M3 (kN-m)", "M2 (kN-m)"]
        out.append(Table("Forces for the design of its connections", keys, [
            [str(r[k]) if k == "Place" else "-" if r[k] is None or r[k] != r[k] else _n(r[k]) for k in keys] for r in rows], rows[0]["Rule"] + "."))
    t = design.joints
    rows = [] if t is None else t[(t["Column"] == d.name) | t["Beams"].str.split().apply(lambda x: d.name in x)].to_dict("records")
    if rows:
        keys = ["Story", "Column", "Beams along", "Column / beam", "Panel ratio", "Doubler plates (mm, total)", "Continuity plates"]
        out.append(Table("Moment connections", keys, [["-" if r[k] is None or r[k] != r[k] else f"{r[k]:g}" if isinstance(
            r[k], float) else str(r[k]) for k in keys] for r in rows],
            "Panel zone: NSCP 522.3, 510.10.6, with 1.1RyMp in the beams. Continuity plates by NSCP 524.5: the qualified connection "
            "decides them in a special frame (NSCP 522.5). The panel zone of an ordinary frame may take the forces of the analysis (NSCP 524.3)."))
    return out
