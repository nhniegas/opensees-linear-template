"""What the design of a curved beam needs beside the straight-beam rules of sdt.

sdt reads a beam as the straight line between its two joints. For a beam on an arc this module

* keeps its torsion: in plan it is needed for equilibrium, so NSCP 422.7.3.2 (ACI 22.7.3.2) does not let it drop
  to phi Tcr (422.7.3.1);
* takes its deflection from the analysis, which has the twist in it (M / EI integrated twice has not), with the
  effective inertia of its designed section (424.2.3.5 to 424.2.3.7);
* checks its axial force against 0.10 f'c Ag, up to which it is designed as a beam (409.5.2.1, 409.5.2.2);
* finds the beams it carries along the arc;
* gives the column joints the direction of the beam at the column, not that of its chord.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TABLE = "CURVED BEAMS"            # one row per joint and deflection combination
FAR_END = "~J"                    # the J end of a curved beam as a member of its own, for the column joints
AXIAL_SHARE = 0.10                # of f'c Ag
AXIAL_FAILED = "FAILED: AXIAL FORCE ABOVE 0.10 f'c Ag: DESIGN IT AS A COLUMN (NSCP 409.5.2.2; ACI 9.5.2.2)"
TENSION_FAILED = "FAILED: IN TENSION: NOT COVERED BY THE BEAM DESIGN"
TENSION_SHARE = 0.01              # of f'c Ag: less tension than this is not counted


def curved_table(connector) -> pd.DataFrame | None:
    """The joints of every curved beam and how far they go down under the deflection combinations."""
    b, mesh = connector.b, connector.mesh
    beams = [f for f in b.frames.values() if f.curved and not b.sections[f.section].steel]
    if not beams:
        return None
    moves = {}
    for c in connector.combinations:
        if c.name.startswith("DEF "):
            moves[c.name] = connector.results(c.name, "U")[0][3][:, 2]
    rows = []
    for f in beams:
        own = [mesh.elements[k] for k in mesh.pieces[f.name]]
        joints = [(own[0].ni, 0.0), *((e.nj, e.start + e.L) for e in own)]
        chord = np.subtract(f.j[:2], f.i[:2])
        for combo, uz in moves.items():
            for n, s in joints:
                share = float(np.dot(np.subtract(mesh.xyz[n][:2], f.i[:2]), chord) / np.dot(chord, chord))
                rows.append({"UniqueName": f.name, "Curve": f.curved, "Combo": combo, "Joint": str(n + 1), "Station": s,
                             "Share of the chord": share, "Down (mm)": -float(uz[n]),
                             "Chord (mm)": float(np.hypot(*chord)), "I33 used": f.mods.get("I33", 1.0)})
    return pd.DataFrame(rows)


def finish_beams(results: pd.DataFrame, tables: dict, design_again, options, pushes) -> pd.DataFrame:
    """The results of sdt with the curved beams put right. ``design_again(tables)`` designs with the torsion of the analysis."""
    table = tables.get(TABLE)
    if table is None or results.empty:
        return results
    plan = set(table.loc[table["Curve"] == "plan", "UniqueName"])
    if options.compatibility_torsion and plan:
        data = tables["FRAME DATA"]
        again = design_again({**tables, "FRAME DATA": data[data["UniqueName"].astype(str).isin(plan)]})
        if not again.empty:
            again["Torsion_Basis"] = "Analysis torsion (a curved beam needs it for equilibrium: NSCP 422.7.3.1; ACI 22.7.3.1)"
            results = _put(results, again)
    results = results.copy()
    for name in dict.fromkeys(table["UniqueName"]):
        rows = results["UniqueName"].astype(str) == name
        if rows.any():
            _deflection(results, rows, table[table["UniqueName"] == name], options)
            _axial(results, rows, tables["FACTORED LOADS"], name)
            if options.carrier_depth:
                _carried(results, rows, table[table["UniqueName"] == name], tables["CONNECTIVITY"], pushes)
    return results


def _put(results: pd.DataFrame, again: pd.DataFrame) -> pd.DataFrame:
    """``results`` with the rows of ``again`` in place of those of the same beam and face."""
    out, notes = results.copy(), results.attrs
    place = {(str(n), str(f)): k for k, (n, f) in enumerate(zip(out["UniqueName"], out["Face"]))}
    records = out.to_dict("records")
    for row in again.to_dict("records"):
        k = place.get((str(row["UniqueName"]), str(row["Face"])))
        if k is not None:
            records[k] = {**records[k], **row}
    out = pd.DataFrame(records, columns=list(out.columns) + [c for c in again.columns if c not in out.columns])
    out.attrs = notes
    return out


def _fail(results, rows, status: str) -> None:
    passing = rows & results["Design_Status"].astype(str).eq("OK")
    results.loc[passing, "Design_Status"] = status


def _deflection(results, rows, joints: pd.DataFrame, options) -> None:
    from design.concrete.beams.deflection import (COMBO_DEAD, COMBO_FULL, COMBO_ROOF, COMBO_SUSTAINED, DEFLECTION_FAILED,
                                                  time_factor)
    from design.criteria import dcr_targets

    first = results[rows].iloc[0]
    if not str(first.get("Deflection_Check", "")).startswith(("PASS", "FAIL")):
        return
    status = str(first.get("SupportStatus", ""))
    free = "J" if "Free at PtJ" in status else "I" if "Free at PtI" in status else ""
    ie = {z: float(first[f"Defl_Ie_{z}"]) for z in ("left", "mid", "right")}
    # 424.2.3.6: the average of the critical positive and negative sections; 424.2.3.7: a cantilever at its support
    inertia = ie["left"] if free == "J" else ie["right"] if free == "I" else (ie["mid"] + (ie["left"] + ie["right"]) / 2) / 2
    gross = float(first["Width"]) * float(first["Depth"]) ** 3 / 12
    softer = float(joints["I33 used"].iloc[0]) * gross / inertia
    shape = {}
    for combo, t in joints.groupby("Combo", sort=False):
        t = t.sort_values("Station")
        down, share = t["Down (mm)"].to_numpy(float), t["Share of the chord"].to_numpy(float)
        base = down[0] if free == "J" else down[-1] if free == "I" else down[0] + (down[-1] - down[0]) * share
        shape[combo] = (down - base) * softer
    dead, full = shape[COMBO_DEAD], shape[COMBO_FULL]
    held = shape.get(COMBO_SUSTAINED, dead + 0.25 * (full - dead))

    def largest(v) -> float:
        return float(np.abs(v).max())
    lam, chord = float(first["Defl_lambda"]), float(joints["Chord (mm)"].iloc[0])
    stages = options.stages()
    deducted = 0.0
    if stages.active:           # lambda = xi / (1 + 50 rho'), with xi 2.0 in lam
        deducted = lam * time_factor(stages.months_before_partitions) / 2.0 * stages.dead_share_before * largest(dead)
    creep = lam * largest(held)
    after = max(largest(lam * held + full - held) - deducted, largest(full - held))
    values = {"Defl_live_mm": round(largest(full - dead), 2), "Defl_live_limit_mm": round(chord / 360, 2),
              "Defl_long_mm": round(after, 2), "Defl_long_limit_mm": round(chord / options.long_limit, 2),
              "Defl_creep_mm": round(creep, 2), "Defl_total_mm": round(largest(full + lam * held), 2),
              "Defl_span_mm": round(chord), "Defl_support_ratio": None,
              "Defl_span": f"{first['UniqueName']} (curved: with its twist, over the straight distance between its ends)"}
    ratios = [largest(full - dead) / (chord / 360), after / (chord / options.long_limit)]
    if pd.notna(first.get("Defl_roof_mm")) and COMBO_ROOF in shape:
        roof = largest(shape[COMBO_ROOF] - dead)
        values |= {"Defl_roof_mm": round(roof, 2), "Defl_roof_limit_mm": round(chord / 180, 2)}
        ratios.append(roof / (chord / 180))
    if stages.active:
        values["Defl_deducted_mm"] = round(deducted, 2)
        values["Defl_first_load_mm"] = round(largest(dead) * stages.dead_share_before, 2)
        values["Defl_at_partitions_mm"] = round(largest(dead) * stages.dead_share_before + deducted, 2)
    values["Defl_ratio"] = round(max(ratios), 3)
    target = dcr_targets.limit(dcr_targets.beam_type(status), dcr_targets.DEFLECTION)
    passed = max(ratios) <= target + 1e-9
    values["Deflection_Check"] = "PASS" if passed else ("FAIL" if target >= 1 else f"FAIL: above the target ratio {target:g}")
    for key, value in values.items():
        if key in results.columns:
            results.loc[rows, key] = value
    results.loc[rows & results["Design_Status"].astype(str).eq(DEFLECTION_FAILED), "Design_Status"] = "OK"
    if not passed:
        _fail(results, rows, DEFLECTION_FAILED)


def _axial(results, rows, forces: pd.DataFrame, name: str) -> None:
    first = results[rows].iloc[0]
    P = pd.to_numeric(forces.loc[forces["UniqueName"].astype(str) == name, "P"], errors="coerce")       # kN
    limit = float(first["f'c"]) * float(first["Width"]) * float(first["Depth"]) / 1e3
    push, pull = max(-float(P.min()), 0.0), max(float(P.max()), 0.0)
    results.loc[rows, "Curved_Pu_kN"] = round(-push if push >= pull else pull, 1)
    results.loc[rows, "Curved_Pu_limit_kN"] = round(AXIAL_SHARE * limit, 1)
    if push > AXIAL_SHARE * limit:
        _fail(results, rows, AXIAL_FAILED)
    elif pull > TENSION_SHARE * limit:
        _fail(results, rows, TENSION_FAILED)


def _carried(results, rows, joints: pd.DataFrame, connectivity: pd.DataFrame, pushes) -> None:
    """The depth rule for the beams that end on the arc; what sdt found on the chord is dropped."""
    from design.concrete.beams.carriers import CARRIER_FAILED, NOT_A_CARRIER

    order = joints.drop_duplicates("Joint").sort_values("Station")["Joint"].astype(str).tolist()
    inside = set(order[1:-1])
    up = getattr(pushes, "pushes", pushes) or {}
    beams = connectivity[connectivity["DesignType"].astype(str).eq("Beam")]
    depth = dict(zip(results["UniqueName"].astype(str), pd.to_numeric(results["Depth"], errors="coerce")))
    carried = {}
    for n, i, j in zip(beams["UniqueName"].astype(str), beams["UniquePtI"].astype(str), beams["UniquePtJ"].astype(str)):
        for joint in {i, j} & inside:
            if up.get((n, joint), 0) >= 0 and n in depth:
                carried[n] = depth[n]
    results.loc[rows & results["Design_Status"].astype(str).eq(CARRIER_FAILED), "Design_Status"] = "OK"
    if not carried:
        results.loc[rows, ["Carried_Beam_Depth", "Carrier_Depth_Check"]] = [math.nan, NOT_A_CARRIER]
        return
    deepest = max(carried, key=carried.get)
    own = float(results.loc[rows, "Depth"].iloc[0])
    good = own + 1e-6 >= carried[deepest]
    results.loc[rows, "Carried_Beam_Depth"] = float(carried[deepest])
    results.loc[rows, "Carrier_Depth_Check"] = "PASS" if good else (
        f"FAIL: {own:.0f} deep, carries {deepest} ({carried[deepest]:.0f} deep)")
    if not good:
        _fail(results, rows, CARRIER_FAILED)


# ---- column joints ----
def joint_tables(tables: dict, beams: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The tables for the column design: a beam curved in plan as two beams, one along the tangent at each end."""
    table = tables.get(TABLE)
    names = [] if table is None else list(dict.fromkeys(table.loc[table["Curve"] == "plan", "UniqueName"]))
    if not names:
        return tables, beams
    out = dict(tables)
    for key in tables:
        t = tables[key]
        if key != TABLE and isinstance(t, pd.DataFrame) and "UniqueName" in t.columns and key != "POINTS":
            out[key] = _twice(t, names)
    points = tables["POINTS"]
    xyz = {str(n): np.array([float(x), float(y), float(z)]) for n, x, y, z in zip(
        points["UniqueName"], points["X"], points["Y"], points["Z"])}
    conn, more = out["CONNECTIVITY"].copy(), []
    label = conn["UniqueName"].astype(str)
    for name in names:
        t = table[(table["UniqueName"] == name)].drop_duplicates("Joint").sort_values("Station")
        joints, length = t["Joint"].astype(str).tolist(), float(t["Station"].max())
        for who, ends, column in ((name, joints[:3], "UniquePtJ"), (name + FAR_END, joints[:-4:-1], "UniquePtI")):
            p0, p1, p2 = (xyz[q] for q in ends)
            u1, u2 = (p1 - p0) / np.linalg.norm(p1 - p0), (p2 - p1) / np.linalg.norm(p2 - p1)
            u = u1 - (u2 - u1) * np.linalg.norm(p1 - p0) / (np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1))
            far = p0 + length * u / np.linalg.norm(u)
            made = f"{who}~far"
            more.append({**{c: None for c in points.columns}, "UniqueName": made, "X": far[0], "Y": far[1], "Z": far[2]})
            conn.loc[label == who, column] = made
    out["CONNECTIVITY"] = conn
    out["POINTS"] = pd.concat([points, pd.DataFrame(more, columns=points.columns)], ignore_index=True)
    return out, _twice(beams, names)


def _twice(t: pd.DataFrame, names) -> pd.DataFrame:
    copy = t[t["UniqueName"].astype(str).isin(names)].copy()
    copy["UniqueName"] = copy["UniqueName"].astype(str) + FAR_END
    out = pd.concat([t, copy], ignore_index=True)
    out.attrs = t.attrs
    return out


def plain_names(table):
    """The names of the model in place of those of ``joint_tables``."""
    if not isinstance(table, pd.DataFrame) or table.empty:
        return table
    out, notes = table.copy(deep=False), table.attrs
    for c in out.columns:
        if out[c].dtype == object or str(out[c].dtype).startswith("str"):
            out[c] = out[c].map(lambda v: v.replace(FAR_END, "") if isinstance(v, str) else v)
    out.attrs = notes
    return out
