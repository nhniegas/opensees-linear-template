"""The numbers of the report, taken from the analysis and the design once, for Word and Excel alike.

Forces kN, moments kN-m, lengths m or mm as each heading says, mass t.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from importlib import metadata

import numpy as np
import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.design.reasons import joint_columns
from osd.loads.lateral import cqc, cqc_matrix, nscp_spectrum
from osd.model.building import G
from osd.results.story import StoryResults

SPLIT = " | "              # between the reasons in a status


@dataclass
class Attention:
    """Something that fails, is on hold, or is left to the engineer."""

    status: str              # FAIL, HOLD, IRREGULAR or JUDGE
    what: str
    where: str
    detail: str
    value: float | None = None


def opensees_version() -> str:
    for name in ("openseespywin", "openseespylinux", "openseespymac", "openseespy"):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return ""


def number(value) -> float:
    """The number in a result cell, NaN where it holds words."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def numbers(column) -> pd.Series:
    return pd.to_numeric(column, errors="coerce")


# ---- the model ----
def levels(analysis) -> pd.DataFrame:
    """Every level from the top: elevation, story height, mass."""
    stories = StoryResults(analysis)
    mass = dict(stories.masses())
    rows = [[s.name, s.top / 1000, (s.top - s.bottom) / 1000, mass[s.name]] for s in stories.levels]
    rows.append(["Base", analysis.building.base / 1000, None, None])
    return pd.DataFrame(rows, columns=["Level", "Elevation (m)", "Height (m)", "Mass (t)"])


def sizes(building) -> pd.DataFrame:
    """The sections in use with their members and gross concrete volume."""
    found: dict[tuple, list] = defaultdict(lambda: [0, 0.0])
    for f in building.frames.values():
        s = building.sections[f.section]
        if s.steel:
            continue
        row = found[f.kind.capitalize(), f.section, s.size, building.materials[s.material].fc]
        row[0] += 1
        row[1] += s.area * f.length / 1e9
    for w in building.walls.values():
        length = float(np.hypot(w.b[0] - w.a[0], w.b[1] - w.a[1]))
        row = found["Wall", f"{w.thickness:.0f} thick", f"{w.thickness:.0f}", building.materials[w.material].fc]
        row[0] += 1
        row[1] += length * (w.z1 - w.z0) * w.thickness / 1e9
    for name, area in slab_areas(building).items():
        s = building.slabs[name]
        row = found["Slab", f"{s.thickness:.0f} thick", f"{s.thickness:.0f}", building.materials[s.material].fc]
        row[0] += 1
        row[1] += area * s.thickness / 1e9
    out = [[*key, *row] for key, row in sorted(found.items())]
    return pd.DataFrame(out, columns=["Member", "Section", "Size (mm)", "f'c (MPa)", "Number", "Concrete (m3)"])


def steel_sizes(building) -> pd.DataFrame:
    """The steel sections in use with their members and weight, without connections."""
    found: dict[tuple, list] = defaultdict(lambda: [0, 0.0, 0.0])
    for f in building.frames.values():
        s = building.sections[f.section]
        if s.steel:
            row = found[f.called.capitalize(), s.shape.name, s.material, s.line_weight(building.materials[s.material]) / 9.80665 * 1e3]
            row[0] += 1
            row[1] += f.length / 1e3
            row[2] += s.line_weight(building.materials[s.material]) * f.length / 9.80665e3
    return pd.DataFrame([[*key, *row] for key, row in sorted(found.items())],
                        columns=["Member", "Shape", "Steel", "kg/m", "Number", "Length (m)", "Weight (t)"])


def slab_areas(building) -> dict[str, float]:
    """Net plan area of each slab, mm2, openings of its level taken out."""
    from shapely import Polygon, union_all

    out = {}
    for s in building.slabs.values():
        if not s.opening:
            holes = union_all([Polygon(h).buffer(0) for h in building.cut_outs(s)])
            out[s.name] = Polygon(s.outline).buffer(0).difference(holes).area
    return out


def area_loads(building) -> pd.DataFrame:
    """The area loads by level (kPa), as modelled."""
    found = defaultdict(float)
    areas = slab_areas(building)
    for s in building.slabs.values():
        if not s.opening:
            key = (s.story, s.thickness, tuple(sorted((p, round(q * 1000, 3)) for p, q in s.loads.items() if q)))
            found[key] += areas[s.name] / 1e6
    order = {s.name: k for k, s in enumerate(building.stories)}
    rows = [[story, f"{t:.0f}", ", ".join(f"{p} {q:.2f}" for p, q in loads) or "none", area]
            for (story, t, loads), area in sorted(found.items(), key=lambda i: (-order[i[0][0]], i[0][1:]))]
    return pd.DataFrame(rows, columns=["Level", "Slab (mm)", "Load by pattern (kPa)", "Area (m2)"])


# ---- analysis ----
def modes(analysis) -> pd.DataFrame:
    m = analysis.modes
    share = m.mass_ratio
    rows = [[k + 1, t, *(100 * share[k, :2]), *(100 * share[:k + 1, :2].sum(axis=0))] for k, t in enumerate(m.periods)]
    return pd.DataFrame(rows, columns=["Mode", "T (s)", "UX (%)", "UY (%)", "Sum UX (%)", "Sum UY (%)"])


def seismic(analysis) -> pd.DataFrame:
    """The static base shear of every pattern."""
    rows = []
    for name, f in analysis.statics.items():
        capped = analysis.settings.seismic_cases[name][2]
        rows.append([name, f.direction, "drift" if not capped else "strength", f.period_a, f.period, f.coefficient,
                     f.weight / 1e3, f.base_shear / 1e3])
    return pd.DataFrame(rows, columns=["Pattern", "Dir.", "Used for", "TA (s)", "T used (s)", "V / W", "W (kN)", "V (kN)"])


def spectra(analysis) -> pd.DataFrame:
    """Dynamic base shear (all the mass, as the scale is set): at I g / R, the static one it is
    held to, and as scaled."""
    s, m = analysis.settings, analysis.modes
    if m is None or not s.seismic:
        return pd.DataFrame()
    sa = np.interp(m.periods, *nscp_spectrum(s.seismic.ca, s.seismic.cv))
    rho = cqc_matrix(np.sqrt(m.omega2), 0.05)
    rows = []
    for case in analysis.cases:
        if case.kind != "LinRespSpec":
            continue
        direction = s.spectra[case.name][0]
        k = "XY".index(direction)
        scale = float(analysis.scales[case.name])
        scaled = scale * float(cqc((m.participation[:, k] ** 2 * sa)[:, None], rho)[0]) / 1e3
        elastic = G * s.seismic.importance / s.seismic.r
        drift = case.name.endswith("D")
        static = next((f.base_shear / 1e3 for n, f in analysis.statics.items()
                       if f.direction == direction and s.seismic_cases[n][2] != drift), float("nan"))
        rows.append([case.name, direction, "drift" if drift else "strength", scaled * elastic / scale, static, scale,
                     scaled, scaled / static])
    return pd.DataFrame(rows, columns=["Case", "Dir.", "Used for", "V at I g / R (kN)", "Static V (kN)",
                                       "Scale (mm/s2)", "V scaled (kN)", "V / static V"])


def story_shears(analysis) -> pd.DataFrame:
    """Story shear in the direction of the case, kN: static strength pattern, spectrum, wind."""
    stories = StoryResults(analysis)
    names = analysis.names()
    static = {d: n for n, d in reversed(list(stories.static_seismic().items()))}
    dynamic = {analysis.settings.spectra[n][0]: n for n in reversed(names)
               if n in analysis.settings.spectra and not n.endswith("D")}
    wind = [c for c in analysis.cases if analysis.settings.wind and c.name in analysis.settings.wind_cases]
    floors = [f.story for f in analysis.engine.floors]
    rows = []
    for level in stories.levels:
        if level.name not in floors:
            continue
        row = [level.name]
        for k, d in enumerate("XY"):
            row.append(abs(stories.shear(static[d], level)[k]) / 1e3 if d in static else None)
            row.append(float(analysis.case(dynamic[d]).story[floors.index(level.name), k]) / 1e3 if d in dynamic else None)
            above = stories.floor_z >= level.top - 1.0
            row.append(max((abs(c.floor_forces[above, k].sum()) for c in wind), default=0.0) / 1e3 if wind else None)
        rows.append(row)
    columns = ["Story", *(f"{what} {d}" for d in "XY" for what in ("Static", "Spectrum", "Wind"))]
    return pd.DataFrame(rows, columns=columns)


def wind(analysis) -> pd.DataFrame:
    """The largest wind base shear each way against the least of NSCP 207B.4.7: 0.77 kPa on the
    wall area (the widest floor over the height from the ground to the top floor)."""
    s = analysis.settings
    floors = analysis.engine.floors
    if not s.wind or not s.wind_cases or not floors:
        return pd.DataFrame()
    base = next((x.elevation for x in analysis.building.stories if x.name == s.wind.bottom), analysis.building.base)
    height = max(f.z for f in floors) - base
    rows = []
    for k, d in enumerate("XY"):
        found = [(abs(c.floor_forces[:, k].sum()) / 1e3, f"{c.name} step {c.step}") for c in analysis.cases
                 if c.name in s.wind_cases]
        v, case = max(found, key=lambda x: round(x[0], 6))
        least = 0.77e-3 * height * max(f.width[1 - k] for f in floors) / 1e3
        rows.append([d, case, v, least, v >= least])
    return pd.DataFrame(rows, columns=["Dir.", "Case", "Base shear (kN)", "Least, 207B.4.7 (kN)", "Result"])


def drift(report) -> pd.DataFrame:
    """Every story at every stiffness level (sdt's ``DriftReport``)."""
    rows = []
    for level, _, _ in report.levels:
        for story, ds, dm, combo, wind, wind_combo in report.stories.get(level.name, []):
            rows.append([level.name, story, ds, dm, combo or "", wind, wind_combo or ""])
    return pd.DataFrame(rows, columns=["Stiffness", "Story", "Seismic DS/h", "DM/h", "Combination", "Wind D/h",
                                       "Wind combination"])


def drift_levels(report) -> pd.DataFrame:
    """The largest drift at each stiffness level against its limit."""
    rows = []
    for level, findings, periods in report.levels:
        stories = report.stories.get(level.name, [])
        seismic = max(((dm, story) for story, _, dm, _, _, _ in stories if dm is not None), default=(None, ""))
        blown = max(((w, story) for story, _, _, _, w, _ in stories if w), default=(None, ""))
        limits = [float(m) for f in findings for m in re.findall(r"limit (0\.\d+)", f.text)]
        limit = min(limits) if limits else (0.025 if periods and max(periods.values()) < 0.7 else 0.020)
        stiffness = report.modelled if level.as_modelled else f"beams {level.beam:.2f} Ig, columns {level.column:.2f} Ig"
        bad = any(f.status not in ("OK", "INFO", "N/A") for f in findings)
        rows.append([level.name, stiffness, seismic[0], seismic[1], limit, blown[0], 1 / report.wind_denominator, not bad])
    return pd.DataFrame(rows, columns=["Stiffness", "Effective I", "DM/h", "Story", "Limit", "Wind D/h", "Wind limit",
                                       "Passes"])


def equilibrium(analysis) -> pd.DataFrame:
    """Applied load against the support reactions of every static case, kN."""
    loads, rows = analysis.loads, []
    for c in analysis.cases:
        if c.kind != "LinStatic":
            continue
        got = c.R[:, :3].sum(axis=0)
        if c.name in analysis.building.patterns and c.floor_forces is None:
            down = np.sum(loads.lumped.get(c.name, 0.0)) + np.sum(loads.weights.get(c.name, 0.0))
            put = loads.nodal[c.name][:, :3].sum(axis=0)
            put[2] = -float(down) + (loads.direct[c.name][:, 2].sum() if c.name in loads.direct else 0.0)
        else:
            put = np.array([*c.floor_forces[:, :2].sum(axis=0), 0.0])
            force = analysis.statics.get(c.name)
            if force is not None and len(force.loose):
                put["XY".index(force.direction)] += force.loose.sum()
        if max(np.abs(put).max(), np.abs(got).max()) < 1.0:
            continue
        rows.append([c.name + (f" step {c.step}" if c.step else ""), *(put / 1e3), *(got / 1e3),
                     float(np.abs(put + got).max()) / 1e3])
    return pd.DataFrame(rows, columns=["Case", "Load X", "Load Y", "Load Z", "Reaction X", "Reaction Y", "Reaction Z",
                                       "Difference"])


def slab_load_check(analysis) -> pd.DataFrame:
    """Slab load by hand (net area x load) against what the beams and walls receive, kN."""
    b, areas = analysis.building, slab_areas(analysis.building)
    want, got = defaultdict(float), defaultdict(float)
    for name, area in areas.items():
        carried = sum((t1 + t2) / 2 * (e - a) for s, a, e, t1, t2 in analysis.loads.strips.get(name, ())
                      if isinstance(s, str))
        for pattern, q in b.slabs[name].loads.items():
            want[pattern] += q * area / 1e3
            got[pattern] += q * carried / 1e3
    rows = [[p, want[p], got[p], 100 * (got[p] / want[p] - 1)] for p in want if want[p]]
    return pd.DataFrame(rows, columns=["Pattern", "Area x load (kN)", "On beams and walls (kN)", "Difference (%)"])


def reactions(analysis) -> pd.DataFrame:
    """Support reactions of every static case, for the foundations."""
    xyz = np.array(analysis.mesh.xyz)
    at = sorted(analysis.mesh.supports)
    parts = []
    for c in analysis.cases:
        if c.R is not None and np.abs(c.R[at]).max() > 1.0:
            t = pd.DataFrame(c.R[at] / [1e3, 1e3, 1e3, 1e6, 1e6, 1e6], columns=["FX", "FY", "FZ", "MX", "MY", "MZ"])
            for k, (title, values) in enumerate((("Case", c.name), ("Step", c.step or ""), ("X (mm)", xyz[at, 0]),
                                                 ("Y (mm)", xyz[at, 1]), ("Z (mm)", xyz[at, 2]))):
                t.insert(k, title, values)
            parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ---- design ----
def beams(design, seismic: bool = True) -> pd.DataFrame:
    """One row per beam with its largest ratios. The strengths are worked out by sdt's calculation
    sheet from the designed bars, so the report, the workbook and the sheets say the same."""
    from design.concrete.beams.calculations import _beam_calc_member

    out = []
    for name, rows in design.beams.groupby("UniqueName", sort=False):
        top, bottom = rows[rows["Face"] == "TOP"], rows[rows["Face"] == "BOTTOM"]
        if top.empty or bottom.empty:
            continue
        top, bottom = top.iloc[0], bottom.iloc[0]
        tables = {t.title: t.rows for t in _beam_calc_member(top, bottom, seismic).tables}
        flexure = max((number(r[11]) for r in tables["Flexure"]), key=_known)
        shear = max((number(r[11]) for r in tables["Shear and torsion"]), key=_known)
        status = SPLIT.join(dict.fromkeys(str(s) for s in rows["Design_Status"]))
        from design.criteria import dcr_targets

        role = "Girder" if dcr_targets.beam_type(top.get("SupportStatus", "")) == dcr_targets.GIRDER else "Beam"
        bars = [max(sum(int(number(r.get(f"n_{z}_L{k}")) or 0) for k in (1, 2, 3)) for z in ("left", "mid", "right"))
                for r in (top, bottom)]
        out.append([str(name), role, top["Story"], top["SectProp"], f"{bars[0]}-{number(top['dm']):.0f}",
                    f"{bars[1]}-{number(top['dm']):.0f}",
                    f"{number(top['Stirrup_Legs']):.0f}L-{number(top['ds']):.0f} @ {number(top['Spacing_2H']):.0f} / "
                    f"{number(top['Spacing_Mid']):.0f}", flexure, shear, number(top.get("Defl_ratio")), status,
                    status.strip().upper() == "OK"])
    return pd.DataFrame(out, columns=["Beam", "Type", "Story", "Section", "Top bars", "Bottom bars",
                                      "Stirrups at ends / mid (mm)", "Flexure D/C", "Shear D/C", "Deflection ratio",
                                      "Status", "Passes"])


def _known(value: float) -> float:
    return -1.0 if np.isnan(value) else value


def columns(design) -> pd.DataFrame:
    """One row per column with its largest ratios over all combinations and both ends."""
    c = design.columns
    if not len(c):
        return pd.DataFrame()
    t = pd.DataFrame({"Column": c["UniqueName"].astype(str), "Story": c["Story"], "Section": c["Section"],
                      "Bars": numbers(c["Longitudinal_Bars"]), "Steel (%)": 100 * numbers(c["Reinforcement_Ratio"]),
                      "Ties": c["Transverse_Provision_Summary"].astype(str), "P-M D/C": numbers(c["Flexure_Utilization"]),
                      "Shear D/C": numbers(c["Shear_Utilization"]),
                      "Joint shear D/C": pd.concat([numbers(c["Joint_Shear_Utilization_X"]),
                                                    numbers(c["Joint_Shear_Utilization_Y"])], axis=1).max(axis=1),
                      "Column / beam strength": pd.concat([numbers(c["BCC_Ratio_X"]), numbers(c["BCC_Ratio_Y"])],
                                                          axis=1).min(axis=1)})
    biggest = dict.fromkeys(("Bars", "Steel (%)", "P-M D/C", "Shear D/C", "Joint shear D/C"), "max")
    out = t.groupby("Column", sort=False, as_index=False).agg(
        {"Story": "first", "Section": "first", **biggest, "Ties": "first", "Column / beam strength": "min"})
    why = {}
    failing = c[c["Column_Design_Status"].astype(str) != "PASS"]
    for name, text in zip(failing["UniqueName"].astype(str), failing["Design_Status_Reason"]):
        why.setdefault(name, []).extend(r for r in reasons(text) if r not in why.get(name, ()))
    out["Status"] = [SPLIT.join(why.get(n, ["OK"])) for n in out["Column"]]
    out["Own checks pass"] = [all(_of_joint(r) for r in why.get(n, ())) for n in out["Column"]]
    out["Passes"] = ~out["Column"].isin(set(failing["UniqueName"].astype(str)))
    return out


def _of_joint(reason: str) -> bool:
    return "joint" in reason.lower() or "418.8" in reason or "418.6.2.1(c)" in reason      # (c): a beam wider than its column


def reasons(text) -> list[str]:
    """``FAIL; FAIL: column shear strength`` as its reasons. A joint can have more after one FAIL, each ``NSCP ... (ACI ...): ...``."""
    parts = [re.sub(r"^FAIL:?\s*", "", p.strip()) for p in re.split(r";\s*(?=FAIL|WARN|NSCP \S+ \(ACI \S+\): )", str(text))]
    return [p for p in dict.fromkeys(parts) if p] or ["fails"]


def joints(design) -> pd.DataFrame:
    """One row per beam-column joint: joint shear and the strong column check."""
    j = design.joints
    if j is None or not len(j):
        return pd.DataFrame(columns=["Joint", "Place", "Columns", "Beams", "Joint shear D/C", "Column / beam strength",
                                     "Required", "Status", "Passes"])
    out = []
    for name, rows in j.groupby("Joint_Point", sort=False):
        shear = numbers(rows["Joint_Shear_Utilization"])
        worst = rows.loc[shear.idxmax()] if shear.notna().any() else rows.iloc[0]
        checks = pd.concat([rows["Joint_Shear_Check"], rows["Strong_Column_Check"], rows["Joint_Dimension_Check"]]).astype(str)
        there = str(worst["Columns_At_Joint"]).split(", ")
        lower = there[-1]
        bad = list(dict.fromkeys(r for text in checks if not text.startswith(("PASS", "N/A", "nan"))
                                 for r in reasons(joint_columns(text, there, lambda n: "" if n == lower else "above"))))
        out.append([str(name), f"top of {lower}", worst["Columns_At_Joint"], worst["Framing_Beams"], float(shear.max()),
                    float(numbers(rows["Column_Beam_Ratio"]).min()), float(numbers(rows["Required_Ratio"]).max()),
                    SPLIT.join(bad) or "OK", not bad])
    return pd.DataFrame(out, columns=["Joint", "Place", "Columns", "Beams", "Joint shear D/C", "Column / beam strength",
                                      "Required", "Status", "Passes"])


def steel(design) -> pd.DataFrame:
    """One row per steel member with its largest ratios."""
    s = getattr(design, "steel", None)
    if s is None:
        return pd.DataFrame()
    out = []
    for row in s.table.to_dict("records"):
        c = s.checks[row["UniqueName"]]
        why = [f"{p.split(':')[0].capitalize()} (NSCP {p.split('(NSCP ')[-1]}" for p in c.problems]
        out.append([row["UniqueName"], row["Kind"].capitalize(), row["Story"], row["Shape"], row["Steel"], row["Length (mm)"] / 1e3,
                    row["KLy (mm)"] / 1e3, row["Pu (kN)"], row["Mu3 (kN-m)"], row["Mu2 (kN-m)"], row["Strength ratio"], row["Shear ratio"],
                    row["Deflection ratio"], row["Seismic ratio"], row["Governed by"], row["Combination"], SPLIT.join(why) or "OK", c.passed])
    return pd.DataFrame(out, columns=["Member", "Kind", "Story", "Shape", "Steel", "Length (m)", "KLy (m)", "Pu (kN)", "Mu3 (kN-m)", "Mu2 (kN-m)",
                                      "Strength D/C", "Shear D/C", "Deflection ratio", "Seismic ratio", "Governed by", "Combination", "Status", "Passes"])


def walls(design) -> pd.DataFrame:
    """The stories of every wall as designed, one row per leg."""
    w = getattr(design, "wall_design", None)
    return w.table if w is not None else pd.DataFrame()


def slabs(design) -> pd.DataFrame:
    """Every slab panel as designed."""
    s = getattr(design, "slabs", None)
    return s.table if s is not None else pd.DataFrame()


def panel_failures(design) -> list[Attention]:
    """Walls and slab panels that do not pass."""
    out = []
    w, s = walls(design), slabs(design)
    if len(w):
        for (name, story), rows in w[w["Result"] != "PASS"].groupby(["Wall", "Story"], sort=False):
            ratio = float(rows["P-M ratio"].max())
            out.append(Attention("FAIL", f"Wall {name}", story, rows["Problems"].iloc[0] or "P-M ratio above 1.0",
                                 ratio if ratio > 1.0 else None))
    if len(s):
        for (flags, story), rows in s[s["Result"] != "PASS"].groupby(["Flags", "Story"], sort=False):
            out.append(Attention("FAIL", f"Slabs ({len(rows)})", f"{story}: " + ", ".join(rows["Area objects"]),
                                 flags or "does not pass"))
    return out


def attention(beam_table, column_table, joint_table, irregularity=None, drift_report=None, holds=(),
              design=None) -> list[Attention]:
    """All that is not settled, worst kind first: failing checks, holds, irregularities, judgements.
    A joint that fails is listed once, under the joints, not under its columns."""
    out = []
    has_joints = joint_table is not None and len(joint_table)
    for kind, table, names in (("Beams", beam_table, "Beam"), ("Columns", column_table, "Column"),
                               ("Joints", joint_table, "Place"), ("Steel members", steel(design), "Member")):
        if table is None or not len(table):
            continue
        by_reason = defaultdict(list)
        for row in table[~table["Passes"].astype(bool)].to_dict("records"):
            for reason in row["Status"].split(SPLIT):
                if not (kind == "Columns" and has_joints and _of_joint(reason)):
                    by_reason[reason].append(row)
        for reason, rows in by_reason.items():
            low = reason.lower()
            ratio = ("Joint shear D/C" if kind == "Joints" else "Seismic ratio" if kind == "Steel members" and "AISC 341" in reason else "Shear D/C" if "shear" in low else
                     "Strength D/C" if kind == "Steel members" and "deflection" not in low else
                     {"Beams": "Flexure D/C", "Columns": "P-M D/C"}.get(kind) if "flex" in low or "p-m" in low else None)
            worst = max((r[ratio] for r in rows if r.get(ratio) == r.get(ratio)), default=None) if ratio else None
            out.append(Attention("FAIL", f"{kind} ({len(rows)})", ", ".join(str(r[names]) for r in rows), reason,
                                 worst if worst is not None and worst > 1.0 else None))
    if getattr(design, "steel", None) is not None:
        out += [Attention("FAIL", "Steel system", "whole building", x) for x in design.steel.problems]
    out += panel_failures(design)
    if drift_report is not None:
        for level, findings, _ in drift_report.levels:
            out += [Attention("FAIL", f"Drift, {level.name}", "", f"{f.text} ({f.ref})")
                    for f in findings if f.status in ("FAIL", "WARN", "NG")]
    def finding(item) -> str:
        return re.sub("^IRREGULAR: ", "", f"{item.verdict} (") + re.sub(r"\s*\(UBC.*?\)", "", item.ref) + ")"

    out += [Attention("HOLD", str(h.get("item", "")), str(h.get("where", "")), str(h.get("detail", ""))) for h in holds]
    if irregularity is not None:
        for item in irregularity.report.items:
            if item.irregular:
                out.append(Attention("IRREGULAR", item.name, "", finding(item)))
        for item in irregularity.report.items:
            if item.status == "INFO":
                out.append(Attention("JUDGE", item.name, "", finding(item)))
    rank = {"FAIL": 0, "HOLD": 1, "IRREGULAR": 2, "JUDGE": 3}
    return sorted(out, key=lambda a: rank[a.status])
