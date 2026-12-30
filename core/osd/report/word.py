"""The structural calculation report in Word: basis of design, model, seismic, member design, open items.

The order and the look are those of the company's report format. The Word template itself is not in
the repository: its path comes from the ``template`` argument, the environment variable
``OSD_REPORT_TEMPLATE`` or ``report_template`` in ``settings.local.yaml`` (git-ignored). Without one the same
report is written in a plain style.

What fails or is on hold comes first, in the summary and in Part G. Project data that was not given is
written in red and listed in Part G.
"""
from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from osd import paths
from osd.report import facts
from osd.report.docx_writer import Report

PART = {"A": "Part A  Basis of design", "B": "Part B  Model and verification", "C": "Part C  Seismic and lateral analysis",
        "D": "Part D  Member design", "E": "Part E  Foundations", "F": "Part F  Quantities",
        "G": "Part G  Open items and values to confirm"}


def find_template(given: Path | str | None = None) -> Path | None:
    """The company's Word template, if this PC has one."""
    if given is None:
        given = os.environ.get("OSD_REPORT_TEMPLATE")
    local = paths.ROOT / "settings.local.yaml"
    if not given and local.exists():
        import yaml

        given = (yaml.safe_load(local.read_text("utf-8")) or {}).get("report_template")
    if not given:
        return None
    path = Path(given)
    if not path.exists():
        raise FileNotFoundError(f"The report template is not there: {path}")
    return path


def write_report(project: dict, analysis, design, irregularity, drift, views: list, out: Path,
                 template: Path | None = None, loop=None, options=None, rho: dict | None = None,
                 calc_files: list | tuple = ()) -> Path:
    """Write the report and return the path of the .docx.

    ``project``: title, subtitle, document_no (or job_number), revision, date, client, location, company,
    prepared_by, checked_by, approved_by, status, scope, occupancy, system, foundation, soil,
    fy_note; lists: companions, assumptions, to_confirm, and holds (item, where, detail).
    ``views``: (picture file, caption). ``loop``: the result of the design loop. ``options``: the
    DesignOptions used. ``rho``: the redundancy of each direction. ``calc_files``: the calculation PDFs."""
    c = _Content(project, analysis, design, irregularity, drift, loop, options, rho, calc_files)
    r = Report(find_template(template))
    r.header(c.title, c.number, c.revision, "SI units, NSCP 2015")
    _cover(r, c)
    _control(r, c)
    _summary(r, c)
    _basis(r, c, views)
    _model(r, c)
    _seismic(r, c)
    _members(r, c)
    _foundations(r, c)
    _quantities(r, c)
    _open_items(r, c)
    return r.save(Path(out))


# ---- what the parts share ----
def _n(value, places: int = 1) -> str:
    if value is None or isinstance(value, str) or value != value:
        return value if isinstance(value, str) and value else "-"
    text = f"{value:,.{places}f}"
    return text[1:] if text.startswith("-") and not text.strip("-0.,") else text


def _cells(table: pd.DataFrame, places: dict | int = 2) -> list[list[str]]:
    """The rows as text; ``places``: decimals of a column, by name."""
    out = []
    for row in table.itertuples(index=False):
        line = []
        for name, v in zip(table.columns, row):
            if isinstance(v, (bool, np.bool_)):
                line.append("PASS" if v else "FAIL")
            elif isinstance(v, (int, np.integer)):
                line.append(f"{v:,d}")
            elif isinstance(v, (float, np.floating)):
                line.append(_n(float(v), places.get(name, 2) if isinstance(places, dict) else places))
            else:
                line.append("" if v is None else str(v))
        out.append(line)
    return out


def _count(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "es" if word.endswith("ch") else "s")


def _short(names: str, most: int = 14) -> str:
    parts = [p for p in names.split(", ") if p]
    return ", ".join(parts[:most]) + (f" and {len(parts) - most} more" if len(parts) > most else "")


class _Content:
    def __init__(self, project, analysis, design, irregularity, drift, loop, options, rho, calc_files):
        self.project = dict(project or {})
        self.a, self.design, self.irregularity, self.drift = analysis, design, irregularity, drift
        self.loop, self.rho, self.calc_files = loop, rho or {}, [Path(p) for p in calc_files]
        if options is None:
            from osd.design.members import DesignOptions

            options = DesignOptions()
        self.options = options
        self.settings, self.building = analysis.settings, analysis.building
        self.missing: list[str] = []
        has = lambda t: t is not None and len(t)
        d = design
        self.beams = facts.beams(d, options.smrf) if d is not None and has(d.beams) else pd.DataFrame()
        self.columns = facts.columns(d) if d is not None and has(d.columns) else pd.DataFrame()
        self.joints = facts.joints(d) if d is not None and has(d.joints) else pd.DataFrame()
        self.todo = facts.attention(self.beams, self.columns, self.joints, irregularity, drift,
                                    self.project.get("holds") or (), d)
        self.walls, self.slabs, self.steel = facts.walls(d), facts.slabs(d), facts.steel(d)
        self.title = str(self.project.get("title") or self.building.title or "Structure")
        self.number = str(self.project.get("document_no") or self.project.get("job_number") or "")
        self.revision = str(self.project.get("revision") or "R0")
        self.version = facts.opensees_version()
        b = self.building
        used = {b.sections[f.section].material for f in b.frames.values()} | {w.material for w in b.walls.values()}
        used |= {x.material for x in b.slabs.values() if not x.opening}
        self.concrete = any(not getattr(b.materials[m], "steel", False) for m in used)      # a steel roof alone has none

    def fact(self, key: str, label: str) -> str:
        """A given value, or red words that are listed in Part G."""
        value = self.project.get(key)
        if value not in (None, ""):
            return str(value)
        if label not in self.missing:
            self.missing.append(label)
        return f"[[{label}: to confirm]]"

    def of(self, status: str) -> list:
        return [t for t in self.todo if t.status == status]

    @property
    def failing(self) -> list:
        return self.of("FAIL")

    @property
    def verdict(self) -> str:
        if self.failing:
            return "HOLD - checks fail"
        if self.design is None:
            return "Analysis only - members not designed"
        return "HOLD - items are open" if self.of("HOLD") else "For review"


# ---- front part ----
def _cover(r: Report, c: _Content) -> None:
    if r.logo is not None:
        r.doc.element.body.insert(0, r.logo)
    r.text("STRUCTURAL CALCULATION REPORT", 10, "595959", True, before=120 if r.logo is not None else 160, after=6)
    r.text(c.title, 22, bold=True, after=4)
    if c.project.get("subtitle"):
        r.text(str(c.project["subtitle"]), 11, after=4)
    r.text(f"Linear analysis in OpenSees, design to NSCP 2015: {len(c.building.stories)} levels, " +
           _count(len(c.building.frames), "frame member") + (f", {_count(len(c.building.walls), 'wall')}" if c.building.walls else ""), 9, "595959", after=30)
    r.table(None, [["Document No.", (c.number or c.fact("document_no", "Document number")) + f"  {c.revision}"],
                   ["Date", c.project.get("date") or f"{date.today():%d %B %Y}"],
                   ["Client", c.fact("client", "Client")], ["Location", c.fact("location", "Location")],
                   ["Code basis", "National Structural Code of the Philippines (NSCP) 2015, 7th Edition, Volume 1"],
                   ["Units", "SI: kN, m, MPa; sections in mm"],
                   ["Status", c.project.get("status") or c.verdict]], [25, 75], first_bold=True)
    r.end_cover()


def _control(r: Report, c: _Content) -> None:
    r.text("Document control", 11, bold=True, after=5, keep=True)
    r.table(["Revision", "Date", "Description", "Prepared", "Checked", "Approved"],
            [[c.revision, c.project.get("date") or f"{date.today():%d %B %Y}", c.project.get("description") or "Issued for review",
              c.fact("prepared_by", "Prepared by"), c.fact("checked_by", "Checked by"), c.fact("approved_by", "Approved by")]],
            [10, 17, 25, 16, 16, 16])
    files = [[Path(p).name, "Member calculations"] for p in c.calc_files]
    files += [list(x) if isinstance(x, (list, tuple)) else [str(x), ""] for x in c.project.get("companions") or ()]
    if files:
        r.text("Companion files", 11, bold=True, before=8, after=5, keep=True)
        r.table(["File", "Holds"], files, [60, 40])
    r.text("Contents", 11, bold=True, before=8, after=5, keep=True)
    r.contents()


def _summary(r: Report, c: _Content) -> None:
    a = c.a
    r.heading(1, "Executive summary", new_page=True)
    r.text(c.project.get("scope") or
           f"This report gives the linear analysis and the member design of {c.title} to NSCP 2015. The structure was "
           f"analysed in OpenSees and its {'beams, columns and beam-column joints' if c.concrete else 'steel members'} were designed from those forces.")
    if c.failing:
        r.text("**The design is not finished: the checks below fail.** Each has to be resolved before the design is issued.",
               after=4, keep=True)
        _attention_table(r, c.failing, "Checks that fail")
    if c.of("HOLD"):
        _attention_table(r, c.of("HOLD"), "Items on hold")
    lines = []
    m = a.modes
    if m is not None:
        t = facts.modes(a)
        first = {d: t.loc[t[f"U{d} (%)"].idxmax()] for d in "XY"}
        lines.append(f"Periods: {_n(first['X']['T (s)'], 3)} s in X, {_n(first['Y']['T (s)'], 3)} s in Y; "
                     f"{_n(t['Sum UX (%)'].iloc[-1])} % and {_n(t['Sum UY (%)'].iloc[-1])} % of the mass in {len(t)} modes.")
    s = facts.seismic(a) if c.settings.seismic else pd.DataFrame()
    s = s[s["Used for"] == "strength"] if len(s) else s
    if len(s):
        by = s.groupby("Dir.")["V (kN)"].max()
        lines.append("Static base shear: " + ", ".join(f"{_n(v)} kN in {d}" for d, v in by.items())
                     + f" ({_n(100 * s['V / W'].max())} % of W = {_n(s['W (kN)'].max(), 0)} kN).")
    if c.drift is not None:
        lev = facts.drift_levels(c.drift).sort_values("DM/h", ascending=False).iloc[0]
        lines.append(f"Largest story drift: {_n(lev['DM/h'], 4)} h at {lev['Story']} against {_n(lev['Limit'], 3)} h (NSCP 208.6.5.1).")
    for name, t, ratios in (("Beams", c.beams, ("Flexure D/C", "Shear D/C")), ("Columns", c.columns, ("P-M D/C", "Shear D/C")),
                            ("Joints", c.joints, ("Joint shear D/C",)), ("Steel members", c.steel, ("Strength D/C", "Shear D/C"))):
        if len(t):
            ok = t["Own checks pass"] if "Own checks pass" in t else t["Passes"]
            lines.append(f"{name}: {int(ok.sum())} of {len(t)} pass; largest "
                         + ", ".join(f"{x.replace(' D/C', '')} D/C {_n(t[x].max(), 2)}" for x in ratios) + ".")
    if c.irregularity is not None:
        odd = c.of("IRREGULAR")
        lines.append("Irregularities found: " + (", ".join(_plain_type(x.what) for x in odd) if odd else "none of the types that can be calculated")
                     + f"; {len(c.of('JUDGE'))} types are left to the engineer.")
    r.box("Key results", lines)
    r.heading(2, "Conclusion")
    open_items = "Part G lists everything that is still open."
    if c.failing:
        kinds = "; ".join(f"{t.what.lower() if not t.what.startswith('P-') else t.what}: {t.detail}" for t in c.failing[:4])
        more = f"; and {len(c.failing) - 4} more in the table of checks that fail" if len(c.failing) > 4 else ""
        r.text(f"**The structure as modelled does not comply with NSCP 2015.** What fails: {kinds}{more}. The members and joints named above "
               f"are on HOLD until the sizes, bars or layout are changed and the analysis and design are run again. {open_items}")
    elif c.design is None:
        r.text(f"The analysis is complete. No members were designed, so nothing is concluded on strength. {open_items}")
    else:
        r.text("The members designed in this report pass the checks made on them, for the loads and criteria of Part A. "
               + ("This holds only when the items on hold are settled. " if c.of("HOLD") or c.missing else "") + open_items)


def _plain_type(name: str) -> str:
    return re.sub(r"^\d+\.\s*", "", name).split(" (")[0].lower()


def _attention_table(r: Report, items: list, caption: str) -> None:
    r.table(["Status", "Item", "Where", "What", "Worst D/C"],
            [[t.status, t.what, _short(t.where), t.detail, _n(t.value, 2)] for t in items], [10, 13, 33, 34, 10], caption, right=(4,))


# ---- Part A ----
def _basis(r: Report, c: _Content, views) -> None:
    b = c.building
    r.heading(1, PART["A"], new_page=True)
    r.heading(2, "A1  Project and structure")
    top, base = max(x.top for x in _levels(c)), b.base
    system = c.project.get("system") or ("Special reinforced concrete moment-resisting frames" if c.options.smrf and not b.walls and len(c.columns)
                                         else c.fact("system", "Structural system"))
    r.table(["Item", "Value"],
            [["Structure", c.title], ["Location", c.fact("location", "Location")], ["Use", c.fact("occupancy", "Occupancy")],
             ["Levels", f"{len(b.stories)}, {_n((top - base) / 1000, 2)} m from the base of the model to the top"],
             ["Lateral system", system], ["Foundation", c.fact("foundation", "Foundation type")]], [25, 75], "The structure", first_bold=True)
    t = facts.levels(c.a)
    r.table(list(t.columns), _cells(t, {"Mass (t)": 1}), [30, 22, 22, 22], "Levels and seismic mass", right=(1, 2, 3),
            note="Mass as used in the modal analysis.")
    for path, caption in views or ():
        r.figure(Path(path), str(caption))
    r.heading(2, "A2  Codes")
    for line in ("National Structural Code of the Philippines (NSCP) 2015, 7th Edition, Volume 1. It governs.",
                 "ACI 318M-14, the source of NSCP Chapter 4; its clause is given in brackets after the NSCP one.",
                 "UBC 1997, the source of NSCP Section 208, only where NSCP refers to it or is silent."):
        r.bullet(line)
    r.heading(2, "A3  Materials")
    used = defaultdict(set)
    for f in b.frames.values():
        used[b.sections[f.section].material].add(f.called + "s")
    for w in b.walls.values():
        used[w.material].add("walls")
    for x in b.slabs.values():
        if not x.opening:
            used[x.material].add("slabs")
    if c.concrete:
        r.table(["Material", "f'c (MPa)", "Ec (MPa)", "Unit weight (kN/m3)", "Used in"],
                [[m, _n(b.materials[m].fc, 2), _n(b.materials[m].E, 0), _n(b.materials[m].weight * 1e6, 2), ", ".join(sorted(v))]
                 for m, v in sorted(used.items()) if not getattr(b.materials[m], "steel", False)], [16, 14, 16, 22, 32], "Concrete", right=(1, 2, 3))
    steels = {m: v for m, v in used.items() if getattr(b.materials[m], "steel", False)}
    if steels:
        r.table(["Material", "Fy (MPa)", "Fu (MPa)", "E (MPa)", "Used in"],
                [[m, _n(b.materials[m].fy, 0), _n(b.materials[m].fu, 0), _n(b.materials[m].E, 0), ", ".join(sorted(v))]
                 for m, v in sorted(steels.items())], [16, 14, 16, 22, 32], "Structural steel", right=(1, 2, 3))
    bars = c.options.beam_bars, c.options.column_bars
    fy = sorted({_n(v, 0) for t in (_raw(c, "beams"), _raw(c, "columns")) for k in ("fy", "fy_MPa") if k in t
                 for v in facts.numbers(t[k]).dropna().unique()})
    if c.concrete:
        r.table(["Item", "Beams", "Columns"],
                [["Main bars (mm)", _n(bars[0].get("dm"), 0), _n(bars[1].get("dmain"), 0)],
                 ["Stirrups and ties (mm)", _n(bars[0].get("ds"), 0), _n(bars[1].get("dties"), 0)],
                 ["Clear cover (mm)", _n(bars[0].get("cc"), 0), _n(bars[1].get("cover"), 0)],
                 ["fy of the main bars (MPa)", ", ".join(fy) or "-", ", ".join(fy) or "-"]], [40, 30, 30], "Reinforcement", right=(1, 2))
    _loads(r, c)
    _combinations(r, c)
    r.heading(2, "A6  Analysis model")
    r.text(f"The structure was analysed in OpenSees (openseespy {c.version or 'version not found'}), linear and elastic, in three dimensions. "
           f"Part B gives the assumptions and the checks of the model.")
    r.heading(2, "A7  Acceptance criteria")
    limit = min(facts.drift_levels(c.drift)["Limit"]) if c.drift is not None else None
    rows = [["Strength of members", "Demand / design strength not over 1.0", "NSCP Table 421.2.1 (ACI Table 21.2.1)"],
            ["Joint shear", "Demand / design strength not over 1.0, phi 0.85", "NSCP 418.8.4, 421.2.4.3 (ACI 18.8.4, 21.2.4.3)"],
            ["Strong column", "Sum of column Mn at least 1.2 times that of the beams", "NSCP 418.7.3.2 (ACI 18.7.3.2)"],
            ["Beam deflection", f"L/360 live, L/{c.options.long_limit} after attachment of partitions", "NSCP Table 424.2.2 (ACI Table 24.2.2)"],
            ["Stability", "theta over 0.10: P-delta to be included", "NSCP 208.6.3"]]
    if not c.concrete:
        rows = []
    if limit:
        rows.insert(4, ["Seismic story drift", f"0.7 R times the elastic drift, not over {limit:.3f} h", "NSCP 208.6.4, 208.6.5"])
        rows.insert(5, ["Wind story drift", f"h / {c.drift.wind_denominator:.0f}", "Project limit; NSCP 207 sets none"])
    at_ground = c.concrete and _raw(c, "columns").attrs.get("ground_floor_columns")
    if at_ground:
        rows.insert(1, ["Shear of the first story columns", f"Ve with the column's own Mpr at the ground floor ({len(at_ground)} columns), not limited by the "
                        "tie beams", "NSCP 418.7.6.1.1 (ACI 18.7.6.1.1, R18.7.6.1.1)"])
    if len(c.steel):
        o = c.design.steel.options
        rows += [["Strength of steel members", "Demand / design strength not over 1.0 (LRFD)", "NSCP Chapter 5; cold-formed: its Part 3"],
                 ["Deflection of steel beams", f"L/{o.live_limit:g} live, L/{o.total_limit:g} dead and live", "The engineer's; NSCP 512.3 gives no numbers"]]
    if rows:
        r.table(["Check", "Criterion", "Reference"], rows, [22, 43, 35], "Acceptance criteria")
    if c.concrete and c.options.choices():
        r.table(["Item", "Choice of the engineer", "Reference"], [list(x) for x in c.options.choices()], [25, 42, 33],
                "Design choices that leave a check out or change its rule")


def _raw(c: _Content, kind: str) -> pd.DataFrame:
    t = getattr(c.design, kind, None) if c.design is not None else None
    return t if t is not None else pd.DataFrame()


def _levels(c: _Content):
    from osd.results.story import StoryResults

    return StoryResults(c.a).levels


def _loads(r: Report, c: _Content) -> None:
    b, s = c.building, c.settings
    r.heading(2, "A4  Loads")
    r.table(["Pattern", "Type", "Self weight"], [[p.name, p.kind, "included" if p.self_weight else "-"] for p in b.patterns.values()],
            [40, 35, 25], "Load patterns")
    t = facts.area_loads(b)
    if len(t):
        r.table(list(t.columns), _cells(t, {"Area (m2)": 1}), [15, 14, 53, 18], "Area loads on the slabs, besides self weight", right=(1, 3),
                note="Net areas, openings taken out. Live loads: NSCP 205.3; reduced in the member design where the type is reducible."
                if c.options.reduce_live else "Net areas, openings taken out. Live loads: NSCP 205.3; not reduced.")
    q = s.seismic
    if q:
        soil = c.fact("soil", "Soil profile type and seismic source")
        r.table(["Item", "Symbol", "Value", "Reference"],
                [["Soil profile and source", "", soil, "NSCP 208.4.3, Tables 208-2, 208-4"],
                 ["Zone factor", "Z", _n(q.zone_factor, 2), "NSCP Table 208-3"], ["Near-source factor", "Nv", _n(q.nv, 2), "NSCP Table 208-6"],
                 ["Seismic coefficients", "Ca, Cv", f"{q.ca:.3f}, {q.cv:.3f}", "NSCP Tables 208-7, 208-8"],
                 ["Importance factor", "I", _n(q.importance, 2), "NSCP Table 208-1"],
                 ["Response modification factor", "R", _n(q.r, 1), "NSCP Table 208-11A"],
                 ["Period coefficient", "Ct", f"{q.ct:.4f}", "NSCP 208.5.2.2"],
                 ["Accidental eccentricity", "", f"{100 * q.eccentricity:.0f} % of the plan dimension", "NSCP 208.5.1.3"]],
                [30, 12, 30, 28], "Earthquake load")
    w = s.wind
    if w:
        r.table(["Item", "Value", "Reference"],
                [["Basic wind speed", f"{w.speed_mph * 1.609344:.0f} kph", "NSCP 207A.5.1"], ["Exposure", w.exposure, "NSCP 207A.7.3"],
                 ["Kzt, Kd, G", f"{w.kzt:.2f}, {w.kd:.2f}, {w.gust:.2f}", "Kd: NSCP Table 207A.6-1; G: 207A.9.1"],
                 ["Velocity pressure at the top", f"{_wind_pressure(c):.2f} kPa", "NSCP 207B.3.2"],
                 ["Load cases", "Cases of Figure 207B.4-8, eccentricity "
                                f"{100 * w.eccentricity:.0f} %", "NSCP 207B.4.6"]], [32, 43, 25], "Wind load")


def _wind_pressure(c: _Content) -> float:
    from osd.loads.lateral import velocity_pressure

    w = c.settings.wind
    base = next((x.elevation for x in c.building.stories if x.name == w.bottom), c.building.base)
    top = max(f.z for f in c.a.engine.floors) if c.a.engine.floors else max(x.elevation for x in c.building.stories)
    return float(velocity_pressure(w, top - base)) * 1000


def _combinations(r: Report, c: _Content) -> None:
    from osd.design.members import combinations, strength_combinations

    r.heading(2, "A5  Load combinations")
    names = strength_combinations(combinations(c.a, c.options), c.options.seismic)
    found: dict[tuple, int] = defaultdict(int)
    for name in names:
        found_number = re.match(r"(\D+\d+)\s+(.*)", name)
        number, words = found_number.groups() if found_number else (name, "")
        words = re.sub(r"\b(EQ|RSA)\d+", r"\1", words)
        found[number, re.sub(r"[+-] (\d\.\d+ W[XY])\b", "\u00b1 \\1", words)] += 1
    q = c.settings.seismic
    r.table(["No.", "Combination", "Number"], [[k[0], k[1], str(n)] for k, n in found.items()], [14, 70, 16],
            "Strength combinations (NSCP 203.3)", right=(2,),
            note=("EQ and RSA: static and spectrum earthquake, full in one direction with 30 % of the other, both signs and both accidental "
                  "eccentricities. " if q else "") + "f is the live load factor of NSCP 203.3.1."
                 + (f" Ev = 0.5 Ca I D = {0.5 * q.ca * q.importance:.2f} D and rho = {c.options.rho:.2f} (NSCP 208.6.1)." if q else ""))


# ---- Part B ----
def _model(r: Report, c: _Content) -> None:
    a, s = c.a, c.settings
    r.heading(1, PART["B"], new_page=True)
    r.heading(2, "B1  Assumptions")
    b = c.building
    lines = [f"Beams and columns are elastic frame elements with shear deformation ({len(b.frames)} members)"
             + ("; moments of inertia as in the drift table of Part C." if c.drift is not None else "."),
             f"P-delta is {'included in the analysis' if s.pdelta else 'not included'}.",
             ]
    if b.slabs:
        lines[1:1] = ["Slabs are membranes: their load goes to the beams and walls by tributary area. They give no bending stiffness.",
                      "Each floor with a slab is a rigid diaphragm."]
    if s.seismic:
        lines.append("The spectrum is that of NSCP Figure 208-3 (208.5.3.2) with 5 % damping; modes are combined by CQC.")
    if b.walls:
        lines.insert(1, f"Walls are shell elements ({len(b.walls)} panels).")
    if s.modes is not None and a.modes is not None:
        lines.append(f"{len(a.modes.periods)} modes were used.")
    for line in [*lines, *(c.project.get("assumptions") or ())]:
        r.bullet(str(line))
    for warning in list(dict.fromkeys(getattr(a.loads, "warnings", ()) or ()))[:12]:
        r.bullet(f"**From the load assembly:** {warning}")
    r.heading(2, "B2  Equilibrium")
    t = facts.equilibrium(a)
    worst = float(t["Difference"].max()) if len(t) else 0.0
    largest = float(t[["Load X", "Load Y", "Load Z"]].abs().max().max()) if len(t) else 1.0
    good = worst <= 1e-3 * max(largest, 1.0)
    r.text(f"The support reactions of every static case were summed and compared with the applied load. The largest difference is "
           f"{worst:.2g} kN" + ("." if good else ": **this is too large, the model has to be checked**."))
    if len(t):
        case = t["Case"].str.replace(r" step \d+$", "", regex=True)
        steps = case.value_counts(sort=False)
        load = t[["Load X", "Load Y", "Load Z"]].abs().sum(axis=1)
        t = t.loc[sorted(load.groupby(case).idxmax())]                        # of a case with steps, the largest
        shown = t.assign(Difference=[f"{v:.1e}" for v in t["Difference"]])
        r.table(list(t.columns), _cells(shown, 1), [22, 11, 11, 13, 13, 13, 13, 12], "Applied load and reactions (kN)", right=tuple(range(1, 8)),
                note="Of a case with several steps the step with the largest load is shown; the workbook has all." if steps.max() > 1 else "")
    t = facts.slab_load_check(a)
    if len(t):
        r.table(list(t.columns), _cells(t, {"Difference (%)": 3}), [30, 23, 27, 20], "Slab load by hand against what the beams and walls receive",
                right=(1, 2, 3))


# ---- Part C ----
def _seismic(r: Report, c: _Content) -> None:
    a, s, q = c.a, c.settings, c.settings.seismic
    r.heading(1, PART["C"], new_page=True)
    if a.modes is None:
        r.text("No modal analysis was made.")
        return
    r.heading(2, "C1  Periods and mass participation")
    t = facts.modes(a)
    r.table(list(t.columns), _cells(t, {"T (s)": 3, **{x: 1 for x in t.columns[2:]}}), [10, 18, 18, 18, 18, 18], "Modes", right=tuple(range(6)))
    low = min(t["Sum UX (%)"].iloc[-1], t["Sum UY (%)"].iloc[-1])
    if q:
        r.text(f"At least 90 % of the mass has to take part in each direction (NSCP 208.5.3.5.2): {low:.1f} %, "
               + ("**OK**." if low >= 90 else "**NOT OK: more modes are needed**."))
    else:
        r.text(f"{low:.1f} % of the mass takes part in the weaker direction. The model has no earthquake load: nothing is designed with these modes.")
    if q:
        r.heading(2, "C2  Static base shear")
        r.text("V = Cv I W / (R T), not over 2.5 Ca I W / R and not under 0.11 Ca I W or, in Zone 4, 0.8 Z Nv I W / R (NSCP 208.5.2.1). "
               "For strength T is limited to 1.3 TA in Zone 4 and 1.4 TA elsewhere (NSCP 208.5.2.2); for drift the computed T is used (NSCP 208.6.5.2).")
        t = facts.seismic(a)
        r.table(list(t.columns), _cells(t, {"TA (s)": 3, "T used (s)": 3, "V / W": 4, "W (kN)": 1, "V (kN)": 1}),
                [15, 9, 13, 11, 13, 12, 14, 13], "Static base shear", right=tuple(range(3, 8)))
        _hand_base_shear(r, c)
        t = facts.spectra(a)
        if len(t):
            r.heading(2, "C3  Response spectrum")
            r.text(f"The spectrum results are scaled to {100 * s.spectrum_ratio:.0f} % of the static base shear (NSCP 208.5.3.5.4). "
                   "The base shear counts all the mass of the model.")
            r.table(list(t.columns), _cells(t, {"V / static V": 3, **{x: 1 for x in t.columns[3:7]}}), [11, 8, 13, 15, 14, 14, 13, 12],
                    "Scaling of the spectrum", right=tuple(range(3, 8)))
    t = facts.story_shears(a)
    if len(t):
        r.heading(2, "C4  Story shears")
        r.table(list(t.columns), _cells(t, 1), [16, 14, 14, 14, 14, 14, 14], "Story shears (kN)", right=tuple(range(1, 7)),
                note="Shear in the direction of the load. The spectrum shears leave out the mass below the lowest diaphragm, which is in the base shear.")
    t = facts.wind(a)
    if len(t):
        r.text("The wind base shear is compared with the least wind load of NSCP 207B.4.7, 0.77 kPa on the projected wall area "
               "(0.38 kPa on a sloping roof is not in it).", after=3, keep=True)
        r.table(list(t.columns), _cells(t, 1), [10, 24, 23, 26, 17], "Wind base shear against the least load", right=(2, 3))
    if c.drift is not None:
        r.heading(2, "C5  Story drift")
        t = facts.drift_levels(c.drift)
        r.table(list(t.columns), _cells(t, {"DM/h": 4, "Limit": 3, "Wind D/h": 5, "Wind limit": 5}), [19, 27, 9, 9, 8, 10, 10, 8],
                "Largest drift at each stiffness level (NSCP 208.6.4, 208.6.5)", right=(2, 4, 5, 6),
                note="DM = 0.7 R DS. The full table by story is in the results workbook.")
        for line in c.drift.notes:
            r.bullet(str(line))
    if c.irregularity is not None:
        _irregularity(r, c)


def _hand_base_shear(r: Report, c: _Content) -> None:
    q = c.settings.seismic
    name, f = next(((n, f) for n, f in c.a.statics.items() if c.settings.seismic_cases[n][2]), (None, None))
    if f is None:
        return
    w = f.weight / 1e3
    terms = [q.cv * q.importance * w / (q.r * f.period), 2.5 * q.ca * q.importance * w / q.r, 0.11 * q.ca * q.importance * w]
    v = max(min(terms[0], terms[1]), terms[2])
    text = (f"Check of {name}: Cv I W / (R T) = {q.cv:.3f} x {q.importance:.2f} x {w:,.1f} / ({q.r:.1f} x {f.period:.4f}) = {terms[0]:,.1f} kN; "
            f"2.5 Ca I W / R = {terms[1]:,.1f} kN; 0.11 Ca I W = {terms[2]:,.1f} kN")
    if q.zone_factor >= 0.4 - 1e-9:
        terms.append(0.8 * q.zone_factor * q.nv * q.importance * w / q.r)
        v = max(v, terms[3])
        text += f"; 0.8 Z Nv I W / R = {terms[3]:,.1f} kN"
    r.text(f"{text}. **V = {v:,.1f} kN**, program {f.base_shear / 1e3:,.1f} kN.")


def _irregularity(r: Report, c: _Content) -> None:
    i = c.irregularity
    r.heading(2, "C6  Irregularity and stability")
    word = {"OK": "OK", "WARN": "IRREGULAR", "INFO": "To judge"}
    r.table(["Type", "Result", "", "Clause"],
            [[f"{'Vertical' if x.group.startswith('V') else 'Plan' if x.group.startswith('Pl') else ''} {x.name}".strip(), x.verdict.removeprefix("IRREGULAR: "),
              word.get(x.status, x.status), re.sub(r"\s*\(UBC.*?\)", "", x.ref)] for x in i.report.items], [30, 35, 12, 23],
            "Irregularities (NSCP Tables 208-9, 208-10) and P-delta (NSCP 208.6.3)")
    r.text("What follows from it:", after=2, keep=True)
    for line in [*i.consequences, *i.report.notes]:
        r.bullet(line)
    top = max(i.ax.values(), default=1.0) if i.ax else 1.0
    applied = c.settings.amplify
    r.bullet(f"Torsion amplification Ax: largest {top:.2f}" + (", applied to the accidental torsion" if applied else "")
             + " (NSCP 208.5.1.4, Eq. 208-7).")
    if c.rho:
        r.table(["Dir.", "r max", "Story", "Element", "Area (m2)", "rho"],
                [[d, _n(float(x.r_max), 3), x.story, x.element, _n(float(x.area), 1), _n(float(x.rho), 2)] for d, x in c.rho.items()],
                [8, 12, 12, 40, 14, 14], "Redundancy factor (NSCP 208.6.1)", right=(1, 4, 5))


# ---- Part D ----
def _members(r: Report, c: _Content) -> None:
    r.heading(1, PART["D"], new_page=True)
    if c.design is None:
        r.text("Members were not designed in this run.")
        return
    concrete = any(len(t) for t in (c.beams, c.columns, c.walls))
    r.text(("Beams, columns and joints of concrete were designed from the OpenSees forces by the concrete modules of the structural design "
            "toolkit. " + ("Seismic detailing is that of special moment frames, NSCP Section 418 (ACI Chapter 18). " if c.options.smrf else "")
            if concrete else "")
           + "D/C is demand over design strength.")
    status = []
    for name, t, ratios in (("Beams", c.beams, ("Flexure D/C", "Shear D/C")), ("Columns", c.columns, ("P-M D/C", "Shear D/C")),
                            ("Joints", c.joints, ("Joint shear D/C",)), ("Steel members", c.steel, ("Strength D/C", "Shear D/C")), ("Walls, by leg", c.walls, ("P-M ratio",)),
                            ("Slab panels", c.slabs, ())):
        if len(t):
            ok = t["Own checks pass"] if "Own checks pass" in t else t["Passes"] if "Passes" in t else t["Result"] == "PASS"
            bad = int((~ok.astype(bool)).sum())
            status.append([name, str(len(t)), str(len(t) - bad), str(bad),
                           "; ".join(f"{x.replace(' D/C', '')} {_n(t[x].max(), 2)}" for x in ratios) or "-", "FAIL" if bad else "PASS"])
    r.table(["Members", "Number", "Pass", "Fail", "Largest D/C", "Result"], status, [16, 12, 12, 12, 34, 14], "Results of the member design",
            right=(1, 2, 3), note="A joint that fails is counted under the joints, not under its columns.")
    if c.failing:
        bad = [t for t in c.failing if not t.what.startswith("Drift")]
        if bad:
            _attention_table(r, bad, "Members and joints that fail")
    if len(c.beams):
        r.heading(2, "D1  Beams")
        r.text("Governing beam of each section and type.", after=3, keep=True)
        t = _worst(c.beams, ["Section", "Type"], ["Flexure D/C", "Shear D/C", "Deflection ratio"])
        t = t[["Beam", "Story", "Section", "Type", "Top bars", "Bottom bars", "Stirrups at ends / mid (mm)", "Flexure D/C", "Shear D/C",
               "Deflection ratio"]].rename(columns={"Stirrups at ends / mid (mm)": "Stirrups (mm)", "Deflection ratio": "Defl."})
        r.table(list(t.columns), _cells(t), [11, 7, 19, 8, 8, 8, 17, 8, 7, 7], "Governing beams", right=(7, 8, 9),
                note="Bars: largest number at any section of the span. Stirrup spacing: within 2h of the supports / elsewhere.")
        _hand_beam(r, c)
    if len(c.columns):
        r.heading(2, "D2  Columns")
        r.text("Governing column of each section and story.", after=3, keep=True)
        t = _worst(c.columns, ["Section", "Story"], ["P-M D/C", "Shear D/C"])
        t["Ties"] = [re.sub(r"\s*Rectilinear hoops and crossties", "", str(x)) for x in t["Ties"]]
        t = t[["Column", "Story", "Section", "Bars", "Steel (%)", "Ties", "P-M D/C", "Shear D/C", "Own checks pass"]].rename(
            columns={"Own checks pass": "Result"})
        r.table(list(t.columns), _cells(t, {"Bars": 0}), [11, 7, 19, 7, 8, 25, 8, 8, 7], "Governing columns", right=(3, 4, 6, 7))
        _hand_column(r, c)
    if len(c.joints):
        r.heading(2, "D3  Beam-column joints")
        t = c.joints.sort_values(["Passes", "Joint shear D/C"], ascending=[True, False]).head(15)
        t = t[["Place", "Beams", "Joint shear D/C", "Column / beam strength", "Required", "Passes", "Status"]].assign(
            Status=["" if x == "OK" else x.replace(facts.SPLIT, "; ") for x in t["Status"]]).rename(columns={"Passes": "Result", "Status": "What fails"})
        r.table(list(t.columns), _cells(t), [14, 17, 9, 11, 9, 7, 33], "Joints, failing and most stressed first", right=(2, 3, 4),
                note=f"{len(c.joints)} joints were checked; the workbook has all." if len(c.joints) > len(t) else "")
        _hand_joint(r, c)
    if len(c.walls):
        r.heading(2, "D4  Walls")
        t = _worst(c.walls, ["Wall", "Story", "Leg"], ["P-M ratio"])
        t = t.sort_index()[["Wall", "Leg", "Story", "Kind", "Length (mm)", "Thickness (mm)", "Vertical bars", "Horizontal bars",
                            "P-M ratio", "Boundary elements", "Result"]]
        r.table(list(t.columns), _cells(t, {"Length (mm)": 0, "Thickness (mm)": 0}), [6, 6, 6, 8, 8, 9, 13, 13, 7, 17, 7],
                "Wall design", right=(4, 5, 8), note="Special walls follow NSCP 418.10, ordinary walls NSCP 411.")
    if len(c.slabs):
        r.heading(2, "D5  Slabs")
        t = c.slabs.assign(_=1).groupby(["Mark", "Story", "Kind", "h (mm)", "Result"], sort=False).agg(
            {"_": "sum", "Short clear span (m)": "max", "h min (mm)": "max", "wu (kPa)": "max"}).reset_index()
        t = t[["Mark", "Story", "Kind", "_", "Short clear span (m)", "h (mm)", "h min (mm)", "wu (kPa)", "Result"]].rename(
            columns={"_": "Panels"})
        r.table(list(t.columns), _cells(t, {"h (mm)": 0, "h min (mm)": 0, "Panels": 0}), [8, 9, 16, 9, 14, 9, 11, 12, 12],
                "Slab panels by mark", right=(3, 4, 5, 6, 7), note="The workbook gives every panel, with its moments and bars.")
    if len(c.steel):
        _steel(r, c)
    if c.loop is not None:
        _loop(r, c.loop, 7 if len(c.steel) else 6)
    if c.calc_files:
        r.text("The full calculations of the governing members are in the companion files: " + ", ".join(p.name for p in c.calc_files) + ".")


def _steel(r: Report, c: _Content) -> None:
    from osd.steel.sheet import member_tables

    o = c.design.steel.options
    r.heading(2, "D6  Steel members")
    r.text("NSCP Chapter 5 (AISC 360-10), LRFD, with the forces of each combination taken together. "
           + ("The slab is taken to hold the top flange of the beams under it. " if o.slab_braces_beams else
              "The slab is not counted as a brace: a beam is held where other members meet it. ")
           + f"Deflection limits L/{o.live_limit:g} under live load and L/{o.total_limit:g} in total: NSCP 512.3 leaves them to the engineer. "
           "Connections are not designed: the workbook gives the forces at both ends of every member.")
    _steel_frames(r, c.design.steel)
    r.text("Governing member of each shape.", after=3, keep=True)
    t = _worst(c.steel, ["Kind", "Shape", "Steel"], ["Strength D/C", "Shear D/C", "Deflection ratio", "Seismic ratio"])
    t = t[["Member", "Kind", "Story", "Shape", "Steel", "Pu (kN)", "Mu3 (kN-m)", "Mu2 (kN-m)", "Strength D/C", "Shear D/C",
           "Deflection ratio", "Seismic ratio", "Passes"]].rename(columns={"Deflection ratio": "Defl.", "Seismic ratio": "Seismic",
                                                                          "Passes": "Result"})
    r.table(list(t.columns), _cells(t, {"Pu (kN)": 0, "Mu3 (kN-m)": 0, "Mu2 (kN-m)": 0}), [11, 9, 6, 14, 7, 7, 7, 7, 10, 7, 6, 9, 7], "Governing steel members", right=(5, 6, 7, 8, 9, 10, 11))
    top = c.steel.sort_values("Strength D/C", ascending=False).iloc[0]["Member"]
    r.text(f"Calculation of {top}, the most stressed one.", after=3, keep=True)
    for table in member_tables(c.design.steel, top, c.building):
        wide = [100] if len(table.header) == 1 else [38, 62] if len(table.header) == 2 else [34, *[66 / (len(table.header) - 1)] * (len(table.header) - 1)]
        r.table(table.header, [[str(v) for v in row] for row in table.rows], wide, f"{top}: {table.title}", note=table.note)


def _steel_frames(r: Report, s) -> None:
    """The system, the stability and the joints of the steel frames that carry the earthquake."""
    from osd.steel.seismic import NAMES

    if s.stability is not None:
        q = s.stability
        r.text(f"Stability (NSCP 503): the second-order drift is at most {q.ratio:.2f} times the first-order one. " + (
            "The forces of the steel members come from a direct analysis with 0.8 EI and 0.8 EA and notional loads of 0.003 of the gravity "
            "load (NSCP A-7)." if q.method == "direct" else
            "The members are checked with their full stiffness, K = 1.0, and notional loads of 0.002 of the gravity load in the "
            "combinations of gravity alone (NSCP 503.2.2.1)."))
    for note in s.notes:
        r.text(note[0].upper() + note[1:] + ".")
    if not any(s.frames):
        return
    r.text("Steel frames for the earthquake: " + " and ".join(NAMES[k] for k in s.frames if k) + f", overstrength factor {s.omega0:g}. They "
           "follow NSCP Chapter 5, Part 2A (AISC 341-05): grade of steel, width-thickness, bracing, slenderness of braces, columns and beams "
           "with overstrength, strong column and weak beam. Collectors, column splices and the connections themselves are not covered.")
    def table(t, keys, title, wide, right, rename=None):
        t = t[keys].astype(object).where(t[keys].notna(), "-").rename(columns=rename or {})
        r.table(list(t.columns), [[str(v) for v in row] for row in t.to_numpy()], wide, title, right=right)
    if s.joints is not None and len(s.joints):
        t = s.joints.sort_values("Column / beam", kind="stable").groupby(["Section", "Beams along", "Column status"], sort=False).head(1)
        table(t, ["Column", "Story", "Section", "Beams along", "Sum Mpc (kN-m)", "Sum Mpb (kN-m)", "Column / beam", "Column status", "Panel ratio",
                  "Doubler plates (mm, total)", "Continuity plates"], "Governing moment connections of each column section",
              [10, 7, 14, 7, 9, 9, 8, 10, 7, 9, 10], (4, 5, 6, 8, 9), {"Beams along": "Along", "Doubler plates (mm, total)": "Doubler (mm)",
                                                                       "Continuity plates": "Continuity plates"})
    if s.lines is not None and len(s.lines):
        table(s.lines, ["Story", "Direction", "Braces", "Horizontal force (kN)", "In tension (%)", "In tension, other way (%)", "Status"],
              "Lines of bracing under the static seismic load (NSCP 526.2.3)", [8, 9, 34, 14, 11, 12, 12], (3, 4, 5))


def _worst(t: pd.DataFrame, by: list[str], ratios: list[str]) -> pd.DataFrame:
    """The row of each group with the largest ratio; failing groups first."""
    top = t[ratios].max(axis=1).fillna(-1.0)
    rows = t.assign(_top=top).sort_values("_top", ascending=False, kind="stable").groupby(by, sort=False).head(1)
    return rows.drop(columns="_top")


def _checks(r: Report, caption: str, rows: list[list[str]]) -> None:
    r.table(["Step", "By hand", "Program", "Clause"], rows, [20, 46, 12, 22], caption, right=(2,))


def _hand_beam(r: Report, c: _Content) -> None:
    from design.concrete.beams.calculations import _beam_calc_member

    name = c.beams.loc[c.beams["Flexure D/C"].idxmax(), "Beam"]
    rows = c.design.beams[c.design.beams["UniqueName"].astype(str) == name]
    top, bottom = (rows[rows["Face"] == f].iloc[0] for f in ("TOP", "BOTTOM"))
    tables = {t.title: t.rows for t in _beam_calc_member(top, bottom, c.options.smrf).tables}
    x = max(tables["Flexure"], key=lambda q: facts._known(facts.number(q[11])))
    mu, steel, d = (float(str(x[k]).replace(",", "")) for k in (2, 4, 5))
    fc, fy, b = facts.number(top["f'c"]), facts.number(top["fy"]), facts.number(top["Width"])
    depth = steel * fy / (0.85 * fc * b)
    mn = steel * fy * (d - depth / 2) / 1e6
    y = max(tables["Shear and torsion"], key=lambda q: facts._known(facts.number(q[11])))
    vu, vc, vs, ds = (float(str(y[k]).replace(",", "")) for k in (3, 6, 9, 5))
    legs, spacing, tie = float(y[7]), float(y[8]), facts.number(top["ds"])
    fyt, area = facts.number(top["fyw"]), math.pi * tie ** 2 / 4
    hand = legs * area * fyt * ds / spacing / 1e3
    _checks(r, f"Beam {name} by hand: {str(x[0]).lower()}, {str(x[1]).lower()} bars", [
        ["Depth of the block", f"a = As fy / (0.85 f'c b) = {steel:,.0f} x {fy:.1f} / (0.85 x {fc:.2f} x {b:.0f}) = {depth:.1f} mm", "", "NSCP 422.2.2 (ACI 22.2.2)"],
        ["Moment strength", f"Mn = As fy (d - a/2) = {mn:.1f} kN-m, compression steel left out", str(x[9]), "NSCP 422.2.2 (ACI 22.2.2)"],
        ["Moment ratio", f"Mu / phi Mn = {mu:.1f} / (0.90 x {mn:.1f}) = {mu / (0.9 * mn):.2f}", str(x[11]), "NSCP Table 421.2.1 (ACI Table 21.2.1)"],
        ["Shear steel", f"Vs = Av fyt d / s = {legs:.0f} x {area:.1f} x {fyt:.0f} x {ds:.0f} / {spacing:.0f} = {hand:.1f} kN", _n(vs), "NSCP 422.5.10.5.3 (ACI 22.5.10.5.3)"],
        ["Shear ratio", f"Vu / phi Vn = {vu:.1f} / (0.75 x ({vc:.1f} + {hand:.1f})) = {vu / (0.75 * (vc + hand)):.2f}", str(y[11]),
         "NSCP 418.6.5 (ACI 18.6.5)" if c.options.smrf else "NSCP 422.5.1 (ACI 22.5.1)"]])


def _hand_column(r: Report, c: _Content) -> None:
    """Capacity shear of the governing square column. sdt's row holds the worst of both directions, which
    belong together only in a square section."""
    t = c.design.columns
    k = {n: facts.numbers(t[n]) for n in ("Width_mm", "Depth_mm", "Shear_Utilization", "Design_Vu_kN", "phi_Vn_kN", "Vc_kN",
                                          "Mpr_Bottom_kNm", "Mpr_Top_kNm", "Ve_Clear_Height_mm", "Probable_Ve_kN", "Cover_mm", "Tie_Bar_mm",
                                          "fyt_MPa", "f'c_MPa", "Transverse_Spacing_mm", "Transverse_Legs_X", "Transverse_Legs_Y")}
    k = pd.DataFrame(k)
    fits = k[(k["Width_mm"] == k["Depth_mm"]) & ((k["Design_Vu_kN"] / k["phi_Vn_kN"] - k["Shear_Utilization"]).abs() < 0.01)]
    if fits.empty:
        return
    at = fits["Shear_Utilization"].idxmax()
    q, name = k.loc[at], t.loc[at, "UniqueName"]
    d = q["Depth_mm"] - q["Cover_mm"] - q["Tie_Bar_mm"] - c.options.column_bars["dmain"] / 2
    area = math.pi * q["Tie_Bar_mm"] ** 2 / 4
    legs = min(q["Transverse_Legs_X"], q["Transverse_Legs_Y"])
    vs = legs * area * q["fyt_MPa"] * d / q["Transverse_Spacing_mm"] / 1e3
    most = 0.66 * math.sqrt(q["f'c_MPa"]) * q["Width_mm"] * d / 1e3
    vn = q["Vc_kN"] + min(vs, most)
    rows = []
    if q["Probable_Ve_kN"] == q["Probable_Ve_kN"] and q["Probable_Ve_kN"] > 0:
        ve = (q["Mpr_Bottom_kNm"] + q["Mpr_Top_kNm"]) / q["Ve_Clear_Height_mm"] * 1e3
        rows.append(["Shear from the moments", f"Ve = (Mpr bottom + Mpr top) / lu = ({q['Mpr_Bottom_kNm']:.1f} + {q['Mpr_Top_kNm']:.1f}) / "
                     f"{q['Ve_Clear_Height_mm'] / 1e3:.2f} = {ve:,.1f} kN", _n(q["Probable_Ve_kN"]), "NSCP 418.7.6 (ACI 18.7.6)"])
    rows += [["Tie steel", f"Vs = {legs:.0f} x {area:.1f} x {q['fyt_MPa']:.0f} x {d:.1f} / {q['Transverse_Spacing_mm']:.0f} = {vs:,.1f} kN, "
              f"not over 0.66 sqrt(f'c) b d = {most:,.1f} kN", "", "NSCP 422.5.10.5.3, 422.5.1.2 (ACI 22.5.10.5.3, 22.5.1.2)"],
             ["Shear strength", f"phi Vn = 0.75 x ({q['Vc_kN']:.1f} + {min(vs, most):,.1f}) = {0.75 * vn:,.1f} kN", _n(q["phi_Vn_kN"]),
              "NSCP Table 421.2.1 (ACI Table 21.2.1)"],
             ["Shear ratio", f"{q['Design_Vu_kN']:,.1f} / {0.75 * vn:,.1f} = {q['Design_Vu_kN'] / (0.75 * vn):.2f}", _n(q["Shear_Utilization"], 2), ""]]
    _checks(r, f"Column {name} by hand: shear, {q['Width_mm']:.0f} mm square", rows)


def _hand_joint(r: Report, c: _Content) -> None:
    j = c.design.joints
    shear = facts.numbers(j["Joint_Shear_Utilization"])
    if not shear.notna().any():
        return
    q = j.loc[shear.idxmax()]
    v = {k: facts.number(q[k]) for k in ("Beam_Tension_Force_kN", "Capacity_Based_Column_Shear_kN", "Joint_Shear_Demand_kN", "Joint_Area_mm2",
                                         "Nominal_Joint_Shear_Coefficient", "phi_Vn_kN", "Joint_Shear_Utilization")}
    lower, sized_by = str(q["Columns_At_Joint"]).split(", ")[-1], str(q["Joint_Sized_By"])    # the column with the least strength
    rows_c = c.design.columns[c.design.columns["UniqueName"].astype(str) == sized_by] if len(_raw(c, "columns")) else pd.DataFrame()
    if rows_c.empty or any(x != x for x in v.values()):
        return
    fc = facts.number(rows_c["f'c_MPa"].iloc[0])
    vj = v["Beam_Tension_Force_kN"] - v["Capacity_Based_Column_Shear_kN"]
    vn = 0.85 * v["Nominal_Joint_Shear_Coefficient"] * math.sqrt(fc) * v["Joint_Area_mm2"] / 1e3
    _checks(r, f"Joint at the top of {lower} by hand", [
        ["Joint shear", f"Vj = T - Vcol = {v['Beam_Tension_Force_kN']:,.1f} - {v['Capacity_Based_Column_Shear_kN']:,.1f} = {vj:,.1f} kN",
         _n(v["Joint_Shear_Demand_kN"]), "NSCP 418.8.2 (ACI 18.8.2)"],
        ["Strength", f"phi Vn = 0.85 x {v['Nominal_Joint_Shear_Coefficient']:.1f} x sqrt({fc:.2f}) x {v['Joint_Area_mm2']:,.0f} = {vn:,.1f} kN"
         + (f", with the size of {sized_by}" if sized_by != lower else ""), _n(v["phi_Vn_kN"]), "NSCP 418.8.4, 421.2.4.3 (ACI 18.8.4, 21.2.4.3)"],
        ["Ratio", f"{vj:,.1f} / {vn:,.1f} = {vj / vn:.2f}", _n(v["Joint_Shear_Utilization"], 2), ""]])


def _loop(r: Report, loop, number: int = 6) -> None:
    get = loop.get if isinstance(loop, dict) else lambda k, d=None: getattr(loop, k, d)
    changes, failing = get("changes") or [], get("failing") or {}
    r.heading(2, f"D{number}  Sizes changed by the design loop")
    r.text(f"The loop ended as **{get('status')}** after {get('iterations')} iterations, with {_count(len(changes), 'change')} of size"
           + (f" and {_count(len(failing), 'member')} still failing." if failing else ".")
           + " The analysis and design in this report are those of the sizes they were run with.")
    first, last = {}, {}
    why = defaultdict(list)
    for ch in changes:
        first.setdefault(ch.member, ch.old)
        last[ch.member] = ch.new
        if ch.reason not in why[ch.member]:
            why[ch.member].append(ch.reason)
    groups = defaultdict(list)
    for m in first:
        if first[m] != last[m]:
            groups[first[m], last[m], why[m][-1]].append(m)
    if groups:
        r.table(["From", "To", "Members", "Last reason"], [[a, b, _short(", ".join(sorted(m)), 10), w] for (a, b, w), m in groups.items()],
                [22, 22, 32, 24], "Section changes")


# ---- Parts E to G ----
def _foundations(r: Report, c: _Content) -> None:
    r.heading(1, PART["E"], new_page=True)
    r.text("Foundations are not designed in this report. The reactions below are for their design; the results workbook has every case and component.")
    t = facts.reactions(c.a)
    if t.empty:
        return
    gravity = [n for n in c.building.patterns if n in set(t["Case"])]
    at = ["X (mm)", "Y (mm)", "Z (mm)"]
    wide = t[t["Case"].isin(gravity)].pivot_table(index=at, columns="Case", values="FZ", aggfunc="sum")[gravity]
    lateral = [n for n in c.a.statics if n in set(t["Case"])]
    if lateral:
        wide["E, largest \u00b1"] = t[t["Case"].isin(lateral)].assign(FZ=lambda q: q["FZ"].abs()).groupby(at)["FZ"].max()
    wide = wide.reset_index().fillna(0.0)
    r.table(list(wide.columns), _cells(wide, {n: 0 if n in at else 1 for n in wide.columns}), [11] * 3 + [67 / (len(wide.columns) - 3)] * (len(wide.columns) - 3),
            "Vertical reactions by load, unfactored (kN, upward positive)", right=tuple(range(len(wide.columns))))


def _quantities(r: Report, c: _Content) -> None:
    r.heading(1, PART["F"])
    t = facts.sizes(c.building)
    if len(t):
        r.table(list(t.columns), _cells(t, {"f'c (MPa)": 1, "Concrete (m3)": 1}), [12, 28, 18, 14, 12, 16], "Sections in use and concrete",
                right=(3, 4, 5), note=f"Total {t['Concrete (m3)'].sum():,.1f} m3. Gross volumes, joint to joint: beams and slabs overlap, so this is not a bill of quantities.")
    t = facts.steel_sizes(c.building)
    if len(t):
        r.table(list(t.columns), _cells(t, {"kg/m": 1, "Length (m)": 1, "Weight (t)": 2}), [12, 22, 14, 12, 12, 14, 14], "Steel sections in use",
                right=(3, 4, 5, 6), note=f"Total {t['Weight (t)'].sum():,.2f} t, joint to joint, without connections.")


def _open_items(r: Report, c: _Content) -> None:
    r.heading(1, PART["G"], new_page=True)
    r.heading(2, "G1  Checks that fail and items on hold")
    held = c.failing + c.of("HOLD")
    if held:
        _attention_table(r, held, "To resolve before the design is issued")
        r.text("Each closes when the member or value is changed or confirmed and the analysis, design and this report are run again.")
    else:
        r.text("None.")
    r.heading(2, "G2  Irregularities and matters for the engineer")
    rows = [[{"JUDGE": "To judge"}.get(t.status, t.status), t.what, t.detail] for t in c.of("IRREGULAR") + c.of("JUDGE")]
    if rows:
        r.table(["Status", "Item", "Finding"], rows, [13, 30, 57], "Irregularities found and types left to judge")
    else:
        r.text("None.")
    r.heading(2, "G3  Project data to confirm")
    asked = [f"[[{x}]]: not given" for x in c.missing] + [f"[[{x}]]" for x in c.project.get("to_confirm") or ()]
    for line in asked:
        r.bullet(line)
    if not asked:
        r.text("None.")


# ---- PDF ----
def to_pdf(docx: Path, pdf: Path | None = None, seconds: int = 180) -> Path:
    """Export with a Word of its own, hidden, with the contents and fields brought up to date; the .docx
    is saved with them. A Word that is already open is never used or closed."""
    import threading

    import comtypes
    import comtypes.client

    docx = Path(docx).resolve()
    pdf = Path(pdf).resolve() if pdf else docx.with_suffix(".pdf")
    comtypes.CoInitialize()
    before = _word_processes()
    app = comtypes.client.CreateObject("Word.Application", dynamic=True)
    mine = _word_processes() - before
    if len(mine) != 1 or app.Documents.Count:
        raise RuntimeError("Could not start a Word of its own; close Word and try again, or export the PDF from Word.")
    pid = mine.pop()
    watch = threading.Timer(seconds, lambda: os.kill(pid, 9))
    watch.start()
    try:
        app.Visible, app.DisplayAlerts = False, 0
        document = app.Documents.Open(str(docx), False, False, False)
        document.Repaginate()
        for k in range(1, document.TablesOfContents.Count + 1):
            document.TablesOfContents(k).Update()
        document.Fields.Update()
        document.Save()
        document.ExportAsFixedFormat(str(pdf), 17)
        document.Close(0)
    finally:
        try:
            app.Quit(0)
        except Exception:                                   # noqa: BLE001 - killed by the timer
            pass
        watch.cancel()
        comtypes.CoUninitialize()
    return pdf


def _word_processes() -> set[int]:
    import csv
    import subprocess

    text = subprocess.run(["tasklist", "/FI", "IMAGENAME eq WINWORD.EXE", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                          check=False).stdout
    return {int(row[1]) for row in csv.reader(text.splitlines()) if len(row) > 1 and row[1].isdigit()}
