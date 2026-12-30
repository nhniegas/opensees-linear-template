"""Calculation sheets of the members (PDF), by sdt's own LaTeX reports.

Beams and columns are sdt's sheets as they are; the joints use the same page style. Walls and
slabs go through ``wall_pdf`` and ``slab_pdf`` when their sdt designs are given. MiKTeX is told
never to install a package, so it cannot open a window: a missing package is an error here.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.report import facts

INSTALLER_OFF = "--disable-installer"


class LatexError(RuntimeError):
    pass


@contextmanager
def quiet_latex():
    """sdt lets MiKTeX fetch a package a sheet cannot do without; here that is refused first."""
    from utilities import latex_help as lh

    if lh.latex_path() is None:
        raise LatexError("pdflatex is not installed. " + lh.INSTALL_HINT)
    missing = set(lh.missing_packages() or ()) - set(lh.OPTIONAL_PACKAGES)
    if missing:
        raise LatexError(f"LaTeX packages missing: {', '.join(sorted(missing))}. Run `osd doctor`.")
    before = lh.compiler_args
    lh.compiler_args = lambda: [INSTALLER_OFF] if lh.is_miktex() else []
    try:
        yield
    finally:
        lh.compiler_args = before


# ---- which members ----
def governing(design, seismic: bool = True, per: int = 1) -> dict[str, list[str]]:
    """The members with the largest ratio of every section: ``per`` girders and gravity beams,
    columns, and the worst joints. A failing member comes before a passing one."""
    beams, columns, joints = facts.beams(design, seismic), facts.columns(design), facts.joints(design)

    def pick(table: pd.DataFrame, name: str, keys: list[str], ratios: list[str]) -> list[str]:
        if not len(table):
            return []
        t = table.assign(_worst=table[ratios].max(axis=1).fillna(0.0), _bad=~table["Passes"].astype(bool))
        t = t.sort_values(["_bad", "_worst"], ascending=False, kind="stable")
        return t.groupby(keys, sort=False).head(per)[name].astype(str).tolist() if keys else t.head(per)[name].tolist()

    return {"beams": pick(beams, "Beam", ["Type", "Section"], ["Flexure D/C", "Shear D/C"]),
            "columns": pick(columns, "Column", ["Section"], ["P-M D/C", "Shear D/C"]),
            "joints": pick(joints, "Joint", ["Status"], ["Joint shear D/C"]),
            "steel": pick(facts.steel(design), "Member", ["Kind", "Shape"], ["Strength D/C", "Shear D/C", "Deflection ratio"])}


# ---- the sheets ----
def beam_pdf(design, names: list[str], out: Path, seismic: bool = True, gravity_combo: str = "") -> Path:
    from design.concrete.beams.calculations import build_beam_calc_report

    rows = design.beams[design.beams["UniqueName"].astype(str).isin(set(names))]
    return _written(out, lambda path: build_beam_calc_report(rows, path, seismic, gravity_combo))


def column_pdf(design, names: list[str], out: Path, options) -> Path:
    """Columns with their interaction surface (about a second for each)."""
    from design.concrete.columns import calculations as cc

    c = design.columns
    rows = c[c["UniqueName"].astype(str).isin(set(names))]
    bars = options.column_bars
    information = [
        ("Design code", "NSCP 2015 chapter 4 (ACI 318M-14)"),
        ("Seismic design (SMRF)", "Yes" if options.smrf else "No"),
        ("Vertical bar diameter (mm)", f"{bars['dmain']:g}"), ("Tie bar diameter (mm)", f"{bars['dties']:g}"),
        ("Concrete cover (mm)", f"{bars['cover']:g}"),
        ("Values shown", "Governing load combination at each end of each column"),
        ("Flexure and axial", "ACI design surface (phi Pn, phi Mnx, phi Mny), capacity along the demand's moment "
                              "direction at phi Pn = Pu"),
        ("Second-order effects", "Sway: P-delta in the OpenSees analysis. Member: moment magnification "
                                 "(NSCP 406.6.4.5; ACI 6.6.4.5)" if "Slenderness_Check" in c.columns
         else "Not included: the forces must hold them")]
    slenderness = cc._column_slenderness_table

    def named(member_rows):
        """sdt's note says the P-delta forces are from ETABS."""
        table = slenderness(member_rows)
        if table is not None:
            table.note = table.note.replace("ETABS P-delta", "OpenSees P-delta")
        return table

    cc._column_slenderness_table = named
    try:
        return _written(out, lambda path: cc.build_column_calc_report(rows, path, information,
                                                                      {**bars, "is_smrf": options.smrf}))
    finally:
        cc._column_slenderness_table = slenderness


def joint_pdf(design, names: list[str], out: Path) -> Path:
    """Beam-column joints: the strong column check and the joint shear of the governing case."""
    from utilities._calc_report import build_calc_report

    table = facts.joints(design).set_index("Joint")
    members = [_joint_member(name, design.joints[design.joints["Joint_Point"].astype(str) == name], table.loc[name])
               for name in names]
    information = [("Design code", "NSCP 418.7.3, 418.8 (ACI 18.7.3, 18.8)"), ("Joints reported", len(members)),
                   ("Values shown", "The governing combination, frame direction and sway sense"),
                   ("Column strength", "At the factored axial force that gives the lowest moment")]
    return _written(out, lambda path: build_calc_report(
        "Beam-Column Joint Calculations (NSCP 2015, ACI 318M-14)", information,
        ["Joint", "Place", "Joint shear D/C", "Column / beam", "Result"], members, path,
        "p{16mm}p{46mm}p{28mm}p{28mm}p{24mm}", command="osd report", member_pages=True))


def _joint_member(name: str, rows: pd.DataFrame, summary: pd.Series):
    from utilities._calc_report import MemberReport, ReportTable, Tex, number

    shear, ratio = facts.numbers(rows["Joint_Shear_Utilization"]), facts.numbers(rows["Column_Beam_Ratio"])
    v = rows.loc[shear.idxmax()] if shear.notna().any() else rows.iloc[0]
    m = rows.loc[ratio.idxmin()] if ratio.notna().any() else rows.iloc[0]
    tables = [
        ReportTable("Members at the joint", ["Item", "Value"], [
            ["Columns", v["Columns_At_Joint"]], ["Column bars", v["Column_Reinforcement_At_Joint"]],
            ["Beams", v["Framing_Beams"]], ["Beam bars", v["Framing_Beam_Reinforcement"]]], "ll"),
        ReportTable("Strong column - weak beam (NSCP 418.7.3.2; ACI 18.7.3.2)", ["Item", "Value"], [
            ["Combination", m["Load_Combo"]], ["Frame direction (deg), sway", f"{number(m['Frame_Direction_deg'], 0)}, {m['Sway_Direction']}"],
            ["Column axial loads (kN)", m["Column_Axial_Loads_kN"]],
            [Tex(r"$\Sigma M_{nc}$ (kN-m)"), number(m["Sum_Column_Mn_kNm"])],
            [Tex(r"$\Sigma M_{nb}$ (kN-m)"), number(m["Sum_Beam_Mn_kNm"])],
            [Tex(r"$\Sigma M_{nc}/\Sigma M_{nb}$"), number(m["Column_Beam_Ratio"])],
            ["Required", number(m["Required_Ratio"])], ["Check", _short(m["Strong_Column_Check"])]], "lr",
                    "" if _short(m["Strong_Column_Check"]) == "PASS" else str(m["Strong_Column_Check"])),
        ReportTable("Joint shear (NSCP 418.8.4; ACI 18.8.4)", ["Item", "Value"], [
            ["Combination", v["Load_Combo"]], ["Frame direction (deg), sway", f"{number(v['Frame_Direction_deg'], 0)}, {v['Sway_Direction']}"],
            [Tex("Beam bar force at $1.25 f_y$ (kN)"), number(v["Beam_Tension_Force_kN"])],
            ["Column shear at beam yielding (kN)", number(v["Capacity_Based_Column_Shear_kN"])],
            [Tex("$V_j$ (kN)"), number(v["Joint_Shear_Demand_kN"])],
            ["Column with the least strength", v["Joint_Sized_By"] if isinstance(v["Joint_Sized_By"], str) else "--"],
            [Tex("$A_j$ (mm$^2$)"), number(v["Joint_Area_mm2"], 0)], ["Confined faces", number(v["Joint_Confined_Faces"], 0)],
            [Tex(r"Coefficient of $\lambda\sqrt{f'_c}A_j$"), number(v["Nominal_Joint_Shear_Coefficient"])],
            [Tex(r"$\phi V_n$ (kN)"), number(v["phi_Vn_kN"])], [Tex(r"$V_j/\phi V_n$"), number(v["Joint_Shear_Utilization"])],
            ["Check", _short(v["Joint_Shear_Check"])]], "lr",
                    "" if _short(v["Joint_Shear_Check"]) == "PASS" else str(v["Joint_Shear_Check"]))]
    result = "PASS" if summary["Passes"] else "FAIL"
    return MemberReport(f"Joint {name}, {summary['Place']}", [name, summary["Place"], number(summary["Joint shear D/C"]),
                                                            number(summary["Column / beam strength"]), result], tables)


def _short(text) -> str:
    """The result word alone; its reason goes in the note under the table."""
    word = str(text).split(":")[0].split(" - ")[0].strip()
    return word if word in ("PASS", "FAIL", "N/A") else "FAIL"


def steel_pdf(design, names: list[str], out: Path, building) -> Path:
    """Steel members, NSCP chapter 5."""
    from osd.steel.seismic import NAMES
    from osd.steel.sheet import member_tables
    from utilities._calc_report import MemberReport, ReportTable, build_calc_report, number

    s, summary = design.steel, facts.steel(design).set_index("Member")
    members = []
    for name in names:
        row = summary.loc[name]
        tables = [ReportTable(t.title, t.header, t.rows, "p{75mm}p{90mm}" if len(t.header) == 2 else "", t.note)
                  for t in member_tables(s, name, building)]
        result = "PASS" if row["Passes"] else "FAIL"
        members.append(MemberReport(f"{row['Kind']} {name}, {row['Shape']} {row['Steel']}",
                                    [name, row["Shape"], number(row["Strength D/C"]), number(row["Shear D/C"]), result], tables))
    o = s.options
    information = [("Design code", "NSCP 2015 chapter 5 (AISC 360-10), LRFD"), ("Members reported", len(members)),
                   ("Values shown", "The governing combination and section of each check"),
                   ("Slab as a brace of the top flange", "Yes" if o.slab_braces_beams else "No"),
                   ("Frames for the earthquake", " and ".join(NAMES[k] for k in s.frames if k) or "None of steel"),
                   ("Stability", f"{s.stability.method} stiffness, notional loads, K = 1.0; second-order drift "
                    f"{s.stability.ratio:.2f} of the first (NSCP 503, A-7)" if s.stability else "No steel columns"),
                   ("Not covered", "Connections (their forces are given); collectors; column splices")]
    return _written(out, lambda path: build_calc_report(
        "Steel Member Calculations (NSCP 2015)", information, ["Member", "Shape", "Strength D/C", "Shear D/C", "Result"], members, path,
        "p{34mm}p{38mm}p{28mm}p{28mm}p{20mm}", command="osd report", member_pages=True))


def wall_pdf(designs, inputs_of, out: Path) -> Path:
    """``designs``: (wall, special, legs, StoryDesign) of sdt; ``inputs_of(wall)``: its WallInputs."""
    from design.concrete.wall_report import export_wall_pdf

    return _written(out, lambda path: export_wall_pdf(designs, inputs_of, path))


def slab_pdf(designs, options, out: Path) -> Path:
    """``designs``: sdt PanelDesigns of ``design_floor``; ``options``: its SlabOptions."""
    from design.concrete.slabs.report import export_slab_pdf

    return _written(out, lambda path: export_slab_pdf(designs, options, path))


def _written(out: Path, write) -> Path:
    out = Path(out).with_suffix(".pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    with quiet_latex():
        done = write(str(out))
    if not done or not Path(done).exists():
        raise LatexError(f"{out.name} was not written: LaTeX stopped with an error (its log is above).")
    return Path(done)


def write_calculations(design, options, folder: Path, title: str = "", members: dict[str, list[str]] | None = None,
                       per: int = 1, walls: tuple | None = None, slabs: tuple | None = None,
                       log=lambda text: None, building=None) -> list[Path]:
    """The sheets of the members named in ``members`` ({"beams": [...], "columns": [...],
    "joints": [...]}), or of the governing ones of each section."""
    chosen = members if members is not None else governing(design, options.smrf, per)
    known = {"beams": set(design.beams["UniqueName"].astype(str)) if design.beams is not None else set(),
             "columns": set(design.columns["UniqueName"].astype(str)) if design.columns is not None else set(),
             "joints": set(design.joints["Joint_Point"].astype(str)) if design.joints is not None and len(design.joints) else set(),
             "steel": set(design.steel.checks) if getattr(design, "steel", None) is not None else set()}
    for kind, names in chosen.items():
        if kind not in known:
            raise ValueError(f"{kind}: calculation sheets are made for {', '.join(known)}")
        strange = [n for n in names if n not in known[kind]]
        if strange:
            raise ValueError(f"no designed {kind} named {', '.join(strange)}")
    folder, name = Path(folder), f"{title} - " if title else ""
    out = []
    for kind, words, write in (
            ("beams", "Beam", lambda n, p: beam_pdf(design, n, p, options.smrf, options.gravity_combo)),
            ("columns", "Column", lambda n, p: column_pdf(design, n, p, options)),
            ("joints", "Joint", lambda n, p: joint_pdf(design, n, p)),
            ("steel", "Steel", lambda n, p: steel_pdf(design, n, p, building))):
        if chosen.get(kind):
            log(f"{words} calculations: {len(chosen[kind])}")
            out.append(write([str(n) for n in chosen[kind]], folder / f"{name}{words} calculations.pdf"))
    if walls:
        out.append(wall_pdf(*walls, folder / f"{name}Wall calculations.pdf"))
    if slabs:
        out.append(slab_pdf(*slabs, folder / f"{name}Slab calculations.pdf"))
    return out
