"""The results workbook: the tables of the report in full, one sheet each."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from osd.report import facts

FAIL = "FBE6E4"


def sheets(analysis, design=None, irregularity=None, drift=None, seismic: bool = True, holds=()) -> dict[str, pd.DataFrame]:
    """Sheet name -> table. Tables of parts that were not run are left out."""
    beams = facts.beams(design, seismic) if design is not None and design.beams is not None else None
    columns = facts.columns(design) if design is not None and design.columns is not None else None
    joints = facts.joints(design) if design is not None and design.joints is not None else None
    todo = facts.attention(beams, columns, joints, irregularity, drift, holds, design)
    out = {"Open items": pd.DataFrame([[a.status, a.what, a.where, a.detail, a.value] for a in todo],
                                      columns=["Status", "Item", "Where", "Detail", "Worst D/C"]),
           "Levels": facts.levels(analysis), "Sections": facts.sizes(analysis.building),
           "Area loads": facts.area_loads(analysis.building)}
    out["Steel sections"] = facts.steel_sizes(analysis.building)
    if analysis.modes is not None:
        out["Modes"] = facts.modes(analysis)
        out["Static base shear"] = facts.seismic(analysis)
        out["Spectrum scaling"] = facts.spectra(analysis)
        out["Story shears (kN)"] = facts.story_shears(analysis)
    if drift is not None:
        out["Drift"] = facts.drift(drift)
    if irregularity is not None:
        out["Irregularity"] = pd.DataFrame([[i.group, i.name, i.status, i.verdict, i.ref] for i in irregularity.report.items],
                                           columns=["Group", "Type", "Status", "Result", "Clause"])
        for i in irregularity.report.items:
            if i.rows:
                group = {"V": "V", "P": "P"}[i.group[0]] if i.name[0].isdigit() else ""
                words = "".join(c for c in i.name.split("(")[0] if c not in "[]:*?/\\'.").strip()
                out[f"{group}{words}"[:31].strip()] = pd.DataFrame([[_number(v) for v in r] for r in i.rows],
                                                                   columns=i.headers)
    for name, table in (("Beams", beams), ("Columns", columns), ("Joints", joints), ("Steel members", facts.steel(design)),
                        ("Steel end forces", design.steel.end_forces if getattr(design, "steel", None) is not None else None),
                        *((name, getattr(design.steel, key) if getattr(design, "steel", None) is not None else None) for name, key in (
                            ("Steel moment joints", "joints"), ("Steel connection forces", "connections"), ("Lines of bracing", "lines"))),
                        ("Walls", facts.walls(design)), ("Slabs", facts.slabs(design))):
        if table is not None:
            out[name] = table
    out["Equilibrium (kN)"] = facts.equilibrium(analysis)
    out["Slab load check"] = facts.slab_load_check(analysis)
    out["Reactions (kN, kN-m)"] = facts.reactions(analysis)
    return {n: t for n, t in out.items() if t is not None and len(t)}


def write_workbook(path: Path, title: str, analysis, design=None, irregularity=None, drift=None,
                   seismic: bool = True, holds=()) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    book = Workbook(write_only=False)
    book.remove(book.active)
    head, line = PatternFill("solid", fgColor="F4F4F4"), Side(style="thin", color="000000")
    for name, table in sheets(analysis, design, irregularity, drift, seismic, holds).items():
        ws = book.create_sheet(name)
        ws.append([f"{title} - {name}" if title else name])
        ws["A1"].font = Font(bold=True, size=12)
        ws.append([])
        ws.append(list(table.columns))
        for cell in ws[3]:
            cell.font, cell.fill = Font(bold=True), head
            cell.border = Border(top=line, bottom=line)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for row in table.itertuples(index=False):
            ws.append([_plain(v) for v in row])
        for k, column in enumerate(table.columns, 1):
            numeric = pd.api.types.is_numeric_dtype(table[column]) and not pd.api.types.is_bool_dtype(table[column])
            shown = table[column].head(300)
            style = _format(column, shown) if numeric else None
            wide = 11 if numeric else max((len(str(v)) for v in shown), default=0) + 2
            ws.column_dimensions[get_column_letter(k)].width = min(max(wide, len(str(column)) * 0.7 + 3, 9), 70)
            for cell in ws[get_column_letter(k)][3:]:
                if style:
                    cell.number_format = style
                elif not numeric:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                if "D/C" in str(column) and isinstance(cell.value, float) and cell.value > 1.0 + 1e-9:
                    cell.fill = PatternFill("solid", fgColor=FAIL)
        ws.freeze_panes = "A4"
        ws.auto_filter.ref = f"A3:{get_column_letter(len(table.columns))}{len(table) + 3}"
        ws.page_setup.orientation, ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = "landscape", 1, 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.print_title_rows = "3:3"
    path = Path(path).with_suffix(".xlsx")
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


def _number(value):
    """sdt writes its numbers as text ("2,834"); as numbers they can be sorted and summed."""
    try:
        return float(str(value).replace(",", "")) if isinstance(value, str) else value
    except ValueError:
        return value


def _plain(value):
    if isinstance(value, str):
        return value
    if value is None or value != value:
        return None
    return value.item() if hasattr(value, "item") else value


def _format(column: str, values: pd.Series) -> str:
    top = float(values.abs().max()) if len(values) else 0.0
    if pd.api.types.is_integer_dtype(values):
        return "0"
    if "/h" in column or "V / W" in column:
        return "0.00000" if "/h" in column else "0.0000"
    if "D/C" in column or "(%)" in column or "ratio" in column.lower() or "strength" in column.lower():
        return "0.00"
    return "#,##0.0" if top >= 100 else "0.000"
