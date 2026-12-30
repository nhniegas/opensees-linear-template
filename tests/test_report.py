"""The report, the workbook and the calculation PDFs of the benchmark t34, without a company template."""
import math
import shutil
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from docx import Document
from openpyxl import load_workbook
from osd import paths
from osd.report import calcs, facts, tables, word

sys.path.insert(0, str(paths.ROOT / "benchmarks"))


@pytest.fixture(scope="module")
def run():
    from compare_reference import load_model
    from osd.analysis.run import analyze
    from osd.design.members import DesignOptions, design_members
    from osd.irregularity.check import check_irregularity
    from osd.results.drift import DriftOptions, check_drift

    m = load_model(paths.ROOT / "benchmarks" / "t34")
    a, o = analyze(m.build(), m.settings()), DesignOptions()
    d = design_members(a, o)
    return a, o, d, check_irregularity(a, d.columns), check_drift(a, DriftOptions(), o)


@pytest.fixture(scope="module")
def picture(tmp_path_factory):
    from PIL import Image

    path = tmp_path_factory.mktemp("views") / "view.png"
    Image.new("RGB", (400, 240), "white").save(path)
    return path


def words(path) -> str:
    doc = Document(str(path))
    cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]
    return "\n".join([p.text for p in doc.paragraphs] + cells)


def test_facts(run):
    a, _, d, i, r = run
    assert facts.equilibrium(a)["Difference"].max() < 1e-6
    assert facts.slab_load_check(a)["Difference (%)"].abs().max() < 0.01
    assert facts.spectra(a)["V / static V"].to_numpy() == pytest.approx(1.0, abs=1e-6)
    assert facts.wind(a)["Result"].all()
    levels = facts.drift_levels(r)
    assert levels["Passes"].all() and (levels["DM/h"] <= levels["Limit"]).all()
    beams, columns, joints = facts.beams(d), facts.columns(d), facts.joints(d)
    assert len(beams) == d.beams["UniqueName"].nunique() and len(columns) == d.columns["UniqueName"].nunique()
    todo = facts.attention(beams, columns, joints, i, r, [{"item": "Soil", "where": "", "detail": "assumed"}])
    assert [t.status for t in todo] == sorted((t.status for t in todo), key=["FAIL", "HOLD", "IRREGULAR", "JUDGE"].index)
    failing = {n for t in todo if t.what.startswith("Columns") for n in t.where.split(", ")}
    assert failing == set(columns.loc[~columns["Own checks pass"], "Column"])


def test_workbook(run, tmp_path):
    a, _, d, i, r = run
    book = load_workbook(tables.write_workbook(tmp_path / "results", "t34", a, d, i, r))
    assert {"Open items", "Modes", "Drift", "Irregularity", "Beams", "Columns", "Joints"} <= set(book.sheetnames)
    assert book["Beams"].max_row == 3 + d.beams["UniqueName"].nunique()


def test_report(run, picture, tmp_path, monkeypatch):
    a, o, d, i, r = run
    monkeypatch.setattr(word, "find_template", lambda given=None: None)
    path = word.write_report({"title": "Frame", "to_confirm": ["Wind speed"], "holds": [{"item": "Soil", "detail": "assumed"}]},
                             a, d, i, r, [(picture, "A view")], tmp_path / "report", options=o)
    text = words(path)
    for part in word.PART.values():
        assert part in text
    assert "does not comply with NSCP 2015" in text and "column shear strength" in text
    fails = [x for x in facts.attention(facts.beams(d), facts.columns(d), facts.joints(d), i, r, design=d) if x.status == "FAIL"]
    assert len(fails) > 4 and f"; and {len(fails) - 4} more in the table of checks that fail" in text      # the conclusion names four
    assert "Client: to confirm" in text and "Client: not given" in text and "Wind speed" in text
    assert "OpenSees" in text and "NSCP Table 208-9" in text and facts.opensees_version() in text
    assert "UBC 97 Table" not in text and "nan" not in text.split()
    red = [run.text for t in Document(str(path)).tables for row in t.rows for c in row.cells for p in c.paragraphs
           for run in p.runs if run.font.color.rgb is not None and str(run.font.color.rgb) == "FF0000"]
    assert "Client: to confirm" in red
    assert "Figure 1" in text


def test_hand_checks_agree_with_the_design(run, tmp_path, monkeypatch):
    """The last number of a step by hand is that of the program."""
    import re

    a, o, d = run[:3]
    monkeypatch.setattr(word, "find_template", lambda given=None: None)
    path = word.write_report({}, a, d, None, None, [], tmp_path / "hand", options=o)
    checked = 0
    for t in Document(str(path)).tables:
        rows = [[c.text for c in row.cells] for row in t.rows]
        if rows[0][0] == "Step":
            for _, hand, program, _ in rows[1:]:
                if program:
                    value = re.findall(r"= ([\d,.]+\d)", hand)[-1].replace(",", "")
                    assert float(value) == pytest.approx(float(program.replace(",", "")), rel=0.01, abs=0.011), hand
                    checked += 1
    assert checked >= 10


def test_the_joint_by_hand_takes_the_column_that_governs():
    """The size and the f'c of one column, not the size of one with the f'c of the column below."""
    columns = pd.DataFrame({"UniqueName": ["2F-C1", "3F-C1"], "f'c_MPa": [35.0, 28.0]})
    strength, rows = 0.85 * 1.2 * math.sqrt(28.0) * 250000 / 1e3, []
    joints = pd.DataFrame([{"Columns_At_Joint": "3F-C1, 2F-C1", "Joint_Sized_By": "3F-C1", "Beam_Tension_Force_kN": 1500.0,
                            "Capacity_Based_Column_Shear_kN": 300.0, "Joint_Shear_Demand_kN": 1200.0, "Joint_Area_mm2": 250000.0,
                            "Nominal_Joint_Shear_Coefficient": 1.2, "phi_Vn_kN": strength, "Joint_Shear_Utilization": 1200.0 / strength}])
    word._hand_joint(SimpleNamespace(table=lambda head, body, *a, **k: rows.extend(body)),
                     SimpleNamespace(design=SimpleNamespace(joints=joints, columns=columns)))
    assert next(r[1] for r in rows if r[0] == "Strength").endswith(f"= {strength:,.1f} kN, with the size of 3F-C1")


def test_the_same_fault_of_many_joints_is_one_open_point():
    """The columns above (500) size the joints of two lines: one point for each fault, not one for each column."""
    side = "NSCP 418.8.2.3 (ACI 18.8.2.3): column side 500 mm of column RD-C{} < 20 x 28 mm beam bar"
    rows = [{"Joint_Point": n, "Joint_Shear_Utilization": 1.6, "Columns_At_Joint": f"RD-C{n}, 3F-C{n}", "Framing_Beams": "", "Column_Beam_Ratio": 2.0,
             "Required_Ratio": 1.2, "Strong_Column_Check": "PASS", "Joint_Dimension_Check": f"FAIL: {side.format(n)}",
             "Joint_Shear_Check": f"FAIL: joint shear above its strength with the size of column RD-C{n} (NSCP 418.8.4; ACI 18.8.4); {side.format(n)}"}
            for n in (1, 2)]
    table = facts.joints(SimpleNamespace(joints=pd.DataFrame(rows)))
    assert [(a.where, a.detail) for a in facts.attention(None, None, table)] == [
        ("top of 3F-C1, top of 3F-C2", "joint shear above its strength with the size of the column above (NSCP 418.8.4; ACI 18.8.4)"),
        ("top of 3F-C1, top of 3F-C2", side.format("").replace("column RD-C", "the column above"))]
    assert facts.reasons("FAIL; FAIL: column shear strength") == ["column shear strength"] and facts.reasons("FAIL") == ["fails"]


def test_analysis_alone(run, tmp_path, monkeypatch):
    monkeypatch.setattr(word, "find_template", lambda given=None: None)
    text = words(word.write_report({}, run[0], None, None, None, [], tmp_path / "alone"))
    assert "nothing is concluded on strength" in text and "does not comply" not in text


def test_template_is_found_from_the_environment(tmp_path, monkeypatch):
    path = tmp_path / "own.docx"
    Document().save(str(path))
    monkeypatch.setenv("OSD_REPORT_TEMPLATE", str(path))
    assert word.find_template() == path
    with pytest.raises(FileNotFoundError):
        word.find_template(tmp_path / "none.docx")


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="LaTeX is not installed")
def test_joint_calculation(run, tmp_path):
    d = run[2]
    path = calcs.joint_pdf(d, calcs.governing(d)["joints"][:1], tmp_path / "joint.pdf")
    assert path.exists() and path.stat().st_size > 10_000
