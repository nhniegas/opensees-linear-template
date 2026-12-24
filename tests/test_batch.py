"""Options side by side: what they change, that one failure stops nothing, and the table."""
import os
import time
from pathlib import Path

import pandas as pd
import pytest
from osd.batch import DEFAULT_YAML, OptionError, load_options, run_batch
from osd.batch.options import apply
from osd.batch.worker import concrete_volume, load_model

T34 = Path(__file__).resolve().parent.parent / "benchmarks" / "t34" / "model.py"


def slow_or_bad(changes, log, base):
    """A stand-in for the analysis (a function of a module: the processes import it)."""
    log("begun")
    if changes.get("crash"):
        os._exit(7)
    if changes.get("raise"):
        raise ValueError("no such column")
    time.sleep(changes.get("sleep", 0))
    return {"Value": base + changes["add"], "Process": os.getpid()}


def test_failures_stay_alone(tmp_path):
    lines = []
    out = run_batch({"one": {"add": 1}, "crash": {"crash": True}, "error": {"raise": True}, "long": {"add": 0, "sleep": 60},
                     "two": {"add": 2}}, slow_or_bad, tmp_path, workers=2, time_limit=15, context={"base": 10},
                    log=lines.append)
    assert [o.name for o in out] == ["one", "crash", "error", "long", "two"]
    assert [o.ok for o in out] == [True, False, False, False, True]
    assert (out[0].row["Value"], out[4].row["Value"]) == (11, 12)
    assert out[0].row["Process"] != out[4].row["Process"]
    assert "exit code 7" in out[1].error and "no such column" in out[2].error and "time limit" in out[3].error
    assert "one: begun" in lines and any(t.startswith("2 of 5 options ran") for t in lines)
    table = pd.read_csv(tmp_path / "comparison.csv")
    assert table["Status"].tolist() == ["ran", "FAILED", "FAILED", "FAILED", "ran"]
    assert pd.read_excel(tmp_path / "comparison.xlsx", sheet_name="Errors")["Option"].tolist() == ["crash", "error", "long"]


def test_changes_reach_the_model():
    module = load_model(T34)
    before = module.build()
    b, s = apply(module.build(), module.settings(), {
        "resize": {"CR_600X600_C04_G60": [700, 700], "C_700_C04_G60": 800}, "sizes": {"2GX-1": [400, 600]},
        "materials": {"C04": 35}, "loads": {"SIDL": 2.0}, "seismic": {"r": 5.5}, "modifiers": {"beam": {"I33": 0.5}},
        "analysis": {"modes": 6}})
    assert b.sections["CR_600X600_C04_G60"].width == 700 and b.sections["C_700_C04_G60"].depth == 800
    own = b.sections[b.frames["2GX-1"].section]
    assert (own.width, own.depth, own.material) == (400, 600, "C04")
    assert b.frames["2GX-2"].section == before.frames["2GX-2"].section
    assert b.materials["C04"].E == pytest.approx(4700 * 35 ** 0.5)
    assert b.slabs["F-2F"].loads["SIDL"] == pytest.approx(2 * before.slabs["F-2F"].loads["SIDL"])
    assert b.frames["2GX-2"].mods["I33"] == 0.5 and b.frames["2-C1"].mods["I33"] == before.frames["2-C1"].mods["I33"]
    assert (s.seismic.r, s.modes, s.seismic.ca) == (5.5, 6, 0.44)
    assert concrete_volume(b)["column"] > concrete_volume(before)["column"]


@pytest.mark.parametrize("changes", [{"resize": {"NONE": [1, 2]}}, {"sizes": {"NONE": "CR_600X600_C04_G60"}},
                                     {"sizes": {"2GX-1": "NONE"}}, {"seismic": {"speed": 1}}, {"loads": {"NONE": 1}},
                                     {"resize": {"C_700_C04_G60": [1, 2]}}])
def test_a_change_the_model_cannot_take_is_refused(changes):
    module = load_model(T34)
    with pytest.raises(OptionError):
        apply(module.build(), module.settings(), changes)


def test_yaml(tmp_path):
    path = tmp_path / "batch.yaml"
    path.write_text(DEFAULT_YAML, "utf-8")
    assert load_options(path) == {"options": {"As modelled": {}}, "design": True, "workers": 0}
    path.write_text("options:\n  A:\n    sizs: {}\n", "utf-8")
    with pytest.raises(OptionError, match="sizs"):
        load_options(path)


def test_t34_with_larger_columns(tmp_path):
    out = run_batch({"As modelled": {}, "Columns 700": {"resize": {"CR_600X600_C04_G60": [700, 700]}},
                     "Wrong name": {"resize": {"C1": [700, 700]}}}, folder=tmp_path, workers=2,
                    context={"model": str(T34), "design": False}, log=lambda text: None)
    a, c, wrong = out
    assert a.ok and c.ok and not wrong.ok and "no section 'C1'" in wrong.error
    assert a.row["T1 s"] == pytest.approx(0.873, abs=0.002)
    assert a.row["Static Vx kN"] == pytest.approx(682.2, rel=0.002)
    assert c.row["T1 s"] < a.row["T1 s"] and c.row["Drift X %"] < a.row["Drift X %"]
    assert c.row["Column concrete m3"] > a.row["Column concrete m3"]
    assert 0.05 < a.memory < 3
