"""Design, irregularity and drift of t34 from OpenSees results, against the ETABS-based sdt run."""
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare_reference import load_model  # noqa: E402

from osd.analysis.run import analyze  # noqa: E402
from osd.design.members import DesignOptions, design_members  # noqa: E402
from osd.irregularity.check import check_irregularity  # noqa: E402
from osd.irregularity.seismic_factors import redundancy, torsion_amplification  # noqa: E402
from osd.results.drift import check_drift, drift_text  # noqa: E402


@pytest.fixture(scope="module")
def run():
    module = load_model(BENCH / "t34")
    a = analyze(module.build(), module.settings())
    return a, design_members(a, DesignOptions())


@pytest.fixture(scope="module")
def irregularity(run):
    a, design = run
    return check_irregularity(a, design.columns)


def _rows(irregularity, number: str):
    return next(i for i in irregularity.report.items if i.name.startswith(number))


def test_beams(run):
    beams = run[1].beams
    assert len(beams) == 204 and (beams["Design_Status"] == "OK").all()


def test_columns(run):
    columns = run[1].columns
    assert (columns["Flexure_Check"] == "PASS").all() and (columns["Confinement_Check"] == "PASS").all()
    # capacity shear fails, as in the ETABS-based run: the frame was not sized for it
    assert (columns["Shear_Check"] == "FAIL").any()


def test_soft_and_weak_story(irregularity):
    soft = {(r[0], r[1]): r for r in _rows(irregularity, "1. Stiffness").rows}
    assert (soft["2F", "X"][3], soft["2F", "X"][4]) == ("46.0", "0.72")       # saved ETABS report: the same
    assert (soft["2F", "Y"][3], soft["2F", "Y"][4]) == ("49.5", "0.71")
    weak = _rows(irregularity, "5. ")
    assert weak.status == "WARN" and "2F" in weak.verdict


def test_seismic_factors(run):
    a = run[0]
    assert not any(torsion_amplification(a).values())
    assert all(r.rho == 1.0 for r in redundancy(a).values())


def test_drift(run):
    text = drift_text(check_drift(run[0], options_default(), DesignOptions()))
    assert "0.0166 (limit 0.020" in text


def options_default():
    from osd.results.drift import CENTRE, CORNERS, DriftOptions

    assert DriftOptions().reference == CORNERS != CENTRE
    return DriftOptions()
