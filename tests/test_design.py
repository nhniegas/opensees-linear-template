"""Design, irregularity and drift of t34 from OpenSees results, against the ETABS-based sdt run."""
import sys
from pathlib import Path

import pandas as pd
import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare_reference import load_model  # noqa: E402

from osd.analysis.run import analyze  # noqa: E402
from osd.design.members import DesignOptions, design_beams, design_columns, design_members  # noqa: E402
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


# ---- the other questions of sdt ----
def test_levels_left_out(run):
    """Without the checks at the top and at the lowest story, those columns use the analysis shear and the others do not change."""
    a, design = run
    options = DesignOptions(check_top_level=False, check_foundation_level=False)
    columns, _, _ = design_columns(design.tables, design.beams, options)
    frames = design.tables["CONNECTIVITY"]
    frames = frames[frames["DesignType"] == "Column"].set_index("UniqueName")
    lowest = a.building.stories[0].name                       # and the columns with no column above, at any level
    left_out = set(frames[(frames["Story"] == lowest) | ~frames["UniquePtJ"].isin(frames["UniquePtI"])].index)
    ends = columns["UniqueName"].isin(left_out)
    unused = columns["Probable_Ve_kN"].astype(str).str.startswith("Not used")
    assert ends.any() and not ends.all() and (unused == ends).all()
    fails = [set(c[c["Shear_Check"] == "FAIL"]["UniqueName"]) for c in (design.columns, columns)]
    assert fails[1] < fails[0]
    assert [c[0] for c in options.choices()][:2] == ["Topmost level", "Columns of the lowest story"]


def test_beam_options_reach_sdt(run):
    a, design = run
    lowest = design.beams["Story"].iloc[-1]
    options = DesignOptions(earth_cover_stories=(lowest,), deflection_stages={"months_before_partitions": 3, "dead_share_before": 0.8},
                            deflection_flanges=True, exempt_short_spans=True, girder_continuity=True)
    beams = design_beams(design.tables, options)
    assert (beams.loc[beams["Story"] == lowest, "cc"] == 75).all() and (beams.loc[beams["Story"] != lowest, "cc"] == 40).all()
    before, after = (b.set_index("UniqueName")["Defl_long_mm"].astype(float).groupby(level=0).max() for b in (design.beams, beams))
    assert after.sum() < before.sum()
    with pytest.raises(ValueError, match="no members at"):
        design_beams(design.tables, DesignOptions(earth_cover_stories=("nowhere",)))


@pytest.mark.parametrize("wrong", [{"check_top_level": "joint"}, {"deflection_stages": {"months": 3}},
                                   {"deflection_stages": {"dead_share_before": 80}}, {"base_moment": -1.0}, {"base_moment": "250 kN-m"},
                                   {"base_moment": True}, {"base_moment": {"GF-C1A": float("inf")}}])
def test_a_wrong_answer_is_refused(wrong):
    with pytest.raises(ValueError):
        DesignOptions(**wrong)


def test_the_first_story_columns_take_their_own_mpr_at_the_ground_floor(run):
    """ACI 318M-14 R18.7.6.1.1: the beams limit the end moment above the ground floor only. Not half of the tie beams' Mpr there."""
    a, design = run
    levels = [s.name for s in a.building.stories]
    columns = design.columns
    number = lambda k: pd.to_numeric(columns[k], errors="coerce").groupby([columns["Story"], columns["UniqueName"]]).max()
    ve, bottom, top, lu = (number(k) for k in ("Probable_Ve_kN", "Mpr_Bottom_kNm", "Mpr_Top_kNm", "Ve_Clear_Height_mm"))
    first, second = levels[1], levels[2]
    assert columns.attrs["ground_floor_columns"] == sorted(ve[first].index)           # every one of the first story, no other
    assert bottom[first].min() > 3 * top[levels[0]].max()                                   # the short column below keeps half of the tie beams
    assert ve[first].to_numpy() == pytest.approx(((bottom[first] + top[first]) / lu[first] * 1e3).to_numpy(), rel=0.02)
    # by hand: 600 x 600 interior column, own 1,046 and half of the girders 493 over 4.0 m; it was 186 kN
    assert ve[first]["2-C1A"] == pytest.approx((1046 + 493.4) / 4.0, abs=1) and ve[second]["3-C1A"] == pytest.approx(329, abs=1)


def test_the_moment_given_at_the_footings(run):
    """NSCP 418.7.6.1.1: Ve from the moments at both ends; at a footing the full Mpr, or no more than the engineer gives."""
    a, design = run
    lowest = a.building.stories[0].name

    def shear(moment):
        options = DesignOptions(base_moment=moment)
        columns, _, joints = design_columns(design.tables, design.beams, options)
        assert len(joints) == len(design.joints)                # the joints at the ground floor stay checked
        ve = pd.to_numeric(columns["Probable_Ve_kN"], errors="coerce")
        return ve.groupby([columns["Story"], columns["UniqueName"]]).max(), options.choices()

    (full, plain), (pin, told), (one, _) = shear(None), shear(0), shear({"GF-C1A": 0.0, "GF-C2A": None})
    at_base = full.index.get_level_values(0) == lowest
    assert (pin[at_base] < full[at_base]).all() and pin[~at_base].equals(full[~at_base])       # every column on a footing, no other
    here = (lowest, "GF-C1A")
    assert one[here] == pytest.approx(pin[here]) and one.drop(here).equals(full.drop(here))
    assert [c[0] for c in told if c not in plain] == ["Foot of the columns on footings"] and "at most 0 kN-m" in told[0][1]
    with pytest.raises(ValueError, match="no column 2F-C1A"):
        shear({"2F-C1A": 100.0})
