"""A sub-level, where one column stops on a footing step and the others pass, does not change the stories above it."""
from dataclasses import replace

import pytest

from osd.analysis.run import Settings, analyze
from osd.irregularity.check import check_irregularity
from osd.loads.lateral import Seismic
from osd.model.building import Building
from osd.results.story import StoryResults


def frame(step: bool) -> Building:
    """Three storeys on 5 m columns. With ``step`` there is a level at 1.5 m, where column 2C is supported on a joint of its own."""
    b = Building("frame")
    b.grid("x", A=0, B=6000, C=12000)
    b.grid("y", **{"1": 0, "2": 6000})
    b.set_stories(0, [("STEP", 1500), ("2F", 3500), ("3F", 3500), ("RD", 3500)] if step
                  else [("2F", 5000), ("3F", 3500), ("RD", 3500)])
    b.concrete("C28", 28.0)
    b.section("G", "C28", 300, 600)
    b.section("C", "C28", 500, 500)
    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1, "SIDL": 1}
    for story in ("2F", "3F", "RD"):
        for x in "ABC":
            for y in "12":
                split = step and story == "2F" and (x, y) == ("C", "2")
                b.column(f"{story}-C{y}{x}", (x, y), story, "C", **({} if story != "2F" or split else {"bottom": 0}))
                if split:
                    b.column("STEP-C2C", (x, y), "STEP", "C")
        for y in "12":
            for p, q in ("AB", "BC"):
                b.beam(f"{story}GX-{y}{p}", (p, y), (q, y), story, "G")
        for x in "ABC":
            b.beam(f"{story}GY-{x}", (x, "1"), (x, "2"), story, "G")
        b.slab(f"{story}-S", [("A", "1"), ("C", "1"), ("C", "2"), ("A", "2")], story, 150, "C28", loads={"SIDL": 3e-3})
    b.rigid_diaphragm("2F", "3F", "RD")
    for x in "ABC":
        for y in "12":
            b.support((x, y), fixed="UX UY UZ RX RY RZ")
    return b


@pytest.fixture(scope="module")
def runs():
    settings = Settings(seismic=Seismic(ca=0.44, cv=0.768, r=8.5), spectra={}, modes=6)
    return [analyze(frame(step), replace(settings)) for step in (False, True)]


def test_levels(runs):
    level = {s.name: s for s in StoryResults(runs[1]).levels}
    assert (level["2F"].bottom, level["2F"].floor, level["2F"].height) == (1500, 0, 5000)
    assert (level["STEP"].floor, level["3F"].floor) == (0, 5000)
    assert (level["2F"].below >= 0).sum() == 6


def test_the_stories_are_the_same(runs):
    """Within 1 %: the mass of the split column is partly at the step, so the floor forces move by 0.5 %."""
    plain, stepped = (StoryResults(a) for a in runs)
    for what in ("drifts", "stiffness"):
        a, b = ({(r[0], r[1]): r[3:] for r in getattr(s, what)()} for s in (plain, stepped))
        assert set(a) == {k for k in b if k[0] != "STEP"}
        for k, v in a.items():
            assert b[k] == pytest.approx(v, rel=1e-2)
    a, b = (s.axial(["SELFWEIGHT", "SIDL"]) for s in (plain, stepped))
    assert b["2F"] == pytest.approx(a["2F"], rel=1e-2) and b["STEP"] == pytest.approx(a["2F"], rel=1e-2)


def test_soft_story_is_found_past_the_sub_level(runs):
    """The 5 m storey is as soft as it is without the step, and is compared."""
    soft = [next(i for i in check_irregularity(a).report.items if i.name.startswith("1. Stiff")) for a in runs]
    rows = [{(r[0], r[1]): r[4] for r in i.rows} for i in soft]
    assert ("2F", "X") in rows[1] and soft[0].status == soft[1].status
    assert float(rows[1]["2F", "X"]) == pytest.approx(float(rows[0]["2F", "X"]), abs=0.011)
