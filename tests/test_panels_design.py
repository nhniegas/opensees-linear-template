"""Slab and wall design of the wall building, and the modes it asks for."""
import sys
from dataclasses import replace

import pytest

from osd import paths

sys.path.insert(0, str(paths.ROOT / "benchmarks"))


@pytest.fixture(scope="module")
def wall_building():
    from compare_reference import load_model
    return load_model(paths.ROOT / "benchmarks" / "wall1")


@pytest.fixture(scope="module")
def designed(wall_building):
    from osd.analysis.run import analyze
    from osd.design.members import DesignOptions
    from osd.design.panels import design_slabs, design_walls
    from osd.loop.walls import label_legs
    b = wall_building.build()
    label_legs(b)
    a = analyze(b, wall_building.settings())
    return a, design_slabs(b), design_walls(a, DesignOptions())


def test_slab_load_is_the_one_of_the_model(designed):
    _, slabs, _ = designed
    assert len(slabs.designs) == 24 and all(d.passed for d in slabs.designs)
    d = slabs.designs[0]
    dead = d.self_weight + d.panel.dead
    assert d.wu == pytest.approx(max(1.2 * dead + 1.6 * d.panel.live, 1.4 * dead), rel=1e-3)       # NSCP 203.3.1


def test_walls_are_designed_at_every_story(designed):
    a, _, walls = designed
    assert {(w.number, d.story) for w, _, _, d in walls.designs} == {(n, s.name) for n in (1, 2) for s in a.building.stories}
    assert [e["name"] for e in walls.schedule] == ["W1", "W2"] and walls.schedule[0]["stories"][0]["story"] == "RD"


def test_walls_need_the_names_of_the_legs(wall_building):
    from types import SimpleNamespace

    from osd.design.members import DesignOptions
    from osd.design.panels import design_walls
    with pytest.raises(ValueError, match="label_legs"):
        design_walls(SimpleNamespace(building=wall_building.build(), piers=[]), DesignOptions())


def test_any_number_of_modes_can_be_asked(wall_building, designed):
    """ARPACK stopped at 8 to 10 of the 12 modes of this building."""
    from osd.analysis.run import analyze
    nine = analyze(wall_building.build(), replace(wall_building.settings(), modes=9)).modes.periods
    assert nine == pytest.approx(designed[0].modes.periods[:9], rel=1e-6)


def test_values_marked_hold_are_open_items():
    from osd.job import Job
    assert any(h["covers"] == "criteria.yaml ca" for h in Job(paths.ROOT).unconfirmed())
