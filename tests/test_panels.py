"""Slab load on real floors: nothing may be lost to rounding in the coordinates."""
import pytest

from osd.model.building import Building


def floor(steps: float, one_way: bool) -> Building:
    b = Building("floor")
    b.set_stories(0, [("2F", 3000)])
    b.concrete("C28", 28.0)
    b.section("B", "C28", 300, 500)
    # the middle beam meets the top one a fraction of a millimetre off the joint of the next beam
    for name, a, c in (("B1", (0, 0), (4000, 0)), ("B2", (4000, 0), (8000, 0)), ("B3", (8000, 0), (8000, 5000)),
                       ("B4", (0, 5000), (4000 + steps, 5000 + steps)), ("B5", (4000, 5000), (8000, 5000)),
                       ("B6", (0, 0), (0, 5000)), ("B7", (4000, 0), (4000, 5000))):
        b.beam(name, a, c, "2F", "B")
    b.pattern("SDL", "Super Dead")
    b.slab("S1", [(0, 0), (8000, 0), (8000, 5000), (0, 5000)], "2F", 125, "C28", one_way=one_way, loads={"SDL": 1e-3})
    return b


@pytest.mark.parametrize("steps", [0.0, 0.3, -0.4, 0.8])
@pytest.mark.parametrize("one_way", [False, True])
def test_no_load_is_lost_to_rounding(steps, one_way):
    from osd.loads.panels import slab_strips

    strips, warnings = slab_strips(floor(steps, one_way))
    assert not warnings
    area = sum((t1 + t2) / 2 * (e - s) for _, s, e, t1, t2 in strips["S1"])
    assert area == pytest.approx(8000 * 5000, rel=1e-3)


def test_beam_ends_that_just_miss_another_beam():
    from osd.model.mesh import build_mesh, near_misses

    b = Building("gaps")
    b.set_stories(0, [("2F", 3000)])
    b.concrete("C28", 28.0)
    b.section("B", "C28", 300, 500)
    b.beam("MAIN", (0, 0), (6000, 0), "2F", "B")
    b.beam("ON", (2000, 2.9), (2000, 3000), "2F", "B")          # joined, as in ETABS
    b.beam("OFF", (4000, 6.0), (4000, 3000), "2F", "B")         # not joined, as in ETABS
    b.beam("OVER", (5000, -6.0), (5000, 3000), "2F", "B")       # crosses the main beam: joined
    mesh = build_mesh(b)
    assert len(mesh.pieces["MAIN"]) == 3
    assert near_misses(b) == [(6.0, "OFF", "MAIN")]
