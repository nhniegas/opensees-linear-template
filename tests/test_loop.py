"""The design loop: settings, new sizes, the sizes file, and a whole loop on a small frame."""
from dataclasses import replace

import pytest
import yaml

from osd.analysis.run import Settings
from osd.design.members import DesignOptions
from osd.loads.lateral import Seismic
from osd.loop.run import accept_sizes, member_ratios, result_text, run_loop, write_proposal
from osd.loop.settings import DEFAULT_YAML, loop_settings, read_options
from osd.loop.sizes import build_with, concrete_volume, member_sizes, read_sizes
from osd.model.building import Building
from osd.results.drift import DriftOptions

GRADES = "_C04_G60"


def frame(sizes=None, wall: bool = False) -> Building:
    """Two storeys, two bays by one; with ``wall`` a wall takes one bay."""
    sizes = sizes or {}
    b = Building("small frame")
    b.grid("x", A=0, B=6000, C=12000)
    b.grid("y", **{"1": 0, "2": 5000})
    b.set_stories(0, [("2F", 3500), ("RD", 3500)])
    b.concrete("C28", 28.0)
    b.section("G_300X600" + GRADES, "C28", 300, 600)
    b.section("CR_400X400" + GRADES, "C28", 400, 400)
    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("LIVERED", "Reducible Live")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1, "SIDL": 1, "LIVERED": 0.5}
    held = {("B", "1"), ("C", "1")} if wall else set()
    for story in ("2F", "RD"):
        for x in "ABC":
            for y in "12":
                if (x, y) not in held:
                    b.column(f"{story}-C{y}{x}", (x, y), story, sizes.get(f"{story}-C{y}{x}", "CR_400X400" + GRADES))
        for y in "12":
            for p, q in ("AB", "BC"):
                if not (wall and y == "1" and p == "B"):
                    b.beam(f"{story}GX-{y}{p}", (p, y), (q, y), story, sizes.get(f"{story}GX-{y}{p}", "G_300X600" + GRADES))
        for x in "ABC":
            b.beam(f"{story}GY-{x}", (x, "1"), (x, "2"), story, sizes.get(f"{story}GY-{x}", "G_300X600" + GRADES))
        if wall:
            b.wall(f"{story}-W", ("B", "1"), ("C", "1"), story, 200, "C28")
        b.slab(f"{story}-S", [("A", "1"), ("C", "1"), ("C", "2"), ("A", "2")], story, 150, "C28",
               loads={"SIDL": 2e-3, "LIVERED": 2.4e-3})
    b.rigid_diaphragm("2F", "RD")
    for x in "ABC":
        for y in "12":
            b.support((x, y), fixed="UX UY UZ RX RY RZ" if (x, y) not in held else "UX UY UZ")
    return b


SETTINGS = Settings(seismic=Seismic(ca=0.44, cv=0.768, r=8.5), spectra={}, modes=6)


# ---- loop.yaml ----
def test_default_file_gives_the_sdt_settings():
    options = read_options()
    assert yaml.safe_load(DEFAULT_YAML) == options.values
    s = loop_settings(options, DesignOptions(), DriftOptions(), ["ULS 1"])
    assert (s.limits.column_max, s.limits.beam_min_ratio, s.downsize_ratio, s.max_rounds) == (1200, 0.4, 0.7, 5)
    assert s.ranges["CR"]["size"] == [400, 1000, 100] and s.resize_for_drift and not s.design_walls


def test_the_loop_designs_with_the_answers_of_the_job():
    """A size chosen by other rules than those of the final design would be wrong."""
    given = {"check_top_level": "joints", "check_foundation_level": False, "exempt_short_spans": True, "girder_continuity": True,
             "deflection_flanges": True, "base_moment": 250.0}
    design = DesignOptions(**given, earth_cover_stories=("GF",), deflection_stages={"months_before_partitions": 3})
    s = loop_settings(read_options(), design, DriftOptions(), ["ULS 1"])
    assert {k: getattr(s, k) for k in given} == given
    assert s.beam_earth_cover_stories == ("GF",) and s.deflection_stages.active


@pytest.mark.parametrize("wrong", [{"colum_max": 1000}, {"walls": {"thick": 1}}, {"ranges": {"G": {"width": [300, 600, 100]}}},
                                   {"beam_min_ratio": 0.2}, {"max_rounds": 0}])
def test_a_wrong_loop_file_is_refused(wrong):
    with pytest.raises(ValueError):
        read_options(wrong)


# ---- sizes ----
def test_a_size_the_model_never_defined_is_made_from_its_name():
    b = build_with(frame, {"2F-C1A": "CR_500X700" + GRADES, "2FGX-1A": "G_300X700" + GRADES, "2F-C2A": "C_600" + GRADES})
    column = b.sections[b.frames["2F-C1A"].section]
    assert (column.width, column.depth, column.material, column.circular) == (500, 700, "C28", False)
    assert b.sections["C_600" + GRADES].circular
    for sizes in ({"2F-C1A": "CR_500X700_C05_G60"}, {"2F-C1A": "big"}, {"NOT-THERE": "CR_500X500" + GRADES}):
        with pytest.raises(ValueError):
            build_with(frame, sizes)
    with pytest.raises(ValueError):                    # outside the loop an undefined section stays an error
        frame({"2F-C1A": "CR_500X800" + GRADES})


def test_sizes_reach_members_the_file_does_not_ask_for():
    told = []
    b = build_with(lambda sizes: frame(wall=True), {"2F-W": "SW_300_C28", "2F-C1A": "CR_500X500" + GRADES}, told.append)
    assert b.walls["2F-W"].thickness == 300 and b.frames["2F-C1A"].section == "CR_500X500" + GRADES
    assert len(told) == 1
    assert member_sizes(b)["2F-W"] == "SW_300_C28"
    assert concrete_volume(b)["wall"] == pytest.approx(6 * 3.5 * (0.3 + 0.2))


def test_accepting_sizes_keeps_the_old_file_and_its_comments(tmp_path):
    target, proposal = tmp_path / "sizes.yaml", tmp_path / "sizes_proposed.yaml"
    target.write_text("# my sizes\nC1: CR_400X400_C04_G60   # corner\nG1: G_300X500_C04_G60\n", "utf-8")
    proposal.write_text("status: converged\nsizes:\n  C1: CR_500X500_C04_G60\n  G1: G_300X500_C04_G60\n"
                        "  G2: G_300X600_C04_G60\n", "utf-8")
    changed = accept_sizes(proposal, target)
    assert changed == {"C1": ("CR_400X400_C04_G60", "CR_500X500_C04_G60"), "G2": (None, "G_300X600_C04_G60")}
    assert target.read_text("utf-8").startswith("# my sizes\nC1: CR_500X500_C04_G60   # corner\nG1: ")
    assert read_sizes(target) == read_sizes(proposal)
    kept = [p for p in tmp_path.glob("sizes_2*.yaml")]
    assert len(kept) == 1 and "CR_400X400" in kept[0].read_text("utf-8")
    assert accept_sizes(proposal, target) == {}
    proposal.write_text("status: not converged\nsizes: {C1: CR_600X600_C04_G60}\n", "utf-8")
    with pytest.raises(ValueError):
        accept_sizes(proposal, target)


# ---- the loop ----
@pytest.fixture(scope="module")
def looped(tmp_path_factory):
    folder = tmp_path_factory.mktemp("loop")
    ranges = {"G": {"width": [300, 400, 100], "depth": [400, 700, 100]}, "CR": {"size": [400, 800, 100]}}
    result = run_loop(frame, SETTINGS, DesignOptions(seismic="Static"), DriftOptions(seismic="static"),
                      {"ranges": ranges, "irregularity_rounds": 2}, log_path=folder / "loop.log", verbose=False)
    return result, folder


def test_loop_settles_and_the_sizes_pass(looped):
    r, _ = looped
    assert r.status == "converged" and r.resized
    assert {c.member for c in r.changes} >= set(r.resized)
    assert {n: r.bench.building.frames[n].section for n in r.after} == r.after
    assert not r.drift_failures
    assert set(r.stuck) <= set(r.failing)
    limits = [max(v for v in q.values() if v == v) for n, q in member_ratios(r.beams, r.columns).items() if n not in r.failing]
    assert max(limits) < 1.05
    # the factors in the design forces are those of the final sizes
    assert r.rho_used == pytest.approx(max([1.0, *(x.rho for x in r.rho.values())]), abs=0.005) or r.notes


def test_loop_is_repeatable_at_its_own_sizes(looped):
    """From the final sizes, with the same factors and no shrinking, nothing changes."""
    r, _ = looped
    s = replace(SETTINGS, amplify=r.ax)
    again = run_loop(frame, s, DesignOptions(seismic="Static", rho=r.rho_used), DriftOptions(seismic="static"),
                     {"downsize_ratio": 0.0, "irregularity_rounds": 0}, sizes=r.after, verbose=False)
    assert not again.resized and set(again.failing) == set(r.failing)


def test_proposal_files(looped):
    r, folder = looped
    files = write_proposal(r, folder)
    assert all(p.stat().st_size > 100 for p in files.values())
    assert read_sizes(files["sizes"]) == r.after
    text = result_text(r)
    assert "proposal" in text and "Irregularity of the final sizes" in text
    assert accept_sizes(files["sizes"], folder / "sizes.yaml") and read_sizes(folder / "sizes.yaml") == r.after


def test_walls_are_designed_and_thickened():
    """A 200 mm wall with special boundary elements thinner than hu / 16 or over its limits grows."""
    r = run_loop(lambda sizes: frame(sizes, wall=True), replace(SETTINGS, seismic=Seismic(ca=0.44, cv=0.768, r=5.5, ct=0.0488)),
                 DesignOptions(seismic="Static"), DriftOptions(seismic="static"),
                 {"design_walls": True, "resize_for_drift": False, "irregularity_rounds": 0}, verbose=False)
    assert len(r.walls) == 2 and r.wall_note
    for _, _, legs, d in r.walls:
        assert legs[0].thickness == r.bench.building.walls[f"{d.story}-W"].thickness
        assert d.pm_ratio > 0
