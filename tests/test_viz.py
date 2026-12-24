"""The pictures: the geometry and numbers behind them, and that the files are made."""
import sys
from pathlib import Path

import matplotlib.image
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

from compare_reference import load_model
from osd.analysis.run import analyze
from osd.viz import geometry, plans, render, results, scene, stories, write_views


@pytest.fixture(scope="module")
def run():
    module = load_model(ROOT / "benchmarks" / "t34")
    return analyze(module.build(), module.settings())


@pytest.fixture(scope="module")
def static_case(run):
    return next(n for n, (d, _, _) in run.settings.seismic_cases.items() if d == "X" and n in run.names())


def volume(solid) -> float:
    """By the divergence theorem, which also needs every face to look outwards."""
    p = np.asarray(solid.points)[np.asarray(solid.triangles)]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def test_solids_have_the_volume_of_the_members(run):
    b = run.building
    for f in b.frames.values():
        s = b.sections[f.section]
        full = s.area * f.length
        assert abs(volume(geometry.member(b, f))) == pytest.approx(full, rel=0.03 if s.circular else 1e-6), f.name
    for s in b.slabs.values():
        solid = geometry.slab(b, s)
        if solid is not None:
            p = solid.points[solid.triangles]             # drawn as a flat surface
            area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
            assert area == pytest.approx(geometry.slab_shape(b, s).area, rel=1e-6), s.name


def test_deflected_members_meet_the_joints(run, static_case):
    """The line drawn from the moments agrees with the cubic through the joints, which knows
    nothing of the forces: a wrong sign of the bending would show here."""
    U, F = results.displacements(run, static_case)
    _, bent = results.curves(run, U, F)
    _, cubic = results.curves(run, U)
    for k, e in enumerate(run.mesh.elements):
        assert np.allclose(bent[k, 0], U[e.ni, :3], atol=1e-9) and np.allclose(bent[k, -1], U[e.nj, :3], atol=1e-9)
    assert np.abs(bent - cubic).max() < 0.02 * np.abs(U[:, :3]).max()


def test_a_spectrum_has_no_deflected_shape(run):
    name = next(c.name for c in run.cases if c.kind == "LinRespSpec")
    with pytest.raises(ValueError, match="spectrum"):
        results.displacements(run, name)
    high, low = results.combined(run, name, "F")
    assert np.allclose(high, -low) and high.max() > 0


def test_combination_is_the_sum_of_its_cases(run, static_case):
    other = next(c.name for c in run.cases if c.kind == "LinStatic" and c.name != static_case)
    one, two = results.combined(run, static_case, "F")[0], results.combined(run, other, "F")[0]
    assert np.allclose(results.combined(run, {static_case: 1.2, other: -0.5}, "F")[0], 1.2 * one - 0.5 * two)


def test_story_table(run):
    t = stories.story_table(run)
    base = t[t["Story"] == t.loc[t["Elevation"].idxmin(), "Story"]]
    assert base[~base["Load"].isin(["Wind", "Response spectrum"])]["Shear_kN"].max() == pytest.approx(682.2, rel=0.002)
    assert (stories.drift_limit(0.5), stories.drift_limit(0.9)) == (0.025, 0.020)


def test_ratio_bands():
    def band(value, failed=False):
        return scene.band(results.Ratio(value, "Flexure", failed))

    assert band(0.3) < band(0.95) < band(1.2)
    assert band(0.8, failed=True) == band(1.2)          # a failed check shows, whatever the ratio
    assert scene.band(None) == band(float("nan")) > band(1.2)


def not_blank(path) -> bool:
    image = matplotlib.image.imread(path)
    return min(image.shape[:2]) > 300 and float(image[..., :3].std()) > 0.02


def test_pictures(run, static_case, tmp_path):
    b = run.building
    names = [f.name for f in b.frames.values() if f.story == "2F"]
    found = {n: results.Ratio(0.2 + 0.05 * i, "Flexure", 0.2 + 0.05 * i > 1, "") for i, n in enumerate(names)}
    files = [render.save_png(scene.ratio_scene(b, found), tmp_path / "ratios.png"),
             plans.ratio_plan(b, found, "2F", tmp_path / "plan.png"),
             plans.force_plan(run, static_case, "M3", "2F", tmp_path / "forces.png"),
             plans.force_elevation(run, static_case, "M", tmp_path / "frame.png", grid=plans.grid_lines(b)[0]),
             stories.drift_plot(run, tmp_path / "drift.png")]
    for path in files:
        assert not_blank(path), path


def test_standard_set(run, tmp_path):
    """One floor, one frame and one mode: the full set takes half a minute."""
    grid = plans.grid_lines(run.building)[0]
    views = write_views(run, None, tmp_path, floors=["2F"], grids=[grid], modes=1)
    assert {"Model", "Modes", "Stories", "Forces", "Displacements", "Interactive"} <= {v.group for v in views}
    assert all(v.caption and v.file.is_file() for v in views)
    assert all(not_blank(v.file) for v in views if v.file.suffix == ".png")
    index = (tmp_path / "index.html").read_text("utf-8")
    assert all(f"src='{v.file.name}'" in index for v in views if v.file.suffix == ".png")
    viewer = (tmp_path / "viewer.html").read_text("utf-8")
    assert "<script src=" not in viewer                 # opens without the internet
