"""The t34 benchmark against ETABS 22: masses, periods, base shears and every member force."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare_reference import FORCES, force_table, load_model  # noqa: E402

from osd.analysis.run import analyze  # noqa: E402


@pytest.fixture(scope="module")
def run():
    module = load_model(BENCH / "t34")
    return analyze(module.build(), module.settings())


def test_masses(run):
    want = {"2F": (197.3226, 9349778728, 9008.61, 5004.91), "3F": (184.2368, 8564189223, 8958.03, 5033.88),
            "RD": (156.0024, 6613429452, 8452.02, 5302.5)}
    for f in run.engine.floors:
        mass, inertia, x, y = want[f.story]
        assert f.mass == pytest.approx(mass, rel=1e-4) and f.inertia == pytest.approx(inertia, rel=1e-3)
        assert (f.x, f.y) == pytest.approx((x, y), abs=1.0)


def test_periods(run):
    etabs = [0.873, 0.841, 0.696, 0.211, 0.207, 0.179, 0.090, 0.089, 0.079]
    np.testing.assert_allclose(run.modes.periods[:9], etabs, rtol=0.01)


def test_base_shears(run):
    for case, shear in (("EQXPE", 682217.45), ("EQXSD", 545644.23), ("EQYSD", 566219.27)):
        assert run.statics[case].base_shear == pytest.approx(shear, rel=1e-3)
    assert run.scales["RSAX"] == pytest.approx(1454.82, rel=2e-3)
    assert run.scales["RSAY"] == pytest.approx(1416.27, rel=2e-3)
    assert run.case("WX", 1).R[:, 0].sum() == pytest.approx(-142221.93, rel=1e-3)


def test_equilibrium(run):
    for case, total in (("SELFWEIGHT", 5129709.59), ("SIDL", 787500.0), ("LIVERED", 1260000.0)):
        assert run.case(case).R[:, 2].sum() == pytest.approx(total, rel=1e-5)


def test_member_forces(run):
    ref = pd.read_parquet(BENCH / "t34" / "reference" / "member_forces.parquet")
    ours = force_table(run)
    key = ["case", "step", "frame", "part", "n"]
    for t in (ref, ours):
        t["n"] = t.groupby(key[:-1]).cumcount()
    m = ref.merge(ours, on=key, suffixes=("", "_o"))
    assert len(m) == len(ref) and (m["x"] - m["x_o"]).abs().max() < 1.0
    for f in FORCES:
        g = m.assign(d=(m[f] - m[f + "_o"]).abs(), a=m[f].abs()).groupby(key[:3])[["d", "a"]].max()
        top = g.groupby(level=["case", "step"])["a"].transform("max")
        g = g[(g["a"] > 0.05 * top) & (g["a"] > 1.0)]
        pct = g["d"] / g["a"]
        # ETABS takes the torsion constant of a round section 2.6 % below pi d4 / 32
        exact = [run.building.sections[run.building.frames[n].section].circular
                 for n in pct.index.get_level_values("frame")]
        limit = np.where(exact, 0.035, 0.03) if f == "T" else 0.012
        assert (pct < limit).all(), (f, pct[pct >= limit])
