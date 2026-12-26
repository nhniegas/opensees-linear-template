"""The review page: its data against the analysis and the design, its arithmetic against Python, and the marks."""
import base64
import json
import re
import shutil
import subprocess
import sys
import zlib

import numpy as np
import pytest
from osd import paths
from osd.review import data
from osd.review.marks import marks_text, read_marks
from osd.review.write import HERE, write_review
from osd.viz import results

sys.path.insert(0, str(paths.ROOT / "benchmarks"))


@pytest.fixture(scope="module")
def run():
    from compare_reference import load_model
    from osd.analysis.run import analyze
    from osd.design.members import DesignOptions, design_members
    from osd.design.panels import design_slabs
    from osd.irregularity.check import check_irregularity
    from osd.results.drift import DriftOptions, check_drift

    m = load_model(paths.ROOT / "benchmarks" / "t34")
    a, o = analyze(m.build(), m.settings()), DesignOptions()
    d = design_members(a, o)
    d.slabs = design_slabs(a.building)
    return a, d, o, check_irregularity(a, d.columns), check_drift(a, DriftOptions(), o)


@pytest.fixture(scope="module")
def made(run):
    return data.payload(*run, title="t34")


def forces_of(p, blobs, item, row):
    """(stations, 6) of an item, as the page reads them."""
    k = next(n for n, t in enumerate(p["items"]) if t["name"] == item)
    at, n = p["items"][k]["at"]
    return blobs["F"][row, at:at + n] / 32767 * blobs["Fs"][k], blobs["x"][at:at + n]


def test_forces_and_places(run, made):
    a, (p, blobs) = run[0], made
    first = np.searchsorted(a.station_index, np.arange(len(a.mesh.elements) + 1))
    case = {c["name"]: c for c in p["cases"]}
    for name in list(a.building.frames)[::13]:
        ks = a.mesh.pieces[name]
        rows = np.concatenate([np.arange(first[k], first[k + 1]) for k in ks])
        for c in (c for c in a.cases if c.step is None):
            got, x = forces_of(p, blobs, name, case[c.name]["rows"][0])
            size = np.abs([q.F[rows] for q in a.cases]).max(axis=(0, 1))
            assert np.abs(got - c.F[rows]).max(axis=0) == pytest.approx(0, abs=1e-6 + size.max() / 32767)
        assert x[-1] <= a.building.frames[name].length + 1 and (np.diff(x) > -1e-3).all()
    assert len(blobs["gp"]) == blobs["gn"][:, 0].sum() and blobs["gt"].max() < len(blobs["gp"])


def test_a_stepped_case_gives_its_extremes(run, made):
    a, p = run[0], made[0]
    for c in p["cases"]:
        steps = [q for q in a.cases if q.name == c["name"]]
        assert len(c["rows"]) == (2 if len(steps) > 1 else 1) and c["steps"] == len(steps)


def test_deflections(run, made):
    a, (p, blobs) = run[0], made
    frames = [t for t in p["items"] if t["kind"] in ("beam", "column")]
    for k, s in enumerate(p["shapes"]):
        moved = blobs["D"][k] / 32767 * s["scale"]
        if s["kind"] == "case":
            U = next(c for c in a.cases if c.name == s["name"]).U
            ends = np.array([U[a.mesh.elements[a.mesh.pieces[t["name"]][-1]].nj, :3] for t in frames])
            assert moved[:len(frames), -1] == pytest.approx(ends, abs=2 * s["scale"] / 32767)


def test_design_in_the_page(run, made):
    d, p = run[1], made[0]
    fails = {n for n, q in p["design"].items() if not q["ok"]}
    beams = set(d.beams.loc[d.beams["Design_Status"] != "OK", "UniqueName"].astype(str))
    columns = set(d.columns.loc[d.columns["Column_Design_Status"] != "PASS", "UniqueName"].astype(str))
    assert fails == beams | columns
    assert set(p["design"]) == set(d.beams["UniqueName"].astype(str)) | set(d.columns["UniqueName"].astype(str))
    for name, q in p["design"].items():
        if "column" in q:
            rows = d.columns[d.columns["UniqueName"].astype(str) == name]
            assert q["column"]["bars"] == rows["Longitudinal_Bars"].iloc[0]
            assert max(v[5] for v in q["pm"]["points"]) == pytest.approx(rows["Flexure_Utilization"].astype(float).max(), abs=1e-3)
        else:
            top, bottom = q["beam"]["bars"]["mid"]
            assert top[0] >= 2 and bottom[0] >= 2          # the first layer is the one at the face


def test_ties_hold_the_bars_with_135_degree_hooks(made):
    from shapely import LineString, Point

    from osd.review.ties import beam_section, column_section

    def lines(section):
        return [np.array([[float(v) for v in p.split(",")] for p in t[1:].split("L")]) for t in section["ties"]]

    def tails(line):
        """(length, turn from the leg in degrees) of both ends."""
        for v in (line, line[::-1]):
            steps = np.diff(v, axis=0)
            leg = next(q for q in steps[2:] if np.hypot(*q) > 90 and min(abs(q)) < 0.01 * max(abs(q)))        # the first long run after the bend
            yield np.hypot(*steps[0]), np.degrees(np.arccos(steps[0] @ leg / np.hypot(*steps[0]) / np.hypot(*leg)))

    def clear(section, dm, ds):
        """No tie runs through a bar of the first layer."""
        for b in section["bars"]:
            for v in lines(section):
                assert LineString(v).distance(Point(b[:2])) >= ((b[2] if len(b) > 2 else dm) + ds) / 2 - 0.3

    e = 40 + 12 + 12.5
    ring = lambda n, m, w, d: [(x, y, 1) for i, x in enumerate(np.linspace(e, w - e, n)) for j, y in enumerate(np.linspace(e, d - e, m))
                               if i in (0, n - 1) or j in (0, m - 1)]
    for style, count in (("crossties", 2 + 3 + 2), ("hoops", 2 + (2 + 1) + 2)):
        c = column_section(ring(5, 4, 700, 600), 700, 600, 25, 12, 40, style)
        assert c["legs"] == [5, 4] and len(c["bars"]) == 14 and len(c["ties"]) == count
        clear(c, 25, 12)
    crossties = lines(column_section(ring(5, 4, 700, 600), 700, 600, 25, 12, 40, "crossties"))[2:]
    for v in crossties:
        for length, turn in tails(v):
            assert length == pytest.approx(75, abs=0.2) and turn == pytest.approx(135, abs=0.5)

    b = beam_section(400, 600, 40, 25, 12, 16, 4, 2, [7, 0, 0], [4, 0, 0])
    assert len(b["bars"]) == 11 + 4 and len(b["ties"]) == 4 and b["loose"] == 0
    assert all(t == pytest.approx((75, 135), abs=0.5) for v in lines(b)[2:] for t in tails(v))
    assert beam_section(400, 600, 40, 25, 12, 16, 4, 0, [3], [6])["loose"] == 1

    # NSCP Table 425.3.2: 48 mm inside for a 12 mm tie, so 30 from the shaft to the bar; a corner bar rests on the bend
    first = sorted(q[0] for q in b["bars"] if q[2] == 25 and q[1] > 500)
    assert first[0] == pytest.approx(64.5 + 3.37, abs=0.1) and min(abs(min(lines(b)[2][:, 0]) + 30 - x) for x in first) < 0.2
    assert min(q[0] for q in c["bars"]) == pytest.approx(64.5, abs=0.1) and min(np.hypot(*(np.array(q) - (64.5, 64.5))) for q in c["bars"]) == pytest.approx(4.76, abs=0.1)

    p = made[0]
    for name, q in p["design"].items():
        t = next(t for t in p["items"] if t["name"] == name)
        for n in [q["column"]["drawn"]] if "column" in q else q["beam"]["drawn"].values():
            xy = np.array([c[:2] for c in p["sections"][n]["bars"]])
            assert xy.min() > 40 and (xy.max(axis=0) < np.array([t["w"], t["d"]]) - 40).all()             # round ones too
            assert "column" not in q or len(xy) == q["column"]["bars"]


NODE = """
const fs = require("fs"), Calc = require(process.argv[2]), at = process.argv[3], d = JSON.parse(fs.readFileSync(at + "/d.json", "utf8"));
const read = (n, T) => { const b = fs.readFileSync(at + "/" + n); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
d.F = read("F", Int16Array); d.Fs = read("Fs", Float32Array); d.x = read("x", Float32Array);
d.caseOf = Object.fromEntries(d.cases.map((c, k) => [c.name, k])); d.strength = d.combos.map((c, k) => c.strength ? k : -1).filter(k => k >= 0);
const out = { env: {}, combos: {}, merged: Calc.merge([{ member: "A", status: "revise", date: "2026-01-02" }], [{ member: "A", status: "", date: "2026-01-03" }, { member: "B", status: "checked" }]) };
d.items.forEach((t, k) => { if (t.kind === "beam") out.env[t.name] = Calc.FORCES.map(f => { const v = Calc.forces(d, k, f, { kind: "env" }); return [[...v.hi], [...v.lo]]; }); });
const llr = d.llr; d.llr = {};
d.combos.forEach((c, n) => { if (n % 9 === 0) out.combos[c.name] = d.items.flatMap((t, k) => k % 29 === 0 && t.at[1] ? [[t.name, Calc.FORCES.map(f => { const v = Calc.forces(d, k, f, { kind: "combo", at: n }); return [[...v.hi], [...v.lo]]; })]] : []); });
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def page_numbers(made, tmp_path_factory):
    if not shutil.which("node"):
        pytest.skip("Node.js runs the arithmetic of the page here")
    p, blobs = made
    at = tmp_path_factory.mktemp("page")
    (at / "d.json").write_text(json.dumps(p), "utf-8")
    for n in ("F", "Fs", "x"):
        (at / n).write_bytes(np.ascontiguousarray(blobs[n]).tobytes())
    (at / "run.js").write_text(NODE, "utf-8")
    done = subprocess.run(["node", str(at / "run.js"), str(HERE / "calc.js"), str(at)], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_page_adds_combinations_as_python_does(run, made, page_numbers):
    from osd.design.members import connect

    a, connector = run[0], connect(run[0], run[2])
    first = np.searchsorted(a.station_index, np.arange(len(a.mesh.elements) + 1))
    seen = 0
    for name, members in page_numbers["combos"].items():
        up, down = results.combined(a, connector.expand(name), "F")
        for member, got in members:
            rows = np.concatenate([np.arange(first[k], first[k + 1]) for k in a.mesh.pieces[member]])
            v = np.array(got)                                          # (force, high or low, station)
            assert v[:, 0].T == pytest.approx(up[rows], abs=max(1.0, 2e-3 * np.abs(up[rows]).max()))
            assert v[:, 1].T == pytest.approx(down[rows], abs=max(1.0, 2e-3 * np.abs(down[rows]).max()))
            seen += 1
    assert seen > 50


def test_the_page_envelope_is_the_design_force(run, page_numbers):
    """Mu and Vu of the beam design, with its live load reduction, from the forces in the page."""
    for name, rows in run[1].beams.groupby(run[1].beams["UniqueName"].astype(str)):
        v = page_numbers["env"][name]
        top = float(np.abs(rows[["Mu_left", "Mu_mid", "Mu_right"]].astype(float).to_numpy()).max())
        assert max(max(v[5][0]), -min(v[5][1])) / 1e6 == pytest.approx(top, rel=2e-3)
        shear = float(np.abs(rows[["Vu_left", "Vu_mid_2h", "Vu_right"]].astype(float).to_numpy()).max())
        assert max(max(v[1][0]), -min(v[1][1])) / 1e3 == pytest.approx(shear, rel=2e-3)


def test_the_later_mark_counts(page_numbers):
    assert page_numbers["merged"]["A"]["status"] == "" and page_numbers["merged"]["B"]["status"] == "checked"


def test_one_file_that_needs_nothing(run, tmp_path):
    marks = [{"member": "X", "status": "revise", "note": "</script><b>", "date": "", "section": "", "ratio": None}]
    path = write_review(tmp_path / "review.html", *run, title="A <b> & {{data}}", marks=marks)
    text = path.read_text("utf-8")
    assert not re.search(r"""(?:src|href)\s*=\s*["']|https?://|@import|\bfetch\(|XMLHttpRequest""", text)
    assert "A &lt;b&gt; &amp; {{data}}" in text and text.count('id="b-json"') == 1 and text.count("</script>") == text.count("<script")
    packed = re.search(r'id="b-json">([^<]+)<', text)[1]
    d = json.loads(zlib.decompress(base64.b64decode(packed)))
    assert d["marks"] == marks and len(d["items"]) == len(run[0].building.frames) + 3
    assert str(paths.ROOT) not in json.dumps(d)


def test_analysis_only(run, tmp_path):
    p, _ = data.payload(run[0], title="t34")
    assert not p["design"] and p["combos"] and "Beams" not in p["sheets"]


def test_marks_file(tmp_path):
    path = tmp_path / "review_marks.json"
    assert read_marks(path) == [] and marks_text([]) == "No marks"
    path.write_text(json.dumps({"marks": [{"member": "B1", "status": "checked"},
                                          {"member": "C1", "status": "revise", "note": "larger", "section": "C500", "ratio": 1.2}]}), "utf-8")
    text = marks_text(read_marks(path)).splitlines()
    assert text[0].startswith("For revision") and "larger" in text[0] and "ratio 1.2" in text[0]
    for wrong in ("[]", "{", '{"marks": [{"member": "B1", "status": "done"}]}'):
        path.write_text(wrong, "utf-8")
        with pytest.raises(ValueError):
            read_marks(path)
