"""New job, update and freeze: job files are never written over."""
import json
import shutil
from pathlib import Path

import pytest

from osd import jobs
from osd.job import Job, JobError, compare, read_criteria

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def places(tmp_path_factory):
    """A master with two jobs made from it."""
    top = tmp_path_factory.mktemp("jobs")
    master = top / "template"
    for name in jobs.files_of(ROOT):
        jobs._copy(ROOT / name, master / name)
    shutil.copytree(ROOT / "job", master / "job", ignore=shutil.ignore_patterns("__pycache__"))
    jobs._copy(ROOT / "tools" / "sync_sdt.py", master / "tools" / "sync_sdt.py")
    return master, jobs.new_job(top / "job one", master), jobs.new_job(top / "job two", master)


def job_files(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (root / "job").iterdir() if p.is_file() and p.name != "job.lock"}


def test_new_job_is_complete_and_refuses_a_used_folder(places):
    master, one, _ = places
    assert jobs.files_of(one) == jobs.files_of(master)
    assert not (one / "tools").exists() and not (one / "benchmarks").exists()
    assert jobs.notice(one) == ""
    with pytest.raises(JobError, match="not empty"):
        jobs.new_job(one, master)


def test_update_keeps_job_files_and_lists_what_changed(places):
    master, one, _ = places
    model = one / "job" / "model.py"
    text = model.read_text("utf-8")                       # one story and one bay less: quicker
    for old, new in (('("3F", 3200), ("RD", 3200)', ""), ('("3F", "3"), ("RD", "R")', ""), ('"2F", "3F", "RD"', '"2F"'),
                     ('"ABC"', '"AB"'), ('("AB", "BC")', '("AB",)'), ('(3000, 9000)', '(3000,)'), ("12000, ", "6000, ")):
        assert old in text
        text = text.replace(old, new)
    model.write_text(text, "utf-8")
    before = job_files(one)
    # the newer template gives other member forces: the stiffness of concrete is changed as an example
    source = master / "core" / "osd" / "model" / "building.py"
    source.write_text(source.read_text("utf-8").replace("4700.0 * math.sqrt", "4000.0 * math.sqrt"), "utf-8")
    (master / "VERSION").write_text("99.0\n", "utf-8")
    assert "99.0" in jobs.notice(one)
    changes = jobs.update(one, log=lambda text: None)
    assert job_files(one) == before
    assert any(line.startswith("T1, s") for line in changes)
    assert jobs.read_lock(one)["version"] == "99.0" and jobs.files_of(one) == jobs.files_of(master)
    kept = next((one / "output" / "logs").glob("update_*"))
    assert (kept / "core" / "osd" / "model" / "building.py").exists()


def test_frozen_or_edited_job_is_not_updated(places):
    _, _, two = places
    edited = two / "core" / "osd" / "cli.py"
    edited.write_text(edited.read_text("utf-8") + "\n# local change\n", "utf-8")
    with pytest.raises(JobError, match="core/osd/cli.py"):
        jobs.update(two, results=False)
    jobs.freeze(two)
    with pytest.raises(JobError, match="frozen"):
        jobs.update(two, discard_edits=True, results=False)
    assert jobs.notice(two) == ""
    jobs.freeze(two, on=False)
    jobs.update(two, discard_edits=True, results=False, log=lambda text: None)
    assert jobs.read_lock(two)["version"] == "99.0"


def test_compare_names_each_change():
    old = {"global": {"T1, s": 1.0}, "beams": {"B1": {"section": "G_300X500", "status": "OK"}}, "columns": {}}
    new = json.loads(json.dumps(old))
    assert compare(old, new) == []
    new["global"]["T1, s"], new["beams"]["B1"]["status"] = 1.1, "FAIL"
    assert compare(old, new) == ["T1, s: 1.0 -> 1.1", "beam B1: status OK -> FAIL"]


def test_criteria_refuse_what_they_do_not_know():
    with pytest.raises(JobError, match="speed"):
        read_criteria({"wind": {"speed": 240}})
    c = read_criteria({"wind": {"speed_kph": 241.4016}, "seismic": {"ca": 0.44, "cv": 0.64, "r": 8.5}})
    assert c.settings.wind.speed_mph == pytest.approx(150.0) and c.rho is None


def test_the_ca_of_ubc_on_soft_soil_is_refused():
    """NSCP Table 208-7 has 0.44 Na for soil SE in zone 4; UBC 97 and ETABS "Per Code" have 0.36 Na."""
    from osd.loads.lateral import Seismic
    from osd.model.check import check_coefficients

    told = [check_coefficients(Seismic(ca=ca, cv=cv, r=8.5)) for ca, cv in ((0.36, 0.96), (0.44, 0.96), (0.44, 0.768))]
    assert [len(t) for t in told] == [1, 0, 0] and told[0][0][0] == "FAIL" and "Ca 0.440" in told[0][0][1]
    assert check_coefficients(None) == []


def test_starter_job():
    job = Job()
    run = job.analyse(log=lambda text: None)
    from osd.model.check import check_model, check_results
    assert not [r for r in check_model(job.building()) + check_results(run.analysis) if r[0] != "OK"]
