"""Released versions, and jobs that refer to them: a job never changes by itself, and its files are never written over."""
import json
import os
import shutil
import subprocess
import venv
import zipfile
from pathlib import Path

import pytest
import yaml

from osd import jobs, paths
from osd.job import Job, JobError, compare, read_criteria

ROOT = Path(__file__).resolve().parent.parent
BUILDING = "core/osd/model/building.py"


def git(master: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(master), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                           "-c", "core.autocrlf=false", *args], capture_output=True, text=True, check=True).stdout.strip()


def packages(folder: Path) -> None:
    """An environment of its own that reads the packages of this one."""
    venv.create(folder, with_pip=False)
    (folder / "Lib" / "site-packages" / "here.pth").write_text(str(Path(yaml.__file__).parents[1]), "utf-8")
    shutil.copyfile(ROOT / "uv.lock", folder / "uv.lock")


@pytest.fixture(scope="module")
def places(tmp_path_factory):
    """A master with version 1 released, a job on it, then version 2 released with softer concrete."""
    top = tmp_path_factory.mktemp("jobs with space")
    master = top / "template"
    for item in [*jobs.RELEASED, "tools"]:
        if (ROOT / item).is_dir():
            shutil.copytree(ROOT / item, master / item, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        else:
            master.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / item, master / item)
    model = master / "job" / "model.py"
    text = model.read_text("utf-8")                       # one story and one bay less: quicker
    for old, new in (('("3F", 3200), ("RD", 3200)', ""), ('("3F", "3"), ("RD", "R")', ""), ('"2F", "3F", "RD"', '"2F"'),
                     ('"ABC"', '"AB"'), ('("AB", "BC")', '("AB",)'), ('(3000, 9000)', '(3000,)'), ("12000, ", "6000, ")):
        assert old in text
        text = text.replace(old, new)
    model.write_text(text, "utf-8")
    (master / "VERSION").write_text("1.90.0\n", "utf-8")
    packages(master / ".venv")
    git(master, "init", "-q"), git(master, "add", "-A"), git(master, "commit", "-qm", "one")
    first = jobs.release(master)
    job = jobs.new_job(top / "job one", master)
    source = master / BUILDING
    source.write_text(source.read_text("utf-8").replace("4700.0 * math.sqrt", "4000.0 * math.sqrt"), "utf-8")
    with pytest.raises(JobError, match="Raise VERSION"):          # a released version does not change
        jobs.release(master)
    (master / "VERSION").write_text("1.100.0\n", "utf-8")
    with pytest.raises(JobError, match="Commit these first"):
        jobs.release(master)
    git(master, "commit", "-qam", "softer concrete")
    second = jobs.release(master)
    assert first[1] and second[1] and jobs.release(master) == (second[0], False)
    return master, job


def files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_job_holds_only_its_own_files(places):
    master, job = places
    assert {p.name for p in job.iterdir()} == {"job", "output", "osd.cmd", "CLAUDE.md", "AGENTS.md", ".gitignore"}
    assert sum(len(b) for b in files(job).values()) < 200_000
    assert jobs.read_lock(job)["version"] == "1.90.0" and jobs.versions(master) == ["1.90.0", "1.100.0"]      # not as text
    assert "4700.0 * math" in (jobs.release_folder(master, "1.90.0") / BUILDING).read_text("utf-8")
    with pytest.raises(JobError, match="not empty"):
        jobs.new_job(job, master)
    with pytest.raises(JobError, match="outside"):
        jobs.new_job(master / "job two", master)
    assert jobs.read_lock(jobs.new_job(master.parent / "job two", master))["version"] == "1.100.0"


def osd(job: Path, *args: str, **env) -> tuple[int, str]:
    """``osd.cmd`` of a job, started from another folder."""
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("OSD_", "PYTHONPATH"))}, **env}
    done = subprocess.run(["cmd", "/c", str(job / "osd.cmd"), *args], capture_output=True, text=True, encoding="utf-8", env=env,
                          cwd=job.parent, check=False)
    return done.returncode, done.stdout + done.stderr


def test_the_launcher_runs_the_version_of_the_job(places):
    master, job = places
    code, text = osd(job, "check")
    assert code in (0, 1) and text.startswith("The template has version 1.100.0; this job stays on 1.90.0") and "check: " in text
    code, text = osd(job, "check", OSD_MASTER=str(master.parent / "moved"))
    assert code == 2 and "Version 1.90.0 of the template is not in" in text and "osd link" in text
    lock = master / ".venv" / "uv.lock"
    kept = lock.read_bytes()
    lock.write_text("other packages", "utf-8")
    code, text = osd(job, "check")
    lock.write_bytes(kept)
    assert code == 2 and "packages of version 1.90.0 are not installed" in text and "setup.ps1" in text


def test_a_command_refuses_another_version_and_changed_code(places):
    master, job = places
    start = (job / "osd.cmd").read_bytes()
    (job / "osd.cmd").write_bytes(start.replace(b"OSD_VERSION=1.90.0", b"OSD_VERSION=1.100.0"))
    code, text = osd(job, "check")
    (job / "osd.cmd").write_bytes(start)
    assert code == 2 and "job/job.lock says version 1.90.0 and osd.cmd runs 1.100.0" in text
    folder = jobs.release_folder(master, "1.90.0")
    source = folder / "core" / "osd" / "results" / "drift.py"
    with pytest.raises(PermissionError):
        source.write_text("", "utf-8")
    source.chmod(0o600)
    source.write_text(source.read_text("utf-8") + "\n# by mistake\n", "utf-8")
    code, text = osd(job, "check")
    commit = jobs.read_lock(job)["commit"]
    assert code == 2 and "core/osd/results/drift.py" in text and f"osd release --restore {commit}" in text
    assert jobs.release(master, restore=commit) == (folder, True) and jobs.damaged(folder) == []


def test_update_shows_what_changes_and_leaves_the_job_alone_until_it_is_taken(places):
    master, job = places
    (job / "output" / "report.txt").write_text("submitted", "utf-8")
    (job / "AGENTS.md").write_text("my own", "utf-8")
    before = files(job)
    p = jobs.plan(job, master=master)
    assert (p["from"], p["to"], [line.split(" ", 1)[1] for line in p["log"]]) == ("1.90.0", "1.100.0", ["softer concrete"])
    changes = jobs.preview(job, p)
    assert any(line.startswith("T1, s") for line in changes)
    assert files(job) == before
    jobs.freeze(job)
    with pytest.raises(JobError, match="frozen"):
        jobs.take(job, jobs.plan(job, master=master))
    jobs.freeze(job, on=False)
    jobs.take(job, p)
    after, lock = files(job), jobs.read_lock(job)
    assert {n for n in after if after[n] != before.get(n)} == {"osd.cmd", "job/job.lock"} and b"OSD_VERSION=1.100.0" in after["osd.cmd"]
    assert lock["version"] == "1.100.0" and [h["version"] for h in lock["history"]] == ["1.90.0"]
    jobs.take(job, jobs.plan(job, "1.90.0", master))                       # and back
    assert jobs.read_lock(job)["version"] == "1.90.0"
    with pytest.raises(JobError, match="7.0 is not released"):
        jobs.plan(job, "7.0", master)


def test_a_moved_master_is_linked_again(places):
    master, job = places
    lock = jobs.read_lock(job)
    jobs.write_lock(job, {**lock, "master": "Z:/gone"})
    assert jobs.link(job, master) == "1.90.0" and jobs.read_lock(job)["master"] == str(master)
    old = master.parent / "old job"
    (old / "core").mkdir(parents=True), (old / "job").mkdir()
    jobs.write_lock(old, {"version": "1.10.2"})
    with pytest.raises(JobError, match="not a job that refers"):          # a job of before 1.11 keeps its own copy
        jobs.link(old, master)


def test_the_archive_works_alone_and_gives_the_same_results(places, tmp_path, monkeypatch):
    master, job = places
    monkeypatch.setattr(paths, "VERSION", "1.90.0")
    assert "no results" in jobs.stale(job)
    assert osd(job, "design", "--quiet")[0] in (0, 1)
    assert jobs.stale(job) == ""
    path = jobs.archive(job, jobs.release_folder(master, "1.90.0"))
    model = job / "job" / "model.py"
    os.utime(model, (model.stat().st_atime, path.stat().st_mtime + 5))
    assert "model.py" in jobs.stale(job)
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp_path)
    alone = next(tmp_path.iterdir())
    results = alone / "output" / "results" / "summary.json"
    kept = json.loads(results.read_text("utf-8"))
    results.unlink()
    packages(alone / ".venv")
    code, text = osd(alone, "design", "--quiet", OSD_JOB=str(job), OSD_MASTER=str(master))        # nothing of the master or the job
    assert code in (0, 1) and "The template has version" not in text and json.loads(results.read_text("utf-8")) == kept
    with pytest.raises(JobError, match="archive"):
        jobs.plan(alone, master=master)


def test_company_files_come_from_the_master_and_a_job_may_give_its_own(tmp_path):
    a, b = tmp_path / "master", tmp_path / "job"
    a.mkdir(), b.mkdir()
    (a / paths.LOCAL).write_text("report_template: a\ntitle_block: t\n", "utf-8")
    assert paths.local_settings(a, b) == {"report_template": "a", "title_block": "t"}
    (b / paths.LOCAL).write_text("report_template: b\n", "utf-8")
    assert paths.local_settings(a, b) == {"report_template": "b", "title_block": "t"}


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
