"""``osd <command>``: everything a job does. Without a command: the list."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from osd import paths
from osd.job import Job, JobError

FAILED = 1            # the run is complete and something in it does not pass
STOPPED = 2           # the command could not be done


def say(text: str = "") -> None:
    print(text, flush=True)


def _checks(rows) -> int:
    for state, text in rows:
        say(f"[{state:4}] {text}")
    return FAILED if any(state == "FAIL" for state, _ in rows) else 0


# ---- commands of a job ----
def doctor(job, a) -> int:
    from osd.doctor import report
    return report()


def check(job, a) -> int:
    from osd.model.check import check_model
    return _checks(check_model(job.building(log=say)))


def analyze(job, a) -> int:
    from osd.job import save_summary, summary
    from osd.model.check import check_results
    run = job.analyse(log=say)
    code = _checks(check_results(run.analysis))
    for k, v in summary(run)["global"].items():
        say(f"  {k}: {v}")
    save_summary(run, job.output / "results" / "analysis.json")
    return code


def _design(job, a):
    from osd.job import save_summary
    from osd.model.check import check_results
    quiet = getattr(a, "quiet", False)
    run = job.calculate(log=(lambda t: None) if quiet else say)
    folder = job.output / "results"
    save_summary(run, folder / "summary.json")
    d = run.design
    for name, table in (("beams", d.beams), ("columns", d.columns), ("joints", d.joints)):
        if table is not None and len(table):
            table.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    if run.irregularity:
        (folder / "irregularity.txt").write_text(run.irregularity.text(), "utf-8")
    if run.drift:
        from osd.results.drift import drift_text
        (folder / "drift.txt").write_text(drift_text(run.drift), "utf-8")
    code = _checks(check_results(run.analysis))
    return run, code


def failing(run) -> list[str]:
    """Each member that does not pass, with its reasons."""
    from osd.job import summary
    s, out = summary(run), []
    d = run.design
    for kind, table, checks in (("beams", d.beams, ["Design_Status"]), ("columns", d.columns, [
            "Axial_Check", "Flexure_Check", "Shear_Check", "BCC_Status", "Joint_Shear_Status", "Confinement_Check",
            "SMRF_Dimension_Check", "Slenderness_Check"])):
        for name, item in s[kind].items():
            if item["status"] == "OK":
                continue
            rows = table[table["UniqueName"].astype(str) == name]
            why = {f"{c.replace('_', ' ')}: {v}" if v == "FAIL" else str(v)
                   for c in checks if c in rows for v in rows[c].astype(str).unique() if v.startswith("FAIL")}
            out.append(f"{kind[:-1]} {name} {item['section']}: " + "; ".join(sorted(why)))
    return out


def design(job, a) -> int:
    run, code = _design(job, a)
    bad = failing(run)
    n = len(run.design.beams["UniqueName"].unique()) if run.design.beams is not None and len(run.design.beams) else 0
    m = len(run.design.columns["UniqueName"].unique()) if run.design.columns is not None and len(run.design.columns) else 0
    say(f"{n} beams and {m} columns designed, {len(bad)} do not pass")
    for line in bad:
        say("  " + line)
    for note in run.notes:
        say(note)
    if run.irregularity:
        for x in run.irregularity.irregular:
            say(f"IRREGULAR - {x}")
        for x in run.irregularity.to_judge:
            say(f"For the engineer to judge - {x}")
    say(f"Tables, irregularity and drift: {job.output / 'results'}")
    return FAILED if bad or code else 0


def irregularity(job, a) -> int:
    run, code = _design(job, a)
    if not run.irregularity:
        raise JobError("No seismic criteria: nothing to check")
    say(run.irregularity.text())
    return code


def etabs(job, a) -> int:
    """The same building as an ETABS model, for verification only."""
    from osd.etabs.generate import write_model
    from osd.etabs.session import private_etabs
    folder = job.output / "etabs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{job.root.name}.EDB"
    with private_etabs() as connector:
        for name, problem in write_model(connector.sap_model, job.building(log=say), job.criteria().settings, path).items():
            say(f"[WARN] {name}: {problem}")
        say(f"Written: {path}")
        if a.analyse:
            from osd.etabs.reader import read_model, save
            save(read_model(connector), folder / "etabs_cases.pkl")
            say("Analysed. Compare with: osd compare")
    return 0


def compare(job, a) -> int:
    from osd.etabs.compare import compare_with
    data = job.output / "etabs" / "etabs_cases.pkl"
    if not data.exists():
        raise JobError("No ETABS results yet: osd etabs --analyse")
    return compare_with(job.analyse(log=say).analysis, data, job.output / "etabs", say)


def update(job, a) -> int:
    from osd import jobs
    p = jobs.plan(job.root)
    if not a.apply:
        say(f"This job {p['from']}, template {p['to']}" + (" - this job is frozen" if p["frozen"] else ""))
        for line in p["log"]:
            say("  " + line)
        say(f"{len(p['write'])} template files would be written, {len(p['remove'])} removed. Job files are never touched.")
        for name in p["edited"]:
            say(f"  edited in this job: {name}")
        if not p["frozen"] and (p["write"] or p["remove"]):
            say("Do it with: osd update --apply")
        return 0
    changes = jobs.update(job.root, a.discard_edits, say, not a.no_results)
    if not a.no_results:
        say(f"{len(changes)} results changed by more than 0.5 %" if changes else "No result changed by more than 0.5 %")
        for line in changes:
            say("  " + line)
    return 0


def freeze(job, a) -> int:
    from osd import jobs
    jobs.freeze(job.root, not a.off)
    say("Released: updates are possible again" if a.off else "Frozen: this job keeps its version of the template")
    return 0


def new_job(job, a) -> int:
    from osd import jobs
    target = jobs.new_job(a.path)
    say(f"Job made: {target}\nNext: run setup.ps1 there, then fill job\\brief.md and job\\model.py")
    return 0


def sync_sdt(job, a) -> int:
    import subprocess
    script = paths.ROOT / "tools" / "sync_sdt.py"
    if not script.exists():
        raise JobError("sync-sdt is run from the master template")
    return subprocess.call([sys.executable, str(script), "--copy" if a.copy else "--check"])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="osd", description="Linear analysis in OpenSees and design to NSCP 2015")
    sub = p.add_subparsers(dest="command", metavar="command")

    def add(name, run, text, *options):
        q = sub.add_parser(name, help=text, description=text)
        for flags, kw in options:
            q.add_argument(*flags, **kw)
        q.set_defaults(run=run)

    yes = {"action": "store_true"}
    quiet = (("--quiet",), {**yes, "help": "only the outcome"})
    add("doctor", doctor, "is everything installed")
    add("check", check, "check the model without analysing it")
    add("analyze", analyze, "analyse; periods, base shears, equilibrium")
    add("irregularity", irregularity, "NSCP Tables 208-9 and 208-10 and what follows from them")
    add("design", design, "design all members with their present sizes", quiet)
    _more(add, yes)
    add("etabs", etabs, "write the same model for ETABS (verification only)",
        (("--analyse",), {**yes, "help": "run it there too and keep the results"}))
    add("compare", compare, "OpenSees against the ETABS run")
    add("update", update, "what a newer template would change",
        (("--apply",), {**yes, "help": "take the newer template and list the results that change"}),
        (("--discard-edits",), {**yes, "help": "replace template files edited in this job"}),
        (("--no-results",), {**yes, "help": "do not calculate before and after"}))
    add("freeze", freeze, "keep this version of the template", (("--off",), {**yes, "help": "release it"}))
    add("new-job", new_job, "make a job folder (from the master)", (("path",), {}))
    add("sync-sdt", sync_sdt, "compare the design code with sdt (from the master)",
        (("--copy",), {**yes, "help": "copy it again"}))
    return p


def _more(add, yes) -> None:
    """The commands of the later phases."""


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = parser()
    a = p.parse_args(argv)
    if not a.command:
        p.print_help()
        return 0
    start = time.perf_counter()
    try:
        from osd.jobs import notice
        line = notice()
        if line and a.command not in ("update", "freeze"):
            say(line)
        code = a.run(Job(), a)
    except (JobError, FileNotFoundError, ValueError) as error:
        say(f"STOPPED: {error}")
        return STOPPED
    say(f"{a.command}: {'done' if code == 0 else 'something does not pass'} ({time.perf_counter() - start:.0f} s)")
    return code


if __name__ == "__main__":
    sys.exit(main())
