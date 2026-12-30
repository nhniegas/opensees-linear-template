"""``osd <command>``: everything a job does. Without a command: the list."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from osd import paths
from osd.job import Job, JobError

FAILED = 1            # the run is complete and something in it does not pass
STOPPED = 2           # the command could not be done
IN_REPORT = ("model", "drift", "wind drift", "shear")      # with the modes and the design ratios; the rest stays in views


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
    for name, table in (("beams", d.beams), ("columns", d.columns), ("joints", d.joints), ("slabs", d.slabs.table),
                        ("walls", d.wall_design.table), ("steel", d.steel and d.steel.table), ("steel_end_forces", d.steel and d.steel.end_forces),
                        ("steel_joints", d.steel and d.steel.joints), ("steel_connections", d.steel and d.steel.connections),
                        ("steel_brace_lines", d.steel and d.steel.lines), ("steel_stability", d.steel and d.steel.stability and d.steel.stability.table)):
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
    if d.steel is not None:
        out += [f"steel {run.analysis.building.frames[n].called} {n} {d.steel.demands[n].section}: {why}" for n, why in d.steel.failing.items()]
    return out


def design(job, a) -> int:
    run, code = _design(job, a)
    return FAILED if _outcome(job, run) or code else 0


def _outcome(job, run) -> bool:
    """Say what passes and what does not. True when something fails."""
    from osd.job import open_items
    bad, others = failing(run), open_items(run)
    n = len(run.design.beams["UniqueName"].unique()) if run.design.beams is not None and len(run.design.beams) else 0
    m = len(run.design.columns["UniqueName"].unique()) if run.design.columns is not None and len(run.design.columns) else 0
    steel = f" of concrete and {len(run.design.steel.table)} steel members" if run.design.steel is not None else ""
    say(f"{n} beams and {m} columns{steel} designed, {len(bad)} do not pass")
    slabs, walls = run.design.slabs.designs, run.design.wall_design.designs
    if slabs or walls:
        say(f"{len(slabs)} slab panels and {len(walls)} wall stories designed")
    for line in [*bad, *others]:
        say("  " + line)
    for note in run.notes:
        say(note)
    if run.design.steel is not None:
        for note in run.design.steel.notes:
            say(f"Steel: {note}")
    if run.irregularity:
        for x in run.irregularity.irregular:
            say(f"IRREGULAR - {x}")
        for x in run.irregularity.to_judge:
            say(f"For the engineer to judge - {x}")
    say(f"Tables, irregularity and drift: {job.output / 'results'}")
    return bool(bad or others)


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
    from osd.analysis.run import analyze as run_analysis
    from osd.etabs.compare import compare_with
    data = job.output / "etabs" / "etabs_cases.pkl"
    if not data.exists():
        raise JobError("No ETABS results yet: osd etabs --analyse")
    # the ETABS model has the accidental torsion without Ax: the same loads here
    return compare_with(run_analysis(job.building(log=say), job.criteria().settings, say), data, job.output / "etabs", say)


def loop(job, a) -> int:
    """Resize until every member passes. The job's sizes are not touched: the result is a proposal."""
    from osd.loop.run import result_text, run_loop, write_proposal
    c, given = job.criteria(), {**job.yaml("loop.yaml")}
    given.setdefault("redundancy_system", c.system)
    settings, options = c.settings, job.design_options()
    if c.spectrum_ratio:
        settings.spectrum_ratio = c.spectrum_ratio
    if c.rho is not None:
        from dataclasses import replace
        options = replace(options, rho=c.rho)
    folder = job.output / "loop"
    r = run_loop(job.model().build, settings, options, c.drift, given, job.sizes(), job.output / "logs" / "loop.log",
                 verbose=not a.quiet)
    files = write_proposal(r, folder)
    _keep_loop(r, folder / "loop.json")
    say(result_text(r))
    say(f"Proposal: {files['sizes']}\nRead it, then: osd accept-sizes")
    return 0 if r.passed else FAILED


def _keep_loop(r, path: Path) -> None:
    """What the report says about the loop."""
    import json
    path.write_text(json.dumps({
        "status": r.status, "iterations": r.iterations, "failing": r.failing, "after": r.after,
        "changes": [{"member": c.member, "old": c.old, "new": c.new, "reason": c.reason} for c in r.changes]},
        indent=1), "utf-8", newline="\n")


def _kept_loop(job) -> dict | None:
    """The last loop, when the sizes in use are the ones it proposed."""
    import json
    from types import SimpleNamespace
    path, sizes = job.output / "loop" / "loop.json", job.sizes()
    data = json.loads(path.read_text("utf-8")) if path.exists() else None
    if not data or any(sizes.get(n) != s for n, s in data["after"].items()):
        return None
    return {**data, "changes": [SimpleNamespace(**c) for c in data["changes"]]}


def accept_sizes(job, a) -> int:
    from osd.loop.sizes import accept_sizes as accept
    proposal = job.output / "loop" / "sizes_proposed.yaml"
    if not proposal.exists():
        raise JobError("No proposal yet: osd loop")
    changed = accept(proposal, job.sizes_file, a.force)
    for name, (old, new) in changed.items():
        say(f"  {name}: {old or '(as in model.py)'} -> {new}")
    say(f"{len(changed)} sizes written to {job.sizes_file}" if changed else "The job has these sizes already")
    return 0


def _views(job, run, interactive: bool = True) -> list:
    from osd.viz.views import write_views
    return write_views(run.analysis, run.design, job.output / "views", run.options, interactive=interactive, log=say)


def view(job, a) -> int:
    run = job.calculate(log=say) if a.design else job.analyse(log=say)
    out = _views(job, run)
    say(f"{len(out)} views: {job.output / 'views' / 'index.html'}")
    return 0


def _held(job, project: dict) -> list[dict]:
    """What is on hold: named in project.yaml, in holds.yaml, and marked HOLD in the other yaml files."""
    return [*(project.get("holds") or []), *(
        {"item": h.get("covers") or f"{h.get('member', '')} {h.get('check', '')}".strip(), "where": h.get("member", ""),
         "detail": h["reason"]} for h in [*job.holds(), *job.unconfirmed()])]


def review(job, a) -> int:
    """The whole model, its results and its design in one HTML file, with the engineer's marks."""
    from osd.review.marks import FILE, marks_text, read_marks
    marks = read_marks(job.folder / FILE)
    if a.marks:
        say(marks_text(marks))
        return 0
    from osd.drawings.draw import load_options
    from osd.review import write_review
    if a.analysis:
        run, code = job.analyse(log=say), 0
    else:
        run, code = _design(job, a)
    path = write_review(job.output / "review" / "review.html", run.analysis, run.design, run.options, run.irregularity, run.drift,
                        job.project().get("title") or run.analysis.building.title, _held(job, job.project()), marks, run.notes, say,
                        load_options(job.yaml("drawings.yaml"))["inner_ties"])
    known = {*run.analysis.building.frames, *run.analysis.building.walls}
    for m in marks:
        if m["member"] not in known:
            say(f"[WARN] {FILE}: {m['member']} is no longer in the model")
    say(f"Review: {path}")
    if a.open:
        import webbrowser
        webbrowser.open(path.as_uri())
    bad = False if a.analysis else _outcome(job, run)
    return FAILED if bad or code else 0


def _report(job, run, views) -> None:
    from osd.report.calcs import write_calculations
    from osd.report.tables import write_workbook
    from osd.report.word import to_pdf, write_report
    r, project = run, job.project()
    project["holds"] = _held(job, project)
    title, folder = project.get("title", ""), job.output / "report"
    w, s = r.design.wall_design, r.design.slabs
    files = write_calculations(r.design, r.options, job.output / "calcs", title,
                               walls=(w.designs, lambda wall: w.inputs[wall.number]) if w.designs else None,
                               slabs=(s.designs, s.options) if s.designs else None, log=say,
                               building=r.analysis.building)
    write_workbook(folder / "results", title, r.analysis, r.design, r.irregularity, r.drift, r.options.smrf, project["holds"])
    docx = write_report(project, r.analysis, r.design, r.irregularity, r.drift,
                        [(v.file, v.caption) for v in views if Path(v.file).stem in IN_REPORT or Path(v.file).stem.startswith(("mode ", "ratios "))], folder / "report",
                        None, _kept_loop(job), r.options, r.rho, files)
    try:
        say(f"Report: {to_pdf(docx)}")
    except Exception as error:            # Word is not on every PC: the .docx is complete without it
        say(f"[WARN] {docx} is written, but Word did not make the PDF: {error}")


def report(job, a) -> int:
    run, code = _design(job, a)
    _report(job, run, _views(job, run, interactive=False))
    return FAILED if _outcome(job, run) or code else 0


def _draw(job, run, kind: str) -> int:
    from osd.drawings import SubmittalRefused
    from osd.drawings import draw as make
    from osd.job import open_items
    project, options = job.project(), job.yaml("drawings.yaml")
    unconfirmed = job.unconfirmed()       # listed on the check print; printed as HOLD on a submittal
    options["project"] = options.get("project") or project.get("title", "")
    try:
        done = make(run.analysis.building, run.design, options, job.output / "drawings" / kind, kind,
                    [*open_items(run), *(f"{h['covers']}: {h['reason']}" for h in unconfirmed)],
                    [*job.holds(), *unconfirmed], log=say)
    except SubmittalRefused as refused:
        say(f"[FAIL] Submittal refused: {refused}")
        say("Settle these, or record a HOLD in job\\holds.yaml on the engineer's word")
        return FAILED
    for text in done.messages:
        say(text)
    for text in done.problems:
        say(f"[WARN] {text}")
    say(f"{len(done.sheets)} sheets, {len(done.issues)} open items: {done.pdf}")
    return 0


def draw(job, a) -> int:
    run, code = _design(job, a)
    kind = "submittal" if a.submittal else "checkprint"
    if code and a.submittal:
        say("[FAIL] Submittal refused: the analysis checks above do not pass")
        return FAILED
    return _draw(job, run, kind)


def run_all(job, a) -> int:
    """check, analyse, design, irregularity, views, report and the check print. The loop is separate: it changes sizes."""
    from osd.model.check import check_model
    if _checks(check_model(job.building(log=say))):
        say("The model does not pass its checks: nothing was calculated")
        return FAILED
    run, code = _design(job, a)
    bad = _outcome(job, run)
    _report(job, run, _views(job, run))
    code = _draw(job, run, "checkprint") or code
    return FAILED if bad or code else 0


def batch(job, a) -> int:
    from osd.batch.job import evaluate_job
    from osd.batch.options import load_options
    from osd.batch.runner import run_batch
    path = job.folder / "batch.yaml"
    if not path.exists():
        raise JobError("job/batch.yaml is missing: it lists the options to compare")
    data = load_options(path)
    folder = job.output / "batch"
    done = run_batch(data["options"], evaluate_job, folder, data["workers"],
                     context={"root": str(job.root), "design": data["design"]}, log=say)
    from osd.batch.runner import comparison
    say(comparison(done).drop(columns=["Error"]).set_index("Option").T.to_string())
    say(f"Comparison: {folder / 'comparison.xlsx'}")
    return 0 if all(o.ok for o in done) else FAILED


def update(job, a) -> int:
    from osd import jobs
    p = jobs.plan(job.root, a.to)
    say(f"This job is on version {p['from']}" + (" and is frozen" if p["frozen"] else "") + f"; compared with {p['to']}")
    if p["from"] == p["to"]:
        say("Nothing to change")
        return 0
    for line in p["log"]:
        say("  " + line)
    if a.apply and p["frozen"]:
        raise JobError("This job is frozen (osd freeze --off releases it)")
    if not a.no_results:
        say("Calculating the job with both versions, on copies")
        changes = jobs.preview(job.root, p)
        say(f"{len(changes)} results change by more than 0.5 %" if changes else "No result changes by more than 0.5 %")
        for line in changes:
            say("  " + line)
    if not a.apply:
        say("The job was not changed. To take that version: osd update --apply" + (f" --to {a.to}" if a.to else ""))
        return 0
    jobs.take(job.root, p)
    say(f"This job is on version {p['to']} now. The files in output are still those of {p['from']}: osd run makes them again")
    return 0


def freeze(job, a) -> int:
    from osd import jobs
    jobs.freeze(job.root, not a.off)
    say("Released: updates are possible again" if a.off else "Frozen: this job keeps its version of the template")
    return 0


def new_job(job, a) -> int:
    from osd import jobs
    target = jobs.new_job(a.path)
    say(f"Job made: {target}\nIt is fixed to version {jobs.read_lock(target)['version']} of the template."
        "\nNext: fill job\\brief.md and job\\model.py there")
    return 0


def release(job, a) -> int:
    from osd import jobs
    folder, new = jobs.release(restore=a.restore)
    say(f"Released: {folder}" if new else f"This version is released already: {folder}")
    say(f"Released versions: {', '.join(jobs.versions(paths.CODE))}")
    jobs.python_of(paths.CODE, folder)
    return 0


def link(job, a) -> int:
    from osd import jobs
    say(f"The job uses version {jobs.link(a.path)} in {paths.CODE}")
    return 0


def archive(job, a) -> int:
    from osd import jobs
    why = jobs.stale(job.root)
    if why and not a.force:
        say(f"[FAIL] Not archived: {why}. Calculate again (osd run), or osd archive --force")
        return FAILED
    path = jobs.archive(job.root)
    say(f"{path} ({path.stat().st_size / 1e6:.0f} MB)" + (f"\n[WARN] {why}" if why else ""))
    return 0


def sync_sdt(job, a) -> int:
    import subprocess
    script = paths.CODE / "tools" / "sync_sdt.py"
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
    add("loop", loop, "resize the members until they pass; proposes sizes", quiet)
    add("accept-sizes", accept_sizes, "take the sizes the loop proposed (on the engineer's word)",
        (("--force",), {**yes, "help": "also when the loop did not converge"}))
    add("view", view, "pictures and the 3D model", (("--design",), {**yes, "help": "with the design ratios"}))
    add("review", review, "one HTML file to go through the whole model, its results and its design", quiet,
        (("--analysis",), {**yes, "help": "the analysis only, without designing the members"}),
        (("--open",), {**yes, "help": "open it in the browser"}),
        (("--marks",), {**yes, "help": "only list the marks saved in job/review_marks.json"}))
    add("report", report, "calculation sheets, workbook and the Word report", quiet)
    add("draw", draw, "plans and schedules on sheets: the check print", quiet,
        (("--checkprint",), {**yes, "help": "stamped FOR CHECKING, open items clouded (the default)"}),
        (("--submittal",), {**yes, "help": "clean sheets as DWG and PDF; refused while a check fails without a HOLD"}))
    add("run", run_all, "check, design, views, report and check print", quiet)
    add("batch", batch, "calculate the options of batch.yaml side by side")
    add("etabs", etabs, "write the same model for ETABS (verification only)",
        (("--analyse",), {**yes, "help": "run it there too and keep the results"}))
    add("compare", compare, "OpenSees against the ETABS run")
    add("update", update, "what a newer version of the template would change in the results",
        (("--apply",), {**yes, "help": "take that version"}),
        (("--to",), {"metavar": "VERSION", "help": "another released version than the newest, also an older one"}),
        (("--no-results",), {**yes, "help": "do not calculate with both versions"}))
    add("freeze", freeze, "keep this version of the template", (("--off",), {**yes, "help": "release it"}))
    add("archive", archive, "one zip of the job, its results and its template version, for a submittal",
        (("--force",), {**yes, "help": "also when the results are not up to date"}))
    add("new-job", new_job, "make a job folder (from the master)", (("path",), {}))
    add("release", release, "keep the committed template as a version for jobs (from the master)",
        (("--restore",), {"metavar": "COMMIT", "help": "make the version of this commit again (job.lock names it)"}))
    add("link", link, "point a job at this folder after it was moved (from the master)", (("path",), {}))
    add("sync-sdt", sync_sdt, "compare the design code with sdt (from the master)",
        (("--copy",), {**yes, "help": "copy it again"}))
    return p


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
        from osd.jobs import notice, verify
        verify()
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
