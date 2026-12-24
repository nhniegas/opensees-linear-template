"""One option of ``job/batch.yaml``, calculated as the job itself is: its criteria, Ax, rho and design."""
from __future__ import annotations

from dataclasses import replace


def evaluate_job(changes: dict, root: str, design: bool = True, log=print) -> dict:
    from osd.batch.options import apply, check
    from osd.batch.worker import summary
    from osd.job import Job

    check("", changes)
    job = Job(root)
    criteria, options = job.criteria(), job.design_options()
    building, criteria.settings = apply(job.building(log=log), criteria.settings, changes)
    given = dict(changes.get("design") or {})
    if "rho" in given:
        criteria.rho = float(given.pop("rho"))
    if "spectrum_ratio" in (changes.get("analysis") or {}):
        criteria.spectrum_ratio = criteria.settings.spectrum_ratio
    options = replace(options, **given)
    run = (job.calculate if design else job.analyse)(building, log, criteria=criteria, options=options)
    return summary(run.analysis, run.design)
