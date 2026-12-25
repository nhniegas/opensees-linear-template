"""``osd loop``: resize the members until they pass, then read the irregularities of the final sizes.

``run_loop`` changes nothing in the job. ``write_proposal`` writes what it found, and
``accept_sizes`` (``osd accept-sizes``) puts the proposed sizes into ``sizes.yaml``.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import os
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from etabs_api.workflows.design_loop import run_design_loop, stuck_by_kind
from utilities.ordering import natural_key

from osd.analysis.run import analyze
from osd.design.members import DesignOptions
from osd.irregularity.check import Irregularity, check_irregularity
from osd.irregularity.seismic_factors import redundancy, torsion_amplification
from osd.loop.bench import OpenSeesBench
from osd.loop.settings import LoopOptions, read_options
from osd.loop.sizes import accept_sizes, concrete_volume, member_sizes, steel_weight  # noqa: F401 - accept_sizes is used from here
from osd.loop.steel import by_size, resize_steel, stiffen_steel
from osd.results.drift import DriftOptions, drift_text

SAME = 0.005             # Ax and rho closer than this are the same


@dataclass
class LoopResult:
    title: str
    status: str                                    # "converged", "not converged", "drift not met", "factors not settled"
    iterations: int
    changes: list                                  # sdt Change: member, old, new, reason
    before: dict[str, str]
    after: dict[str, str]
    volume_before: dict[str, float]
    volume_after: dict[str, float]
    failing: dict[str, str]                        # member -> what fails
    stuck: dict[str, str]                          # members no size fixes -> why
    beams: pd.DataFrame
    columns: pd.DataFrame | None
    drift: object = None                           # sdt DriftReport of the final sizes
    drift_failures: list[str] = field(default_factory=list)
    drift_note: str = ""
    drift_stuck: list[str] = field(default_factory=list)
    walls: list = field(default_factory=list)      # (wall, special, legs, StoryDesign)
    wall_note: str = ""
    wall_stuck: list[str] = field(default_factory=list)
    irregularity: Irregularity | None = None
    ax: dict = field(default_factory=dict)         # applied: direction -> story -> Ax
    rho: dict = field(default_factory=dict)        # sdt Rho in X and Y
    rho_used: float = 1.0
    irregularity_rounds: int = 0
    notes: list[str] = field(default_factory=list)
    analysis: object = None                        # of the final sizes
    bench: OpenSeesBench | None = None
    steel: object = None                           # osd.steel.members.SteelDesign of the final sizes
    tonnes_before: dict[str, float] = field(default_factory=dict)
    tonnes_after: dict[str, float] = field(default_factory=dict)

    @property
    def resized(self) -> dict[str, tuple[str, str]]:
        return {n: (self.before[n], s) for n, s in sorted(self.after.items(), key=lambda x: natural_key(x[0]))
                if self.before[n] != s}

    @property
    def passed(self) -> bool:
        return self.status == "converged" and not self.failing and not self.drift_failures


def run_loop(build, settings, design: DesignOptions | None = None, drift: DriftOptions | None = None, options=None,
             sizes: dict[str, str] | None = None, log_path=None, combos: list[str] | None = None, progress=None,
             verbose: bool = True) -> LoopResult:
    """The whole loop. ``build(sizes) -> Building`` and ``settings`` are those of ``job/model.py``;
    ``options``: ``LoopOptions``, a dict or a ``loop.yaml`` path."""
    options = options if isinstance(options, LoopOptions) else read_options(options)
    design = design or DesignOptions()
    log_path = str(log_path or os.devnull)
    if log_path != os.devnull:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"Design loop, started {dt.datetime.now():%Y-%m-%d %H:%M}\n", "utf-8")
    bench = OpenSeesBench(build, settings, design, drift, options, log_path, sizes, combos, progress, verbose)
    before, volume, tonnes = member_sizes(bench.building), concrete_volume(bench.building), steel_weight(bench.building)
    bench.log(f"Combinations: {len(bench.settings.combos)} for strength")

    given, grown = options.values["steel"], set()
    summary = _sizes(bench, given, grown, True)
    iterations, changes, notes = summary["iterations"], list(summary["changes"]), []
    drift_note, wall_note = summary["drift_note"], summary["wall_note"]
    stuck, drift_stuck, wall_stuck = dict(summary["stuck"]), set(summary["drift_stuck"]), set(summary["wall_stuck"])

    # ---- the irregularity of the final sizes ----
    rounds, status, irregular, ax, rho = 0, summary["status"], None, {}, {}
    asked = design.rho
    while True:
        if bench.stale:                                  # the loop stopped on a change: the results follow it
            bench.solve()
        bench.stage = f"Irregularity of the sizes after iteration {iterations}"
        bench.show("Irregularity, Ax and rho")
        plain = bench.analysis                           # Ax is read with the 5 % eccentricity itself
        if bench.run_settings.amplify:
            plain = analyze(bench.building, replace(bench.run_settings, amplify={}))
        irregular = check_irregularity(plain, summary["columns"])
        ax = torsion_amplification(plain) if settings.seismic else {}
        rho = redundancy(plain, options.system) if settings.seismic else {}
        wanted = max([asked, *(r.rho for r in rho.values())])
        same = _same(ax, bench.run_settings.amplify) and abs(wanted - bench.design.rho) <= SAME
        bench.log("")
        bench.log(f"##### Irregularity, Ax and rho of these sizes (round {rounds}) #####")
        bench.log("  irregular: " + (", ".join(irregular.irregular) or "none of the types computed"))
        bench.log("  Ax: " + (_ax_text(ax) or "1.0 at every story"))
        bench.log("  rho: " + ", ".join(f"{d} {r.rho:.3f}" for d, r in rho.items()))
        if same:
            break
        if rounds >= options.irregularity_rounds or status != "converged":
            why = "the loop did not converge" if status != "converged" else f"{rounds} rounds were used"
            notes.append(f"Ax or rho of the final sizes are not those of the design forces ({why}): "
                         f"needed {_ax_text(ax) or 'Ax 1.0'}, rho {wanted:.3f}; used "
                         f"{_ax_text(bench.run_settings.amplify) or 'Ax 1.0'}, rho {bench.design.rho:.3f}.")
            if status == "converged":
                status = "factors not settled"
            break
        rounds += 1
        bench.log("  these change the forces: every member is checked again")
        bench.change_settings(replace(bench.run_settings, amplify=ax), replace(bench.design, rho=wanted))
        bench.without_shrinking()
        summary = _sizes(bench, given, grown, False)
        status = summary["status"]
        iterations += summary["iterations"]
        changes += summary["changes"]
        stuck.update(summary["stuck"])
        drift_note, wall_note = summary["drift_note"] or drift_note, summary["wall_note"] or wall_note
        drift_stuck |= set(summary["drift_stuck"])
        wall_stuck |= set(summary["wall_stuck"])

    report = failed = None
    if settings.seismic:
        from etabs_api.workflows.drift_check import failures

        bench.stage = "Drift of the final sizes"
        report = bench.drift_report()
        failed = [f"{level}: {finding.text}" for level, finding in failures(report)] if report else []
        bench.log("")
        bench.log("Drift of the final sizes: " + ("not checked, the building has no columns" if report is None else
                                                  "every check passes" if not failed else "FAILS"))
        for text in failed:
            bench.log("  " + text)
    for r in rho.values():
        if r.over_smrf:
            notes.append(f"rho in {r.direction} is over 1.25 for a special moment frame: more bays are needed "
                         "(NSCP 208.6.1).")
    failing = {n: failure(n, summary["beams"], summary["columns"]) for n in summary["failing"]}
    steel = bench.design_steel() if steel_weight(bench.building) else None
    if steel is not None:
        for n, why in steel.failing.items():
            failing[n] = why
            stuck.setdefault(n, "a larger section does not cure it: brace it, or change the frame" if by_size(steel.checks[n]) else
                             "no section of its list in loop.yaml passes" if summary["listed"].get(n)
                             else "loop.yaml has no steel sections for it to take")
    return LoopResult(
        bench.building.title, status, iterations, changes, before, member_sizes(bench.building), volume,
        concrete_volume(bench.building), failing, {n: t for n, t in stuck.items() if n in failing}, summary["beams"],
        summary["columns"], report, failed or [], drift_note, sorted(drift_stuck, key=natural_key), summary["walls"],
        wall_note, sorted(wall_stuck), irregular, dict(bench.run_settings.amplify), rho, bench.design.rho, rounds,
        notes, bench.analysis, bench, steel, tonnes, steel_weight(bench.building))


def _sizes(bench, given: dict, grown: set[str], shrink: bool) -> dict:
    """The steel members to their lightest sections, sdt's loop for the concrete ones, and again until neither changes the other.
    A steel member that grew never gets smaller, and after the first turn none does."""
    if not steel_weight(bench.building):
        return {**run_design_loop(bench), "listed": {}}
    out, listed = None, {}
    for turn in range(int(given["rounds"]) + 1):
        changes, listed, settled = resize_steel(bench, given, grown, shrink and turn == 0)
        while bench.settings.resize_for_drift and (stiffer := stiffen_steel(bench, given, grown)):       # larger beams ask for larger columns: checked again
            more, listed, settled = resize_steel(bench, given, grown, False)
            changes += stiffer + more
        if out is not None:
            out["changes"] += changes
            if not changes:
                return {**out, "listed": listed}
            if turn == int(given["rounds"]):
                break
        new = run_design_loop(bench)
        if out is not None:
            new["iterations"] += out["iterations"]
            new["changes"] = out["changes"] + new["changes"]
            new["stuck"] = {**{n: t for n, t in out["stuck"].items() if n in new["failing"]}, **new["stuck"]}
        else:
            new["changes"] = changes + new["changes"]
        out = new
        if out["status"] != "converged" or (not settled and turn):
            break
    if out["status"] == "converged":
        out["status"] = "not converged"
        bench.log("  steel and concrete sizes still change each other: raise steel.rounds in loop.yaml")
    return {**out, "listed": listed}


def _same(a: dict, b: dict) -> bool:
    flat = [{(d, s): v for d, by in x.items() for s, v in by.items()} for x in (a, b)]
    return all(abs(flat[0].get(k, 1.0) - flat[1].get(k, 1.0)) <= SAME for k in {*flat[0], *flat[1]})


def _ax_text(ax: dict) -> str:
    return ", ".join(f"Ax {v:.3f} ({s} {d})" for d, by in ax.items() for s, v in by.items())


# ---- what the design tables say ----
def failure(name: str, beams: pd.DataFrame, columns: pd.DataFrame | None) -> str:
    """The checks a member fails, in the words of its design table."""
    found: list[str] = []
    for table, status in ((beams, "Design_Status"), (columns, "Design_Status_Reason")):
        if table is None:
            continue
        rows = table.loc[(table["UniqueName"].astype(str) == name).to_numpy()]
        for text in rows[status].astype(str) if len(rows) else ():
            found += [t.strip() for t in text.split(";") if t.strip() not in ("OK", "PASS", "FAIL", "nan", "None", "")]
    return "; ".join(dict.fromkeys(found)) or "fails"


def member_ratios(beams: pd.DataFrame, columns: pd.DataFrame | None) -> dict[str, dict[str, float]]:
    """The ratios (demand / limit) that decide a size, member -> check -> ratio."""
    from etabs_api.workflows.design_loop import SMRF_RHO_LIMIT, _beam_rho, _tension_controlled_rho
    from design.concrete.beams.supports import smrf_applies

    out: dict[str, dict[str, float]] = {}
    for name, rows in beams.groupby("UniqueName"):
        top = rows.iloc[0]
        fc, limit = float(top["f'c"]), _tension_controlled_rho(float(top["f'c"]), float(top["fy"]))
        if smrf_applies(top):
            limit = min(limit, SMRF_RHO_LIMIT)
        d = float(top["Depth"]) - float(top.get("cc", 40) or 40) - 30.0
        capacity = 0.75 * (0.17 + 0.66) * math.sqrt(fc) * float(top["Width"]) * d / 1e3
        shear = max(float(top.get(k, 0) or 0) for k in ("Vu_left", "Vu_right", "Vu_mid_2h"))
        out[str(name)] = {"flexure": max(_beam_rho(r, z) for _, r in rows.iterrows()
                                         for z in ("left", "mid", "right")) / limit, "shear": shear / capacity,
                          "deflection": float(pd.to_numeric(rows["Defl_ratio"], errors="coerce").max())}
    if columns is not None:
        fields = {"flexure": "Flexure_Utilization", "shear": "Shear_Utilization", "joint X": "Joint_Shear_Utilization_X",
                  "joint Y": "Joint_Shear_Utilization_Y"}
        frame = pd.DataFrame({k: pd.to_numeric(columns[c], errors="coerce") for k, c in fields.items()})
        for axis in "XY":
            frame[f"strong column {axis}"] = 1.2 / pd.to_numeric(columns[f"BCC_Ratio_{axis}"], errors="coerce")
        for name, row in frame.groupby(columns["UniqueName"].astype(str).to_numpy()).max().iterrows():
            out[name] = {k: float(v) for k, v in row.items() if v == v}
    return out


# ---- files ----
def _names(names, most: int = 12) -> str:
    names = sorted(names, key=natural_key)
    return ", ".join(names[:most]) + (f", ... ({len(names)} in all)" if len(names) > most else "")


def result_text(r: LoopResult) -> str:
    """The result to read, in Markdown."""
    groups: dict[tuple[str, str], list[str]] = {}
    for name, pair in r.resized.items():
        groups.setdefault(pair, []).append(name)
    v0, v1 = r.volume_before, r.volume_after
    beams = r.beams["UniqueName"].nunique() if len(r.beams) else 0
    columns = r.columns["UniqueName"].nunique() if r.columns is not None else 0
    column_names = set(r.columns["UniqueName"].astype(str)) if r.columns is not None else set()
    bad = sum(n in column_names for n in r.failing)
    bad_beams = len(r.failing) - bad - (len(r.steel.failing) if r.steel is not None else 0)
    lines = [f"# Design loop: {r.title}", "",
             "These sizes are a proposal. `osd accept-sizes` writes them to `sizes.yaml`.", "",
             "| | |", "|---|---|",
             f"| Status | {r.status} after {r.iterations} iterations |",
             f"| Beams | {beams} designed, {bad_beams} failing |",
             f"| Columns | {columns} designed, {bad} failing |",
             f"| Section changes | {len(r.changes)} in all; {len(r.resized)} members end with another size |",
             f"| Drift of the final sizes | {'not checked' if r.drift is None else 'FAILS' if r.drift_failures else 'every check passes'}"
             f"{f' ({r.drift_note})' if r.drift_note else ''} |",
             f"| Walls | {r.wall_note or 'not designed in the loop'} |",
             f"| Concrete | {sum(v0.values()):.1f} m3 before, {sum(v1.values()):.1f} m3 after ("
             + ", ".join(f"{k} {v0[k]:.1f} to {v1[k]:.1f}" for k in v0 if v0[k] or v1[k]) + "), joint to joint |",
             *([f"| Steel members | {len(r.steel.table)} designed, {len(r.steel.failing)} failing; "
                f"{sum(r.tonnes_before.values()):.2f} t before, {sum(r.tonnes_after.values()):.2f} t after, without connections |"]
               if r.steel is not None else []),
             f"| Ax and rho used | {_ax_text(r.ax) or 'Ax 1.0'}; rho {r.rho_used:.3f} |", ""]
    if r.notes:
        lines += ["## To decide", "", *(f"- {n}" for n in r.notes), ""]
    if r.failing:
        lines += ["## Members still failing", ""]
        for kind, names in stuck_by_kind(r.stuck).items():
            lines.append(f"- A larger size does not help ({kind}): {_names(names, 60)}")
        lines += ["", "| Member | Size | What fails | Why the loop stopped |", "|---|---|---|---|"]
        lines += [f"| {n} | {r.after[n]} | {why} | {r.stuck.get(n, 'the limit of iterations')} |"
                  for n, why in r.failing.items()]
        lines.append("")
    if r.drift_failures:
        lines += ["## Drift that fails", "", *(f"- {t}" for t in r.drift_failures), ""]
        if r.drift_stuck:
            lines += [f"At their largest size: {_names(r.drift_stuck, 60)}", ""]
    if r.wall_stuck:
        lines += ["## Walls at their largest thickness", "", _names(r.wall_stuck, 60), ""]
    lines += ["## Sizes before and after", "", "| Before | After | Members |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {_names(names)} |" for (a, b), names in sorted(groups.items())]
    if not groups:
        lines.append("| | | no member changed |")
    reasons = Counter(c.reason.split(" (")[0] if c.reason.startswith(("grow for drift", "lightest", "the heaviest")) else c.reason for c in r.changes)
    kinds: Counter = Counter()
    for reason, n in reasons.items():
        kinds["same size as another member of its line, or not smaller than the column above"
              if reason.startswith(("same beam line", "not smaller")) else reason] += n
    lines += ["", "## Why sizes changed", "", "| Reason | Changes |", "|---|---|"]
    lines += [f"| {k} | {n} |" for k, n in kinds.most_common()]
    if r.irregularity is not None:
        lines += ["", "## Irregularity of the final sizes", "",
                  "An irregularity does not resize a member: it is a decision on the layout.", "",
                  "```", r.irregularity.text().strip(), "```"]
    if r.drift is not None:
        lines += ["", "## Drift", "", "```", drift_text(r.drift).strip(), "```"]
    return "\n".join(lines) + "\n"


def write_proposal(result: LoopResult, folder) -> dict[str, Path]:
    """``sizes_proposed.yaml``, ``loop_result.md`` and ``loop_changes.csv`` / ``.xlsx`` in ``folder``."""
    from osd.loop.sizes import _key

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {"sizes": folder / "sizes_proposed.yaml", "text": folder / "loop_result.md",
           "changes": folder / "loop_changes.csv", "workbook": folder / "loop_changes.xlsx"}
    head = [f"# Proposed by the design loop on {dt.datetime.now():%Y-%m-%d %H:%M}. Read loop_result.md first;",
            "# `osd accept-sizes` writes these sizes to sizes.yaml.",
            f"status: {result.status}",
            f"iterations: {result.iterations}",
            "failing: [" + ", ".join(_key(n) for n in result.failing) + "]",
            f"drift_passes: {'null' if result.drift is None else str(not result.drift_failures).lower()}", "sizes:"]
    resized = result.resized
    order = sorted(result.after, key=natural_key)
    out["sizes"].write_text("\n".join(head + [
        f"  {_key(n)}: {result.after[n]}" + (f"    # was {resized[n][0]}" if n in resized else "") for n in order]) + "\n",
        "utf-8", newline="\n")
    out["text"].write_text(result_text(result), "utf-8", newline="\n")
    with open(out["changes"], "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["No.", "Member", "From", "To", "Reason"])
        writer.writerows([k, c.member, c.old, c.new, c.reason] for k, c in enumerate(result.changes, 1))
    ratios = member_ratios(result.beams, result.columns) if len(result.beams) else {}
    if result.steel is not None:
        ratios |= {n: {k: v[0] for k, v in c.ratios.items()} for n, c in result.steel.checks.items()}
    sizes = pd.DataFrame([{"Member": n, "Before": result.before[n], "After": result.after[n],
                           "Changed": "yes" if n in resized else "", "Governing check": max(q, key=q.get) if q else "",
                           "Ratio": round(max(q.values()), 3) if q else None, "Fails": result.failing.get(n, "")}
                          for n in order for q in [{k: v for k, v in ratios.get(n, {}).items() if v == v}]])
    steps = pd.DataFrame([{"Member": c.member, "From": c.old, "To": c.new, "Reason": c.reason} for c in result.changes],
                         columns=["Member", "From", "To", "Reason"])
    with pd.ExcelWriter(out["workbook"], engine="openpyxl") as book:
        for name, table in (("Sizes", sizes), ("Changes", steps)):
            table.to_excel(book, sheet_name=name, index=False)
            sheet = book.sheets[name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                width = max(len(str(c.value)) for c in column if c.value is not None)
                sheet.column_dimensions[column[0].column_letter].width = min(width + 2, 70)
    return out
