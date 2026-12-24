"""Runs options in processes of their own and writes the comparison.

OpenSees holds one model per process, so an option cannot share a process with another that runs
at the same time. A new process for each option also gives its memory back when it ends, and one
that crashes takes nothing else with it. (Splitting the load cases of one model over processes was
considered and left out: on a large building solving all 66 loads is 9 s of 33 s, and every
process would have to repeat the other 24 s of building and hold the whole model again.)
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from pathlib import Path

import pandas as pd

FIRST_GUESS = 1.5        # GB for one option, until one has shown what it needs
RESERVE = 2.0            # GB left to the rest of the computer
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass
class Outcome:
    name: str
    changes: dict
    row: dict = field(default_factory=dict)
    error: str = ""              # the last line of the error, "" when the option ran
    trace: str = ""
    seconds: float = 0.0
    memory: float = 0.0          # GB, the most it held

    @property
    def ok(self) -> bool:
        return not self.error


def _child(pipe, worker, changes, context) -> None:
    """The life of one process: run the worker, send the messages and the answer."""
    try:
        row = worker(changes, log=lambda text: pipe.send(("log", str(text))), **context)
        pipe.send(("done", dict(row)))
    except BaseException as error:  # noqa: BLE001  (an option that calls sys.exit must be reported too)
        pipe.send(("failed", (f"{type(error).__name__}: {error}", traceback.format_exc())))
    finally:
        pipe.close()


class _Run:
    def __init__(self, name, changes, worker, context, spawn, threads):
        self.outcome = Outcome(name, changes)
        self.pipe, end = spawn.Pipe(duplex=False)
        self.process = spawn.Process(target=_child, args=(end, worker, changes, context), daemon=False)
        before = {k: os.environ.get(k) for k in THREADS}
        os.environ.update(dict.fromkeys(THREADS, str(threads)))     # else every process takes all the cores
        try:
            self.process.start()
        finally:
            for k, v in before.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        end.close()
        self.start = time.perf_counter()

    def weigh(self) -> None:
        import psutil

        try:
            info = psutil.Process(self.process.pid).memory_info()
            most = getattr(info, "peak_wset", info.rss)
            self.outcome.memory = max(self.outcome.memory, most / 1e9)
        except psutil.Error:
            pass

    def stop(self) -> None:
        if self.process.is_alive():
            self.process.terminate()
        self.process.join()
        self.pipe.close()


def free_memory() -> float:
    import psutil

    return psutil.virtual_memory().available / 1e9


def processor_limit() -> int:
    """One core is left for the person at the computer."""
    import psutil

    return max(1, (psutil.cpu_count(logical=False) or os.cpu_count() or 2) - 1)


def run_batch(options: dict[str, dict], worker=None, folder=None, workers: int = 0, time_limit: float | None = None,
              context: dict | None = None, log=print) -> list[Outcome]:
    """Runs ``worker(changes, log=..., **context)`` for every option {name: changes}.

    ``worker``: a function of an importable module that returns a row {column: value}; the default
    is ``osd.batch.evaluate``, with ``context={"model": "job/model.py"}``. ``workers``: processes at
    once, 0 for as many as the processor allows; fewer run when the free memory is short, but
    always one. ``time_limit``: seconds after which an option is stopped. With a ``folder`` the
    comparison is written there as ``comparison.xlsx`` and ``.csv``. An option that fails is reported
    and the others go on. On Windows the calling script needs ``if __name__ == "__main__":``."""
    from osd.batch.worker import evaluate

    worker = worker or evaluate
    limit = min(workers or processor_limit(), max(1, len(options)))
    threads = max(1, (os.cpu_count() or 2) // limit)
    spawn = mp.get_context("spawn")
    waiting, running = list(options.items()), {}
    done: dict[str, Outcome] = {}
    start = time.perf_counter()

    def close(name: str) -> None:
        run = running.pop(name)
        run.stop()
        out = run.outcome
        out.seconds = time.perf_counter() - run.start
        done[name] = out
        log(f"[{len(done)}/{len(options)}] {name}: " + (f"done in {out.seconds:.0f} s" if out.ok else
                                                       f"FAILED after {out.seconds:.0f} s, {out.error}"))
    try:
        while waiting or running:
            for run in running.values():
                run.weigh()
            need = max([o.memory for o in done.values()] + [r.outcome.memory for r in running.values()] + [0.0])
            need = 1.2 * need if done else max(FIRST_GUESS, 1.2 * need)
            # what the running ones may still take
            coming = sum(max(0.0, need - r.outcome.memory) for r in running.values())
            while waiting and len(running) < limit and (
                    not running or free_memory() - coming - RESERVE >= need):
                name, changes = waiting.pop(0)
                running[name] = _Run(name, changes, worker, context or {}, spawn, threads)
                coming += need
                log(f"{name}: started")
            ready = wait([r.pipe for r in running.values()] + [r.process.sentinel for r in running.values()], 0.5)
            for name, run in list(running.items()):
                finished = False
                while not finished:
                    try:
                        if not run.pipe.poll():
                            break
                        kind, value = run.pipe.recv()
                    except (EOFError, OSError):         # the other end is gone: a crashed process
                        break
                    if kind == "log":
                        log(f"{name}: {value}")
                    else:
                        finished = True
                        if kind == "done":
                            run.outcome.row = value
                        else:
                            run.outcome.error, run.outcome.trace = value
                if finished:
                    run.weigh()
                    close(name)
                elif run.process.sentinel in ready and not run.process.is_alive():
                    run.outcome.error = f"the process stopped by itself (exit code {run.process.exitcode})"
                    close(name)
                elif time_limit and time.perf_counter() - run.start > time_limit:
                    run.outcome.error = f"stopped at the time limit of {time_limit:g} s"
                    close(name)
    finally:
        for run in running.values():                             # Ctrl+C: leave no process behind
            run.stop()
    out = [done[name] for name in options]
    failed = sum(not o.ok for o in out)
    log(f"{len(out) - failed} of {len(out)} options ran, {time.perf_counter() - start:.0f} s, up to {limit} at once")
    if folder is not None:
        for path in write_comparison(out, folder):
            log(f"written: {path}")
    return out


# ---- the table ----
def comparison(outcomes: list[Outcome]) -> pd.DataFrame:
    """Options in the rows, in the order they were given."""
    return pd.DataFrame([{"Option": o.name, "Status": "ran" if o.ok else "FAILED", **o.row, "Run s": round(o.seconds),
                          "Memory GB": round(o.memory, 2), "Error": o.error} for o in outcomes])


def _flat(changes: dict, before: str = "") -> list[tuple[str, str]]:
    out = []
    for k, v in changes.items():
        out += _flat(v, f"{before}{k}: ") if isinstance(v, dict) else [(f"{before}{k}", str(v))]
    return out


def write_comparison(outcomes: list[Outcome], folder) -> list[Path]:
    """comparison.csv and comparison.xlsx (the results across, the changes, the errors)."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table = comparison(outcomes)
    csv, book = folder / "comparison.csv", folder / "comparison.xlsx"
    table.to_csv(csv, index=False, encoding="utf-8-sig")
    across = table.drop(columns=["Error"]).set_index("Option").T.rename_axis("Result").reset_index()
    changes = pd.DataFrame([(o.name, k, v) for o in outcomes for k, v in (_flat(o.changes) or [("none", "")])],
                           columns=["Option", "Change", "Value"])
    errors = pd.DataFrame([(o.name, o.error, o.trace) for o in outcomes if not o.ok],
                          columns=["Option", "Error", "Details"])
    red = PatternFill("solid", fgColor="F8D7DA")
    with pd.ExcelWriter(book, engine="openpyxl") as writer:
        for name, frame in (("Comparison", across), ("Changes", changes), ("Errors", errors)):
            if name == "Errors" and frame.empty:
                continue
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            for n, column in enumerate(sheet.columns, 1):
                size = max(len(line) for c in column for line in str(c.value if c.value is not None else "").split("\n"))
                sheet.column_dimensions[get_column_letter(n)].width = min(max(size + 2, 10), 60)
            for cell in sheet[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left" if cell.column == 1 else "right")
        sheet = writer.sheets["Comparison"]
        for row in sheet.iter_rows(min_row=2):
            what = str(row[0].value)
            for cell in row[1:]:
                cell.alignment = Alignment(horizontal="right")
                v = cell.value
                over = isinstance(v, (int, float)) and ((what.endswith("failing") and v > 0) or (
                    what.endswith(("/ limit", "D/C", "section use")) and v > 1))
                if over or v == "FAILED":
                    cell.fill = red
    return [book, csv]
