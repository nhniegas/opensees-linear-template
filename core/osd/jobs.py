"""Making a job from the template, and keeping it up to date.

A job is a full copy of the template. ``job/`` and ``output/`` are the job's own and no command here
writes over them; everything in ``OWNED`` belongs to the template and is replaced by an update.
``job/job.lock`` records which version the job has and the hash of every template file.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from osd import paths
from osd.job import JobError, compare

OWNED = ["core", "VERSION", "pyproject.toml", "uv.lock", ".python-version", "setup.ps1", "osd.cmd",
         "README.md", "LICENSE", "CLAUDE.md", "AGENTS.md"]
LOCAL = "settings.local.yaml"      # where this PC keeps the company files; never in the repository
SKIP = {"__pycache__", "osd.egg-info"}


def files_of(root: Path) -> dict[str, str]:
    """Every template-owned file with its hash (line ends do not count)."""
    out = {}
    for item in OWNED:
        top = root / item
        found = [top] if top.is_file() else sorted(p for p in top.rglob("*") if p.is_file()) if top.is_dir() else []
        for p in found:
            if not SKIP & set(p.relative_to(root).parts) and p.suffix != ".pyc":
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return out


def version_of(root: Path) -> str:
    return (root / "VERSION").read_text("utf-8").strip()


def commit_of(root: Path) -> str:
    done = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def is_master(root: Path = paths.ROOT) -> bool:
    return (root / "tools" / "sync_sdt.py").exists()


def lock_path(root: Path) -> Path:
    return root / "job" / "job.lock"


def read_lock(root: Path) -> dict:
    path = lock_path(root)
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def write_lock(root: Path, lock: dict) -> None:
    lock_path(root).write_text(json.dumps(lock, indent=1), "utf-8", newline="\n")


def new_job(target: Path | str, master: Path = paths.ROOT) -> Path:
    """A new job folder with its own copy of the template."""
    if not is_master(master):
        raise JobError("new-job is run from the master template, not from a job")
    target = Path(target).resolve()
    if target == master or master in target.parents:
        raise JobError("Put the job outside the template folder")
    if target.exists() and any(target.iterdir()):
        raise JobError(f"{target} is not empty: nothing was written")
    target.mkdir(parents=True, exist_ok=True)
    owned = files_of(master)
    for name in owned:
        _copy(master / name, target / name)
    shutil.copytree(master / "job", target / "job", ignore=shutil.ignore_patterns("__pycache__", "job.lock"))
    if (master / LOCAL).exists():
        _copy(master / LOCAL, target / LOCAL)
    (target / "output").mkdir()
    (target / ".gitignore").write_text(".venv/\n__pycache__/\n*.egg-info/\nsettings.local.yaml\noutput/logs/\n", "utf-8", newline="\n")
    write_lock(target, {"version": version_of(master), "commit": commit_of(master), "master": str(master),
                        "created": dt.date.today().isoformat(), "frozen": False, "files": owned})
    return target


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def notice(root: Path = paths.ROOT) -> str:
    """One line when the master has a newer version than this job; empty otherwise."""
    lock = read_lock(root)
    if not lock or lock.get("frozen"):
        return ""
    master = Path(os.environ.get("OSD_MASTER") or lock.get("master", ""))
    try:
        new = version_of(master)
    except OSError:
        return ""
    if new == lock.get("version"):
        return ""
    return f"The template has version {new}; this job has {lock.get('version')}. See what changes: osd update"


def plan(root: Path = paths.ROOT) -> dict:
    """What an update would do: files to write, to remove, and template files that were edited in the job."""
    lock = read_lock(root)
    if not lock:
        raise JobError("No job/job.lock: this folder was not made by new-job")
    master = Path(os.environ.get("OSD_MASTER") or lock["master"])
    if not (master / "VERSION").exists():
        raise JobError(f"The template is not at {master}. Set OSD_MASTER to its folder.")
    new, here, known = files_of(master), files_of(root), lock.get("files", {})
    return {"master": master, "from": lock.get("version"), "to": version_of(master), "frozen": bool(lock.get("frozen")),
            "write": sorted(n for n, h in new.items() if here.get(n) != h),
            "remove": sorted(n for n in here if n not in new and n in known),
            "edited": sorted(n for n, h in here.items() if known.get(n) != h and new.get(n) != h),
            "log": _changes(master, lock.get("commit", ""))}


def _changes(master: Path, since: str) -> list[str]:
    if not since:
        return []
    done = subprocess.run(["git", "-C", str(master), "log", "--format=%h %s", f"{since}..HEAD"], capture_output=True,
                          text=True, encoding="utf-8")
    return done.stdout.splitlines() if done.returncode == 0 else []


def update(root: Path = paths.ROOT, discard_edits: bool = False, log=print, results: bool = True) -> list[str]:
    """Replace the template files, then calculate again and return what changed in the results."""
    p = plan(root)
    if p["frozen"]:
        raise JobError("This job is frozen (osd freeze --off releases it)")
    if p["edited"] and not discard_edits:
        raise JobError("Template files were edited in this job; an update would lose the edits:\n  "
                       + "\n  ".join(p["edited"]) + "\nBring the fix to the template first, or update with "
                       "--discard-edits (the edited files are kept in output/logs).")
    own = _own_hash(root)
    record = root / "output" / "results" / "summary.json"
    if results:
        log("Results with the present version")
        _summarise(root, record)
    before = json.loads(record.read_text("utf-8")) if record.exists() else {}
    kept = root / "output" / "logs" / f"update_{dt.datetime.now():%Y-%m-%d_%H%M%S}_from_{p['from']}"
    for name in [*p["write"], *p["remove"]]:
        if (root / name).exists():
            _copy(root / name, kept / name)
    for name in p["write"]:
        _copy(p["master"] / name, root / name)
    for name in p["remove"]:
        (root / name).unlink()
    lock = read_lock(root)
    lock.update(version=p["to"], commit=commit_of(p["master"]), files=files_of(p["master"]),
                updated=dt.date.today().isoformat())
    write_lock(root, lock)
    if _own_hash(root) != own:
        raise JobError("A job file changed during the update. The old template files are in " + str(kept))
    log(f"Updated {p['from']} -> {p['to']}: {len(p['write'])} files written, {len(p['remove'])} removed. "
        f"The replaced files are in {kept.relative_to(root)}")
    if {"uv.lock", "pyproject.toml"} & set(p["write"]):
        log("The packages changed: run setup.ps1")
    if not results:
        return []
    log("Results with the new version")
    _summarise(root, record)
    return compare(before, json.loads(record.read_text("utf-8")))


def _own_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted((root / "job").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "job.lock":
            h.update(p.relative_to(root).as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def _summarise(root: Path, record: Path) -> None:
    """In a process of its own, so that it runs the code that is on disk now."""
    env = {**os.environ, "PYTHONPATH": str(root / "core"), "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run([sys.executable, "-m", "osd.cli", "design", "--quiet"], cwd=root, env=env,
                          capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
    if not record.exists() or done.returncode not in (0, 1):
        raise JobError("The calculation failed:\n" + (done.stderr or done.stdout)[-2000:])


def freeze(root: Path = paths.ROOT, on: bool = True) -> None:
    lock = read_lock(root)
    if not lock:
        raise JobError("No job/job.lock: this folder was not made by new-job")
    lock["frozen"] = on
    write_lock(root, lock)
