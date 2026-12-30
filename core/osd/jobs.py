"""Released versions of the template, and the jobs that use them.

The master folder keeps each released version in ``releases/<version>``, taken from a commit and never changed
again. A job holds only its own files: ``job/``, ``output/``, the instructions for the agents and an ``osd.cmd``
that runs the version the job is fixed to. ``job/job.lock`` records that version. A job moves to another version
only by ``osd update --apply``.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from osd import paths
from osd.job import JobError, compare

RELEASED = ["core", "job", "VERSION", "pyproject.toml", "uv.lock", ".python-version", "setup.ps1", "osd.cmd",
            "README.md", "LICENSE", "CLAUDE.md", "AGENTS.md"]
GUIDES = ["CLAUDE.md", "AGENTS.md"]             # read in the job folder, so each job has them
RECORD = "release.json"
LAUNCHER = "osd.cmd"
SETUP = "powershell -ExecutionPolicy Bypass -File setup.ps1"


# ---- released versions, in the master ----
def is_master(root: Path) -> bool:
    return (root / "tools" / "sync_sdt.py").exists()


def version_of(root: Path) -> str:
    return (root / "VERSION").read_text("utf-8").strip()


def release_folder(master: Path, version: str) -> Path:
    return master / "releases" / version


def versions(master: Path) -> list[str]:
    """The released versions, the newest last."""
    found = [p.parent.name for p in (master / "releases").glob(f"[0-9]*/{RECORD}")]
    return sorted(found, key=lambda v: [int(n) if n.isdigit() else -1 for n in v.split(".")])


def _hash(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()         # line ends do not count


def record_of(folder: Path) -> dict:
    file = folder / RECORD
    return json.loads(file.read_text("utf-8")) if file.exists() else {}


def damaged(folder: Path) -> list[str]:
    """Files of a released version that are not as they were released."""
    files = record_of(folder).get("files")
    if not files:
        return [RECORD]
    out = [n for n, h in files.items() if not (folder / n).is_file() or _hash((folder / n).read_bytes()) != h]
    extra = [p.relative_to(folder).as_posix() for p in (folder / "core").rglob("*.py")]
    return out + [n for n in extra if n not in files]


def _git(master: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-C", str(master), "-c", "core.autocrlf=false", *args], capture_output=True)
    if done.returncode:
        raise JobError(f"git {args[0]}: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def release(master: Path = paths.CODE, restore: str | None = None) -> tuple[Path, bool]:
    """Keep the committed template as a released version. Returns its folder, and whether it is new.

    ``restore``: the commit of a version whose folder was lost or changed; ``job.lock`` names it.
    """
    if not is_master(master):
        raise JobError("release is run from the master template")
    if restore:
        target = release_folder(master, _git(master, "show", f"{restore}:VERSION").decode().strip())
        known = record_of(target).get("commit")
        if known and _git(master, "rev-parse", known) != _git(master, "rev-parse", restore):
            raise JobError(f"Version {target.name} was released from commit {known}, not {restore}")
        _unpack(master, restore, target)
        return target, True
    version = version_of(master)
    target = release_folder(master, version)
    if not target.exists():
        open_ = _git(master, "status", "--porcelain", "--", *RELEASED).decode("utf-8", "replace").splitlines()
        if open_:
            raise JobError("Commit these first, a release holds only what is committed:\n  " + "\n  ".join(open_[:20]))
        _unpack(master, "HEAD", target)
        return target, True
    _refuse_damaged(target)
    if _git(master, "diff", "--name-only", record_of(target)["commit"], "--", *RELEASED).strip():
        raise JobError(f"Version {version} is released and the template has changed since. Raise VERSION, commit, release.")
    return target, False


def _unpack(master: Path, commit: str, target: Path) -> None:
    commit = _git(master, "rev-parse", "--short", commit).decode().strip()
    archive = _git(master, "archive", "--format=zip", commit, "--", *RELEASED)
    new = target.with_name(f".new {target.name}")
    _remove(new)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        z.extractall(new)
    files = {p.relative_to(new).as_posix(): _hash(p.read_bytes()) for p in sorted(new.rglob("*")) if p.is_file()}
    if version_of(new) != target.name or "MASTER" not in (new / "core/osd/paths.py").read_text("utf-8"):
        _remove(new)
        raise JobError(f"The commit {commit} is not a version {target.name} that jobs can refer to (1.11.0 or newer)")
    _write_json(new / RECORD, {"version": target.name, "commit": commit, "released": _today(), "files": files})
    for p in new.rglob("*"):
        if p.is_file():
            p.chmod(stat.S_IREAD)                # jobs rely on it: an edit by mistake is refused
    _remove(target)
    new.rename(target)


def _remove(folder: Path) -> None:
    def writable(function, path, _):
        os.chmod(path, stat.S_IWRITE)
        function(path)

    if folder.exists():
        shutil.rmtree(folder, onexc=writable)


def packages_of(release_: Path) -> str:
    """The name of a set of Python packages: versions with the same ``uv.lock`` share one."""
    return _hash((release_ / "uv.lock").read_bytes())[:8]


def python_of(master: Path, release_: Path) -> Path:
    """The Python with the packages of a version: the master's own, or a set kept for older versions."""
    name = packages_of(release_)
    for folder in (master / "envs" / name, master / ".venv"):
        lock = folder / "uv.lock"                # setup.ps1 leaves it there
        if lock.is_file() and _hash(lock.read_bytes())[:8] == name:
            return folder / "Scripts" / "python.exe"
    raise JobError(f"The Python packages of version {version_of(release_)} are not installed. In {master} run: {SETUP}")


def install(uv: str, master: Path = paths.CODE) -> None:
    """The packages of released versions that need others than the master has now. Called by ``setup.ps1``."""
    for version in versions(master):
        folder = release_folder(master, version)
        try:
            python_of(master, folder)
        except JobError:
            env = master / "envs" / packages_of(folder)
            print(f"Packages of version {version}: {env}", flush=True)
            subprocess.run([uv, "sync", "--frozen", "--no-dev", "--no-install-project", "--project", str(folder)], check=True,
                           env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(env)})
            shutil.copyfile(folder / "uv.lock", env / "uv.lock")


# ---- a job ----
def lock_path(root: Path) -> Path:
    return root / "job" / "job.lock"


def read_lock(root: Path) -> dict:
    path = lock_path(root)
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def write_lock(root: Path, lock: dict) -> None:
    _write_json(lock_path(root), lock)


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1), "utf-8", newline="\n")


def _today() -> str:
    return dt.date.today().isoformat()


def _launcher(master: Path, version: str) -> bytes:
    """``osd.cmd`` of a job. The last line ends the script, so that an update can replace the file while it runs."""
    folder = release_folder(master, version)
    lines = ["@echo off", "rem Runs the template version this job is fixed to. Written by osd: change it with osd update.", "setlocal",
             f'if not defined OSD_MASTER set "OSD_MASTER={master}"', f'set "OSD_VERSION={version}"',
             'set "OSD_CODE=%OSD_MASTER%\\releases\\%OSD_VERSION%"', 'set "OSD_JOB=%~dp0."',
             'set "PYTHONPATH=%OSD_CODE%\\core"', 'set "PYTHONIOENCODING=utf-8"',
             f'set "OSD_PYTHON=%OSD_MASTER%\\envs\\{packages_of(folder)}\\Scripts\\python.exe"',
             'if not exist "%OSD_PYTHON%" set "OSD_PYTHON=%OSD_MASTER%\\.venv\\Scripts\\python.exe"',
             'if not exist "%OSD_CODE%\\VERSION" goto nocode', 'if not exist "%OSD_PYTHON%" goto nopython',
             '"%OSD_PYTHON%" -m osd.cli %* & call exit /b %%errorlevel%%', ":nocode",
             'echo Version %OSD_VERSION% of the template is not in "%OSD_MASTER%".',
             'echo If that folder was moved: run  osd link "%~dp0."  in its new place.',
             'echo If the version is lost: run  osd release --restore  there with the commit in job\\job.lock.', "exit /b 2", ":nopython",
             'echo Python is not set up in "%OSD_MASTER%". Run its setup.ps1.', "exit /b 2", ""]
    try:
        return "\r\n".join(lines).encode("oem")
    except UnicodeEncodeError as e:
        raise JobError(f"The path of the template has a letter that Windows commands cannot read: {master}") from e


def _fix(root: Path, master: Path, version: str) -> None:
    """Fix a job to a released version: its launcher, its instructions and its lock."""
    folder, lock = release_folder(master, version), read_lock(root)
    (root / LAUNCHER).write_bytes(_launcher(master, version))
    known = lock.get("files", {})
    for name in GUIDES:
        here, new = root / name, (folder / name).read_bytes()
        if not here.exists() or _hash(here.read_bytes()) == known.get(name):
            here.write_bytes(new)
        known[name] = _hash(new)                 # one edited in the job differs from this, and stays
    lock.update(version=version, commit=record_of(folder).get("commit", ""), master=str(master), files=known)
    write_lock(root, lock)


def new_job(target: Path | str, master: Path = paths.CODE) -> Path:
    """A new job folder, fixed to the newest released version."""
    if not is_master(master):
        raise JobError("new-job is run from the master template, not from a job")
    target = Path(target).resolve()
    if target == master or master in target.parents:
        raise JobError("Put the job outside the template folder")
    if target.exists() and any(target.iterdir()):
        raise JobError(f"{target} is not empty: nothing was written")
    have = versions(master)
    if not have:
        raise JobError("No version of the template is released yet: osd release")
    folder = release_folder(master, have[-1])
    _refuse_damaged(folder)
    _launcher(master, have[-1])                  # refused before anything is written
    for source in (folder / "job").rglob("*"):
        if source.is_file() and "__pycache__" not in source.parts:
            to = target / source.relative_to(folder)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, to)
    (target / "output").mkdir()
    (target / ".gitignore").write_text("__pycache__/\nsettings.local.yaml\noutput/logs/\n", "utf-8", newline="\n")
    write_lock(target, {"version": have[-1], "created": _today(), "frozen": False, "history": []})
    _fix(target, master, have[-1])
    return target


def _refuse_damaged(folder: Path) -> None:
    wrong = damaged(folder)
    if wrong:
        raise JobError(f"The released version in {folder} was changed or is not complete ({', '.join(wrong[:4])}). In the template "
                       f"folder run: osd release --restore {record_of(folder).get('commit') or '<commit in job.lock>'}")


def verify(root: Path = paths.ROOT) -> None:
    """Before each command of a job: the version it is fixed to, unchanged, with its own packages."""
    if root == paths.CODE:                       # the master, or an unpacked archive
        return
    lock = read_lock(root)
    if not lock:
        raise JobError("No job/job.lock: this folder was not made by new-job")
    if lock.get("version") != paths.VERSION:
        raise JobError(f"job/job.lock says version {lock.get('version')} and osd.cmd runs {paths.VERSION}. "
                       f'In {paths.MASTER} run: osd link "{root}"')
    _refuse_damaged(paths.CODE)
    if Path(sys.executable).resolve() != python_of(paths.MASTER, paths.CODE).resolve():
        raise JobError(f"osd.cmd starts another Python than that of version {paths.VERSION}. "
                       f'In {paths.MASTER} run: osd link "{root}"')


def link(root: Path | str, master: Path = paths.CODE) -> str:
    """Point a job at this master again, after the master was moved. The version stays."""
    root = Path(root).resolve()
    lock = read_lock(root)
    if not is_master(master):
        raise JobError("link is run from the master template")
    if not lock or lock.get("archived") or (root / "core").exists():
        raise JobError(f"{root} is not a job that refers to the template")
    if lock["version"] not in versions(master):
        raise JobError(f"Version {lock['version']} is not in {master / 'releases'}")
    _fix(root, master, lock["version"])
    return lock["version"]


def notice(root: Path = paths.ROOT) -> str:
    """One line when a newer version is released than the job has; empty otherwise."""
    lock = read_lock(root)
    if not lock or lock.get("frozen") or lock.get("archived") or root == paths.CODE:
        return ""
    have = versions(paths.MASTER)
    if not have or have[-1] == lock.get("version") or lock.get("version") not in have[:-1]:
        return ""
    return f"The template has version {have[-1]}; this job stays on {lock['version']}. See what would change: osd update"


def plan(root: Path = paths.ROOT, to: str | None = None, master: Path = paths.MASTER) -> dict:
    """From which version to which, and the commits between."""
    lock = read_lock(root)
    if lock.get("archived"):
        raise JobError("This is an archive: it keeps its version")
    if not lock:
        raise JobError("No job/job.lock: update is run in a job")
    have = versions(master)
    to = to or (have[-1] if have else "")
    if to not in have:
        raise JobError(f"Version {to or '?'} is not released. Released: {', '.join(have) or 'none'}")
    there = record_of(release_folder(master, to)).get("commit", "")
    done = subprocess.run(["git", "-C", str(master), "log", "--format=%h %s", f"{lock.get('commit')}..{there}"],
                          capture_output=True, text=True, encoding="utf-8")
    return {"from": lock.get("version"), "to": to, "frozen": bool(lock.get("frozen")), "master": master,
            "log": done.stdout.splitlines() if done.returncode == 0 else []}


def preview(root: Path, p: dict) -> list[str]:
    """What changes in the results from one version to the other. Both are calculated on copies, side by side."""
    with tempfile.TemporaryDirectory(prefix="osd update ") as temp:
        def summary(version: str) -> dict:
            folder, copy = release_folder(p["master"], version), Path(temp) / version
            _refuse_damaged(folder)
            shutil.copytree(root / "job", copy / "job", ignore=shutil.ignore_patterns("__pycache__"))
            write_lock(copy, {**read_lock(root), "version": version})
            env = {**os.environ, "PYTHONPATH": str(folder / "core"), "PYTHONIOENCODING": "utf-8", "OSD_JOB": str(copy),
                   "OSD_MASTER": str(p["master"])}
            done = subprocess.run([str(python_of(p["master"], folder)), "-m", "osd.cli", "design", "--quiet"], cwd=copy, env=env,
                                  capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
            record = copy / "output" / "results" / "summary.json"
            if not record.exists() or done.returncode not in (0, 1):
                raise JobError(f"The calculation with version {version} failed:\n" + (done.stderr or done.stdout)[-2000:])
            return json.loads(record.read_text("utf-8"))

        with ThreadPoolExecutor(2) as pool:
            return compare(*pool.map(summary, (p["from"], p["to"])))


def take(root: Path, p: dict) -> None:
    """Fix the job to the version of the plan. ``job/`` and ``output/`` stay as they are."""
    if p["frozen"]:
        raise JobError("This job is frozen (osd freeze --off releases it)")
    _refuse_damaged(release_folder(p["master"], p["to"]))
    python_of(p["master"], release_folder(p["master"], p["to"]))
    lock = read_lock(root)
    lock.setdefault("history", []).append({"version": p["from"], "commit": lock.get("commit", ""), "until": _today()})
    write_lock(root, lock)
    _fix(root, p["master"], p["to"])


def freeze(root: Path = paths.ROOT, on: bool = True) -> None:
    lock = read_lock(root)
    if not lock:
        raise JobError("No job/job.lock: this folder was not made by new-job")
    lock["frozen"] = on
    write_lock(root, lock)


# ---- the archive of a job ----
def stale(root: Path) -> str:
    """Why the results in ``output/`` do not belong to the job files as they are now; empty when they do."""
    record = root / "output" / "results" / "summary.json"
    if not record.exists():
        return "there are no results in output/"
    made = json.loads(record.read_text("utf-8")).get("template")
    if made != paths.VERSION:
        return f"the results in output/ are of version {made}"
    newer = [p.name for p in (root / "job").glob("*") if p.suffix in (".py", ".yaml") and p.stat().st_mtime > record.stat().st_mtime]
    return f"changed after the last calculation: {', '.join(sorted(newer))}" if newer else ""


def archive(root: Path = paths.ROOT, code: Path = paths.CODE) -> Path:
    """One zip with the job, its results and the template version that made them. Unpacked, it works alone."""
    lock = read_lock(root)
    if not lock or lock.get("archived"):
        raise JobError("archive is run in a job")
    folder = root / "output" / "archive"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{root.name} {dt.datetime.now():%Y-%m-%d %H%M} v{lock['version']}"
    if (folder / f"{name}.zip").exists():
        raise JobError(f"{name}.zip exists already")
    part = folder / f"{name}.part"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
        for n in record_of(code)["files"]:
            if not n.startswith("job/") and n not in GUIDES:
                z.write(code / n, f"{name}/{n}")
        for p in sorted(root.rglob("*")):
            inside = p.relative_to(root)
            if (p.is_file() and "__pycache__" not in inside.parts and inside.parts[:2] not in (("output", "archive"), ("output", "logs"))
                    and inside.parts[0] in ("job", "output", *GUIDES) and p != lock_path(root)):
                z.write(p, f"{name}/{inside.as_posix()}")
        z.writestr(f"{name}/job/job.lock", json.dumps({**lock, "archived": _today()}, indent=1))
    with zipfile.ZipFile(part) as z:
        if z.testzip():
            raise JobError(f"The archive could not be read back: {part}")
    return part.rename(folder / f"{name}.zip")
