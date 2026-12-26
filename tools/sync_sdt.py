"""Copy the sdt modules this template uses into core/sdt and record their hashes.

    python tools/sync_sdt.py --check          report what differs (default)
    python tools/sync_sdt.py --copy           copy again from sdt

The copied files keep sdt's paths, so its imports work unchanged. Never edit them here:
fix sdt, then copy again. The sdt folder is SDT_HOME, or ../structural-design-toolkit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "core" / "sdt"
FOLDERS = ["design", "utilities", "etabs_api"]
FILES = ["LICENSE", "assets/ecc_logo.png"]


def sdt_home() -> Path:
    return Path(os.environ.get("SDT_HOME") or ROOT.parent / "structural-design-toolkit")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sources(home: Path) -> list[str]:
    found = [p.relative_to(home).as_posix() for f in FOLDERS for p in (home / f).rglob("*.py")]
    return sorted(found + [f for f in FILES if (home / f).exists()])


def version(home: Path) -> str:
    return re.search(r'^version = "(.+?)"', (home / "pyproject.toml").read_text("utf-8"), re.M).group(1)


def differences(home: Path | None = None) -> dict[str, list[str]]:
    """What differs: files edited in the copy, and files that changed, came or went in sdt."""
    manifest = json.loads((DEST / "MANIFEST.json").read_text("utf-8"))["files"]
    out = {"edited here": [n for n, h in manifest.items()
                           if not (DEST / n).exists() or digest(DEST / n) != h]}
    home = home or sdt_home()
    if home.exists():
        now = {n: digest(home / n) for n in sources(home)}
        out["changed in sdt"] = [n for n in manifest if n in now and now[n] != manifest[n]]
        out["new in sdt"] = [n for n in now if n not in manifest]
        out["gone from sdt"] = [n for n in manifest if n not in now]
    return {k: v for k, v in out.items() if v}


def copy(home: Path) -> None:
    for folder in FOLDERS:
        shutil.rmtree(DEST / folder, ignore_errors=True)
    names = sources(home)
    for name in names:
        (DEST / name).parent.mkdir(parents=True, exist_ok=True)
        data = (home / name).read_bytes()                  # git may have given sdt Windows line ends: the copy keeps LF
        (DEST / name).write_bytes(data if name.endswith(".png") else data.replace(b"\r\n", b"\n"))
    commit = subprocess.run(["git", "-C", str(home), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    (DEST / "MANIFEST.json").write_text(json.dumps(
        {"sdt_version": version(home), "sdt_commit": commit,
         "files": {n: digest(DEST / n) for n in names}}, indent=1), "utf-8", newline="\n")
    print(f"copied {len(names)} files of sdt {version(home)} ({commit[:7]})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.copy:
        copy(sdt_home())
        return 0
    found = differences()
    for kind, names in found.items():
        print(f"{kind}: {len(names)}\n  " + "\n  ".join(names))
    if not found:
        print("the sdt copy is up to date")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
