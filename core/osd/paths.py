"""Where things are, and the sdt copy on the import path.

A job holds only its own files. Its ``osd.cmd`` runs the released version of the template that the job is fixed
to and names the job in ``OSD_JOB`` and the master folder in ``OSD_MASTER``. Without them (in the master itself,
and in an unpacked archive) the code, the job and the master are one folder.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]      # the template that runs: a released version, the master or an archive
ROOT = Path(os.environ["OSD_JOB"]).resolve() if os.environ.get("OSD_JOB") else CODE         # the job
MASTER = Path(os.environ["OSD_MASTER"]).resolve() if os.environ.get("OSD_JOB") and os.environ.get("OSD_MASTER") else CODE
SDT = CODE / "core" / "sdt"
LOCAL = "settings.local.yaml"                   # where this PC keeps the company files; never in the repository
VERSION = (CODE / "VERSION").read_text("utf-8").strip() if (CODE / "VERSION").exists() else "0"


def use_sdt() -> None:
    """Make ``design``, ``utilities`` and ``etabs_api`` of the sdt copy importable."""
    if str(SDT) not in sys.path:
        sys.path.insert(0, str(SDT))


def local_settings(*folders: Path) -> dict:
    """The company files of this PC: from the master, and what a job gives for itself goes first."""
    out: dict = {}
    for folder in folders or (MASTER, ROOT):
        file = Path(folder) / LOCAL
        if file.is_file():
            import yaml
            out.update(yaml.safe_load(file.read_text("utf-8")) or {})
    return out


use_sdt()
