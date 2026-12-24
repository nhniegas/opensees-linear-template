"""Where things are, and the sdt copy on the import path."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # the job (or the master) folder
SDT = ROOT / "core" / "sdt"
JOB = ROOT / "job"
OUTPUT = ROOT / "output"
VERSION = (ROOT / "VERSION").read_text("utf-8").strip() if (ROOT / "VERSION").exists() else "0"


def use_sdt() -> None:
    """Make ``design``, ``utilities`` and ``etabs_api`` of the sdt copy importable."""
    if str(SDT) not in sys.path:
        sys.path.insert(0, str(SDT))


use_sdt()
