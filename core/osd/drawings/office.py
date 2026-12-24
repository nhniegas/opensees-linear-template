"""Where the company drafting standard is. Nothing of it is in this repository.

The folder is read at run time from the environment variable ``OSD_DRAFTING_STANDARD`` or from
``settings.local.yaml`` (git-ignored) in the job or template folder:

    drafting_standard: <folder with template/, tools/ and plot styles/>
    title_block: <project title block, DWG or DXF>          # optional

``OSD_TITLE_BLOCK`` does the same for the title block. Without them a plain sheet is used.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

LOCAL_SETTINGS = "settings.local.yaml"
CONSOLE = Path(r"C:\Program Files\Autodesk\AutoCAD 2022\accoreconsole.exe")    # the one the tools run


@dataclass
class Office:
    standard: Path | None = None
    title_block: Path | None = None

    def tool(self, name: str) -> Path | None:
        path = self.standard / "tools" / name if self.standard else None
        return path if path and path.is_file() else None

    @property
    def template(self) -> Path | None:
        path = self.standard / "template" / "ECC STANDARD.dxf" if self.standard else None
        return path if path and path.is_file() else None

    @property
    def can_make_sheet(self) -> bool:
        return bool(self.template and self.tool("sdt_to_sheet.py"))

    @property
    def can_plot(self) -> bool:
        return bool(self.can_make_sheet and self.tool("dxf_to_dwg.ps1") and self.tool("plot_layout.ps1")
                    and CONSOLE.is_file())


def find_office(title_block: str = "", folder: Path | None = None) -> Office:
    """The drafting standard and title block of this PC. A path that is given but missing is an error."""
    local = {}
    if folder is None:
        from osd.paths import ROOT
        folder = ROOT
    file = Path(folder) / LOCAL_SETTINGS
    if file.is_file():
        import yaml
        local = yaml.safe_load(file.read_text("utf-8")) or {}

    def path(what: str, *values) -> Path | None:
        value = next((str(v).strip() for v in values if v and str(v).strip()), "")
        if not value:
            return None
        found = Path(value).expanduser()
        if not found.exists():
            raise FileNotFoundError(f"The {what} is not at the path given: {found}")
        return found.resolve()

    return Office(path("drafting standard", os.environ.get("OSD_DRAFTING_STANDARD"), local.get("drafting_standard")),
                  path("title block", title_block, os.environ.get("OSD_TITLE_BLOCK"), local.get("title_block")))
