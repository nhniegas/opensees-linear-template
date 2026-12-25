"""DXF to DWG and PDF: by the AutoCAD tools of the drafting standard, or a PDF by ezdxf without them."""
from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from osd.drawings.office import Office
from osd.drawings.sheets import CHECK_LAYER, PAPER

# plotted width (mm) of the layer colours, as the office plot style prints them
PENS = {5: 0.53, 6: 0.45, 7: 0.45, 4: 0.40, 2: 0.30, 1: 0.18, 3: 0.15, 8: 0.09, 9: 0.18, 240: 0.18}
LETTERS = ("TEXT", "MTEXT", "ATTRIB", "ATTDEF")
GREY = (8, 250, 251, 252, 253, 254, 255)


def _powershell(tool: Path, *args: str) -> str:
    run = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tool), *args],
                         check=False, capture_output=True, text=True, errors="replace", timeout=900)
    return run.stdout + run.stderr


def _workers(at_once: int, each: float = 1.2e9) -> int:
    """Programs that fit in the free memory (an AutoCAD console takes about 1.2 GB), 15 % of the PC left alone."""
    import psutil

    memory = psutil.virtual_memory()
    return max(1, min(at_once, int((memory.available - 0.15 * memory.total) / each)))


def to_dwg(dxf: Path, dwg: Path, office: Office, *switches: str) -> None:
    said = _powershell(office.tool("dxf_to_dwg.ps1"), "-Dxf", str(dxf), "-Dwg", str(dwg), *switches)
    if not dwg.is_file():
        raise RuntimeError(f"{dwg.name} was not made: {said[-600:]}")


def autocad(jobs: list[tuple[Path, Path, str, Path]], office: Office, at_once: int = 3) -> None:
    """``jobs``: (dxf, dwg, layout, pdf). Each runs in its own core console, never in an open AutoCAD."""
    def one(job):
        dxf, dwg, layout, pdf = job
        to_dwg(dxf, dwg, office)
        said = _powershell(office.tool("plot_layout.ps1"), "-Dwg", str(dwg), "-Layout", layout, "-Pdf", str(pdf))
        if not pdf.is_file():
            raise RuntimeError(f"{pdf.name} was not plotted: {said[-600:]}")

    with ThreadPoolExecutor(_workers(at_once)) as pool:
        list(pool.map(one, jobs))


def python_pdf(dxf: Path, layout: str, pdf: Path) -> None:
    """The layout as a PDF at 1:1: black lines at the pen of their colour, grids grey, check marks red."""
    import ezdxf
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration, LineweightPolicy
    from ezdxf.addons.drawing.layout import Margins, Page, Settings
    from ezdxf.addons.drawing.pymupdf import PyMuPdfBackend
    from ezdxf.lldxf.types import DXFTag
    from ezdxf.math import BoundingBox2d

    class Strokes(PyMuPdfBackend):
        """The letters of an SHX font come as hairline outlines of its TrueType copy: drawn with the pen of the text, as AutoCAD does."""
        def __init__(self):
            super().__init__()
            self.pen_letters: list[bool] = []

        def enter_entity(self, entity, properties) -> None:
            style = doc.styles.get(entity.dxf.get("style", "Standard")) if entity.dxftype() in LETTERS and doc.styles.has_entry(
                entity.dxf.get("style", "Standard")) else None
            self.pen_letters.append(style is not None and Path(style.dxf.font or "txt").suffix.lower() in ("", ".shx"))

        def exit_entity(self, entity) -> None:
            self.pen_letters.pop()

        def draw_filled_paths(self, paths, properties) -> None:
            paths = tuple(paths)
            super().draw_filled_paths(paths, properties)
            if self.pen_letters and self.pen_letters[-1]:
                for p in paths:
                    self.draw_path(p.clone(), properties)                   # a record is moved in place: not the same one twice

    doc = ezdxf.readfile(dxf)
    colours = {la.dxf.name: abs(la.dxf.color) for la in doc.layers}

    class Pens(Frontend):
        def override_properties(self, entity, properties) -> None:
            if properties.layer.lower() == "defpoints" and entity.dxftype() != "VIEWPORT":
                properties.is_visible = False                   # it never prints
            colour = colours.get(properties.layer, 7)          # of the insert, for layer 0 inside a block
            properties.lineweight = PENS.get(colour, 0.09 if colour in GREY else 0.13)
            if entity.rgb == (255, 255, 255):
                properties.color = "#ffffff"
            else:
                properties.color = "#ff0000" if properties.layer == CHECK_LAYER else \
                    "#a0a0a0" if colour in GREY else "#000000"

    for figure in (e for block in doc.blocks if block.name.startswith("*D") for e in block.query("MTEXT")):
        figure.dxf.color, figure.rgb = 7, (0, 0, 0)             # a dimension style colours its figures itself
    # a pattern of 9.525 = 6.35 + 3.175 leaves 1.8e-15, which ezdxf takes for one more dash: the line prints solid
    for line in doc.linetypes:
        tags = line.pattern_tags.tags
        if any(q.code == 49 for q in tags):
            tags.update(DXFTag(40, sum(abs(q.value) for q in tags if q.code == 49)))
    # ezdxf enlarges the dashes by the scale of the viewport after the lines are already in mm of paper
    page = doc.layouts.get(layout)
    scale = min((v.get_scale() for v in page.query("VIEWPORT") if v.dxf.id != 1), default=1.0)
    doc.header["$LTSCALE"] = doc.header.get("$LTSCALE", 1.0) * scale
    backend = Strokes()
    config = Configuration(background_policy=BackgroundPolicy.WHITE, lineweight_policy=LineweightPolicy.ABSOLUTE,
                           max_flattening_distance=0.05, min_dash_length=0.1 * scale)
    Pens(RenderContext(doc), backend, config=config).draw_layout(page)
    pdf.write_bytes(backend.get_pdf_bytes(
        Page(*PAPER, margins=Margins.all(0)), settings=Settings(fit_page=False, scale=1.0),
        render_box=BoundingBox2d([(0, 0), PAPER])))


def python(jobs: list[tuple[Path, str, Path]], at_once: int = 4) -> None:
    """``jobs``: (dxf, layout, pdf), one Python process each: text drawn as outlines is slow in one."""
    from osd.paths import ROOT

    def one(job):
        run = subprocess.run([sys.executable, "-m", "osd.drawings.plot", *map(str, job)], check=False,
                             capture_output=True, text=True, errors="replace", timeout=900, cwd=ROOT / "core")
        if run.returncode or not job[2].is_file():
            raise RuntimeError(f"{job[2].name} was not plotted: {run.stderr[-600:]}")

    if len(jobs) == 1:
        python_pdf(*jobs[0])
        return
    with ThreadPoolExecutor(_workers(at_once, 0.4e9)) as pool:
        list(pool.map(one, jobs))


def merge(pdfs: list[Path], out: Path) -> None:
    import logging

    from pypdf import PdfWriter

    logging.getLogger("pypdf").setLevel(logging.ERROR)          # AutoCAD writes /PageMode twice; it does no harm
    writer = PdfWriter()
    for p in pdfs:
        writer.append(str(p))
    writer.write(str(out))
    writer.close()


if __name__ == "__main__":
    python_pdf(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
