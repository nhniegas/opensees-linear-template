"""``osd doctor``: is everything this template needs on the PC?"""
from __future__ import annotations

import importlib
import os
import shutil
import sys
from pathlib import Path

from osd import paths

NEEDED = ["openseespy.opensees", "numpy", "scipy", "pandas", "pyarrow", "shapely", "concreteproperties",
          "sectionproperties", "openpyxl", "matplotlib", "pyvista", "plotly", "pylatex", "docx", "pypdf", "pymupdf",
          "ezdxf", "yaml", "psutil"]


def checks() -> list[tuple[str, str, str]]:
    """(state, what, detail); state OK, WARN (a feature is missing) or FAIL (it cannot work)."""
    out = [("OK" if sys.version_info[:2] == (3, 12) else "FAIL", "Python 3.12", sys.version.split()[0])]
    for name in NEEDED:
        try:
            module = importlib.import_module(name)
            out.append(("OK", name, str(getattr(module, "__version__", ""))))
        except Exception as error:  # noqa: BLE001 - a broken package must not stop the list
            out.append(("FAIL", name, f"{type(error).__name__}: {error}"))
    out.append(_opensees())
    try:
        from osd.design.members import DesignOptions  # noqa: F401
        from etabs_api.workflows import design_loop  # noqa: F401
        out.append(("OK", "design code (sdt copy)", _sdt()))
    except Exception as error:  # noqa: BLE001
        out.append(("FAIL", "design code (sdt copy)", str(error)))
    tex = shutil.which("pdflatex") or shutil.which("latexmk")
    out.append(("OK" if tex else "WARN", "LaTeX (calculation PDFs)", tex or "not found: MiKTeX is needed for `report`"))
    etabs = Path(os.environ.get("ETABS_PROGRAM_PATH", r"C:\Program Files\Computers and Structures\ETABS 22\ETABS.exe"))
    out.append(("OK" if etabs.exists() else "WARN", "ETABS (optional: etabs, compare)",
                str(etabs) if etabs.exists() else "not found; set ETABS_PROGRAM_PATH"))
    consoles = sorted(Path(r"C:\Program Files\Autodesk").glob("AutoCAD */accoreconsole.exe"))
    out.append(("OK" if consoles else "WARN", "AutoCAD core console (DWG and plots)",
                str(consoles[-1]) if consoles else "not found: drawings stay DXF"))
    try:
        import psutil
        free = psutil.virtual_memory().available / 2 ** 30
        out.append(("OK" if free > 2 else "WARN", "Free memory", f"{free:.1f} GB"))
    except ImportError:
        pass
    return out


def _opensees() -> tuple[str, str, str]:
    """A 3 m cantilever: P L^3 / 3 E I."""
    try:
        import openseespy.opensees as ops
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0.0, 0.0), ops.node(2, 3000.0, 0.0)
        ops.fix(1, 1, 1, 1)
        ops.geomTransf("Linear", 1)
        ops.element("elasticBeamColumn", 1, 1, 2, 1e5, 25000.0, 1e9, 1)
        ops.timeSeries("Linear", 1), ops.pattern("Plain", 1, 1)
        ops.load(2, 0.0, -1000.0, 0.0)
        ops.system("BandGeneral"), ops.numberer("RCM"), ops.constraints("Plain")
        ops.integrator("LoadControl", 1.0), ops.algorithm("Linear"), ops.analysis("Static")
        ops.analyze(1)
        tip, wanted = ops.nodeDisp(2, 2), -1000.0 * 3000.0 ** 3 / (3 * 25000.0 * 1e9)
        ops.wipe()
        good = abs(tip / wanted - 1) < 1e-9
        return ("OK" if good else "FAIL", "OpenSees solves a cantilever", f"{tip:.4f} mm (exact {wanted:.4f})")
    except Exception as error:  # noqa: BLE001
        return ("FAIL", "OpenSees solves a cantilever", str(error))


def _sdt() -> str:
    import hashlib
    import json

    manifest = json.loads((paths.SDT / "MANIFEST.json").read_text("utf-8"))
    bad = [n for n, h in manifest["files"].items() if not (paths.SDT / n).exists()
           or hashlib.sha256((paths.SDT / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h]
    if bad:
        raise RuntimeError(f"{len(bad)} files differ from the sdt version they were copied from: {', '.join(bad[:4])}")
    return f"sdt {manifest["sdt_version"]}, {len(manifest['files'])} files unchanged"


def report() -> int:
    rows = checks()
    for state, what, detail in rows:
        print(f"[{state:4}] {what}: {detail}")
    return 1 if any(r[0] == "FAIL" for r in rows) else 0
