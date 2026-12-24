"""Compare an OpenSees analysis with the ETABS tables read by ``make_reference.py``.

    python benchmarks/compare_reference.py t34
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
from osd.etabs.compare import FORCES, compare_with, force_table  # noqa: E402, F401


def load_model(folder: Path):
    spec = importlib.util.spec_from_file_location("model", folder / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(name: str) -> None:
    from osd.analysis.run import analyze

    folder = HERE / name
    module = load_model(folder)
    a = analyze(module.build(), module.settings(), print)
    print(f"analysed in {a.seconds:.1f} s")
    (folder / "output").mkdir(exist_ok=True)
    compare_with(a, folder / "reference" / "etabs_cases.pkl", folder / "output")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "t34")
