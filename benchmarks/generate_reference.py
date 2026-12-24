"""Build a benchmark in a private ETABS, analyse it and keep its result tables.

    python benchmarks/generate_reference.py wall1
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "core"), str(HERE)]


def main(name: str) -> None:
    from compare_reference import load_model

    from osd.paths import use_sdt
    use_sdt()
    from osd.etabs.generate import write_model
    from osd.etabs.reader import read_model, save
    from osd.etabs.session import private_etabs

    start = time.time()
    module = load_model(HERE / name)
    with private_etabs() as connector:
        problems = write_model(connector.sap_model, module.build(), module.settings(),
                               HERE / name / "output" / "etabs" / f"{name}.EDB")
        print("problems:", problems, f"{time.time() - start:.0f} s")
        data = read_model(connector)
        save(data, HERE / name / "reference" / "etabs_cases.pkl")
    print("tables", len(data), "missing", data["_missing"], f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1])
