"""ETABS results of a benchmark model COPY, and sdt's design on them -> reference pickles.

    python benchmarks/make_reference.py <model copy.EDB> <reference folder>
"""
import json
import sys
import time
from pathlib import Path

import osd  # noqa: F401
from osd.etabs.reader import read_model, save
from osd.etabs.session import private_etabs

SETTINGS = json.loads((Path(__file__).parent / "design_settings.json").read_text("utf-8"))


def main(model: str, folder: str) -> None:
    start = time.time()
    with private_etabs(model) as connector:
        data = read_model(connector)
        save(data, Path(folder) / "etabs_cases.pkl")
        print({k: len(v) for k, v in data.items()}, round(time.time() - start), "s", flush=True)
        from design.concrete.workflow import extract
        from etabs_api.workflows.analysis_forces import ForceOptions

        combos = [str(n) for n in connector.sap_model.RespCombo.GetNameList(0, [])[1]]
        uls = [c for c in combos if c.startswith("ULS")]
        connector.include_numeric_members = False
        options = ForceOptions(reduce_live=True, pattern_factor=0.75, tributary="geometric", code="NSCP")
        tables, notes = extract(connector, uls, options)
        save({"tables": tables, "combos": uls, "notes": notes}, Path(folder) / "etabs_design_tables.pkl")
        print({k: len(v) for k, v in tables.items()}, notes)
    print("total", round(time.time() - start), "s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
