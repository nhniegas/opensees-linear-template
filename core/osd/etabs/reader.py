"""Read the analysis results the comparison needs from an ETABS model."""
from __future__ import annotations

import pickle
from pathlib import Path

TABLES = """
Story Definitions|Point Object Connectivity|Beam Object Connectivity|Column Object Connectivity
Floor Object Connectivity|Wall Object Connectivity|Objects and Elements - Joints|Objects and Elements - Frames
Load Pattern Definitions - Auto Seismic - UBC 97|Load Pattern Definitions - Auto Wind - ASCE 7-10
Load Case Definitions - Summary|Load Combination Definitions|Load Case Definitions - Response Spectrum
Mass Summary by Diaphragm|Mass Summary by Story|Assembled Joint Masses|Centers Of Mass And Rigidity
Base Reactions|Joint Reactions|Joint Displacements|Diaphragm Center Of Mass Displacements
Diaphragm Forces|Story Forces|Story Drifts|Story Max Over Avg Drifts|Story Max Over Avg Displacements
Story Stiffness|Pier Forces|Pier Section Properties|Modal Periods And Frequencies
Modal Participating Mass Ratios|Response Spectrum Modal Info|Functions - Response Spectrum - UBC 97
Functions - Response Spectrum - User Defined|Frame Assignments - Section Properties
Frame Assignments - Insertion Point|Frame Assignments - End Length Offsets|Frame Assignments - Local Axes
Element Forces - Beams|Element Forces - Columns|Element Forces - Braces|Objects and Elements - Shells
""".strip().replace("\n", "|").split("|")
FLOORS = ("Mass Summary by Diaphragm", "Centers Of Mass And Rigidity", "Diaphragm Center Of Mass Displacements", "Diaphragm Forces",
          "Story Drifts", "Story Max Over Avg Drifts", "Story Max Over Avg Displacements", "Story Stiffness", "Story Forces")


def read_model(connector, analyse: bool = True) -> dict:
    """Every available table of ``TABLES`` for every load case, N-mm."""
    from etabs_api.core.helpers import as_list

    model = connector.sap_model
    if analyse:
        model.Analyze.SetRunCaseFlag("", True, True)
        if model.Analyze.RunAnalysis() != 0:
            raise RuntimeError("ETABS could not run the analysis")
    database = model.DatabaseTables
    available = {str(n) for n in as_list(database.GetAvailableTables(0, [], [], [])[1])}
    cases = [str(n) for n in as_list(model.LoadCases.GetNameList(0, [])[1])]
    database.SetLoadCasesSelectedForDisplay(cases)
    database.SetLoadCombinationsSelectedForDisplay([])
    out = {}
    for name in (n for n in TABLES if n in available):
        try:
            out[name] = connector._read_database_table(name)
        except RuntimeError:                               # ETABS offers these for a building without a rigid floor too, then fails
            if name not in FLOORS:
                raise
    out["_missing"] = [name for name in TABLES if name not in out]
    return out


def save(data: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(data, handle)
