"""An OpenSees analysis that answers like an open ETABS model.

sdt reads ETABS through named tables and a few API calls. ``ModelTables`` serves the same
tables (N, mm, N-mm) from an :class:`osd.analysis.run.Analysis`, so the design code of sdt
runs on OpenSees results without a change.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pandas as pd

PATTERN_TYPES = {"Dead": 1, "Super Dead": 2, "Live": 3, "Reducible Live": 4, "Seismic": 5, "Wind": 6,
                 "Other": 8, "Roof Live": 11, "Seismic (Drift)": 61}
CASE_KINDS = {"LinStatic": "Linear Static", "LinRespSpec": "Response Spectrum"}
BEAM_COVER = 60.0                 # to the bar centre, as sdt sets up its beam sections
CARDINAL = {8: "8 (Top Center)", 10: "10 (Centroid)", 1: "1 (Bottom Left)", 2: "2 (Bottom Center)",
            7: "7 (Top Left)", 9: "9 (Top Right)"}



class ModelTables:
    """``connector`` for sdt. ``combinations``: sdt ``Combination`` objects, in order."""

    include_numeric_members = True
    is_connected = True

    def __init__(self, analysis, combinations, patterns: dict[str, str], model_path: str = "model"):
        self.a, self.b, self.mesh = analysis, analysis.building, analysis.mesh
        self.combinations, self.patterns = list(combinations), dict(patterns)
        self.model_path = model_path
        self._cache: dict[str, pd.DataFrame] = {}
        self._cases: list[str] = []
        self._combos: list[str] = []
        self._points()
        self.sap_model = _Model(self)
        self.analysis = SimpleNamespace(status=lambda: [{"case": n, "status": "Finished"} for n in self.a.names()],
                                        run=lambda: None)

    # ---- the calls sdt makes ----
    @contextmanager
    def extraction_units(self):
        yield

    def get_data(self, name: str, *_args, **_kwargs) -> pd.DataFrame:
        return self._read_database_table(name)

    def _read_database_table(self, name: str) -> pd.DataFrame:
        if name == "Joint Displacements":
            return self._displacements()
        if name.startswith("Element Forces"):
            return self._forces("beam" if "Beams" in name else "column")
        if name not in self._cache:
            build = _TABLES.get(name)
            if build is None:
                raise RuntimeError(f"No table {name!r} in this model")
            self._cache[name] = build(self)
        table = self._cache[name]
        if table.empty and name not in MAY_BE_EMPTY:
            raise RuntimeError(f"Table {name!r} is empty")
        return table.copy()

    # ---- geometry ----
    def _points(self) -> None:
        self.xyz = [tuple(p) for p in self.mesh.xyz]
        index = {tuple(round(c) for c in p): n for n, p in enumerate(self.xyz)}

        def point(p) -> str:
            key = tuple(round(c) for c in p)
            if key not in index:
                index[key] = len(self.xyz)
                self.xyz.append(tuple(p))
            return str(index[key] + 1)

        self.ends = {f.name: (str(self.mesh.node(f.i) + 1), str(self.mesh.node(f.j) + 1))
                     for f in self.b.frames.values()}
        self.floor_points = {s.name: [point((*p, self.b.level(s.story))) for p in s.outline]
                             for s in self.b.slabs.values()}
        self.bay = {}
        for kind, letter in (("beam", "B"), ("column", "C")):
            seen: dict[tuple, str] = {}
            for f in self.b.frames.values():
                if f.kind == kind:
                    key = tuple(round(c / 10) for p in f.points for c in p[:2])
                    self.bay[f.name] = seen.setdefault(key, f"{letter}{len(seen) + 1}")

    def story_of(self, z: float) -> str:
        for s in self.b.stories:
            if abs(s.elevation - z) < 1.0:
                return s.name
        return "Base"

    def _frames(self, kind: str) -> pd.DataFrame:
        bay = "BeamBay" if kind == "beam" else "ColumnBay"
        order = {s.name: -k for k, s in enumerate(self.b.stories)}      # ETABS lists the top story first
        frames = sorted((f for f in self.b.frames.values() if f.kind == kind), key=lambda f: order[f.story])
        return pd.DataFrame([{"UniqueName": f.name, "Story": f.story, bay: self.bay[f.name],
                              "UniquePtI": self.ends[f.name][0], "UniquePtJ": self.ends[f.name][1],
                              "Length": f.length, "GUID": f.name} for f in frames],
                            columns=["UniqueName", "Story", bay, "UniquePtI", "UniquePtJ", "Length", "GUID"])

    def _joints(self) -> pd.DataFrame:
        return pd.DataFrame([{"UniqueName": str(n + 1), "IsAuto": "No", "Story": self.story_of(p[2]),
                              "PointBay": str(n + 1), "IsSpecial": "No", "X": p[0], "Y": p[1], "Z": p[2],
                              "GUID": str(n + 1)} for n, p in enumerate(self.xyz)])

    def _by_frame(self, columns) -> pd.DataFrame:
        return pd.DataFrame([{"Story": f.story, "Label": self.bay[f.name], "UniqueName": f.name, **columns(f)}
                             for f in self.b.frames.values() if f.kind != "brace"])

    def _supports(self) -> pd.DataFrame:
        return pd.DataFrame([{"Story": self.story_of(self.xyz[n][2]), "Label": str(n + 1), "UniqueName": str(n + 1),
                              **{d: "Yes" if d in dofs else "No" for d in ("UX", "UY", "UZ", "RX", "RY", "RZ")}}
                             for n, dofs in self.mesh.supports.items()])

    def _stories(self) -> pd.DataFrame:
        z = [self.b.base, *[s.elevation for s in self.b.stories]]
        return pd.DataFrame([{"Tower": "T1", "Story": s.name, "Height": z[k + 1] - z[k]}
                             for k, s in enumerate(self.b.stories)][::-1])

    # ---- properties: those of steel members stay out, so that sdt has no concrete section for them ----
    @property
    def concrete(self) -> list:
        return [s for s in self.b.sections.values() if not s.steel]

    def _is_beam(self, section: str) -> bool:
        kinds = {f.kind for f in self.b.frames.values() if f.section == section}
        return "beam" in kinds if kinds else not section.startswith("C")

    def _rectangular(self) -> pd.DataFrame:
        return pd.DataFrame([{"Name": s.name, "Material": s.material, "t3": s.depth, "t2": s.width,
                              "DesignType": "Beam" if self._is_beam(s.name) else "Column"}
                             for s in self.concrete if not s.circular],
                            columns=["Name", "Material", "t3", "t2", "DesignType"])

    def _circular(self) -> pd.DataFrame:
        return pd.DataFrame([{"Name": s.name, "Material": s.material, "t3": s.depth, "DesignType": "Column"}
                             for s in self.concrete if s.circular],
                            columns=["Name", "Material", "t3", "DesignType"])

    def _beam_bars(self) -> pd.DataFrame:
        rows = [{"Name": s.name, "RebarMatL": f"fy{s.fy:g}", "RebarMatC": f"fy{s.fys:g}", "TopCover": BEAM_COVER,
                 "BotCover": BEAM_COVER, "TopIEndArea": 0.0, "TopJEndArea": 0.0, "BotIEndArea": 0.0,
                 "BotJEndArea": 0.0} for s in self.concrete if self._is_beam(s.name)]
        return pd.DataFrame(rows, columns=["Name", "RebarMatL", "RebarMatC", "TopCover", "BotCover", "TopIEndArea",
                                           "TopJEndArea", "BotIEndArea", "BotJEndArea"])

    def _column_bars(self) -> pd.DataFrame:
        rows = [{"Name": s.name, "RebarMatL": f"fy{s.fy:g}", "RebarMatC": f"fy{s.fys:g}",
                 "ReinfConfig": "Circular" if s.circular else "Rectangular", "IsSpiral": "Yes" if s.circular else "No",
                 "IsDesigned": "Yes", "Cover": s.cover, "NumBars3Dir": None if s.circular else 3,
                 "NumBars2Dir": None if s.circular else 5, "NumBarsCirc": 8 if s.circular else None,
                 "BarSizeLong": "20", "BarSizeCorn": "20", "BarSizeConf": "10", "SpacingConf": 150,
                 "NumCBars3": 3, "NumCBars2": 3}
                for s in self.concrete if not self._is_beam(s.name)]
        return pd.DataFrame(rows, columns=["Name", "RebarMatL", "RebarMatC", "ReinfConfig", "IsSpiral", "IsDesigned",
                                           "Cover", "NumBars3Dir", "NumBars2Dir", "NumBarsCirc", "BarSizeLong",
                                           "BarSizeCorn", "BarSizeConf", "SpacingConf", "NumCBars3", "NumCBars2"])

    def _rebar(self) -> pd.DataFrame:
        values = sorted({v for s in self.concrete for v in (s.fy, s.fys)})
        return pd.DataFrame({"Material": [f"fy{v:g}" for v in values], "Fy": values})

    def slab_section(self, slab) -> str:
        return f"S{slab.thickness:g}_{slab.material}"

    def _floors(self) -> pd.DataFrame:
        return pd.DataFrame([{"UniqueName": s.name, "Story": s.story, "FloorBay": s.name}
                             for s in self.b.slabs.values()], columns=["UniqueName", "Story", "FloorBay"])

    def _area_loads(self) -> pd.DataFrame:
        return pd.DataFrame([{"Story": s.story, "Label": s.name, "UniqueName": s.name, "LoadPattern": p,
                              "Dir": "Gravity", "Load": q} for s in self.b.slabs.values() for p, q in s.loads.items()],
                            columns=["Story", "Label", "UniqueName", "LoadPattern", "Dir", "Load"])

    # ---- cases and combinations ----
    def case_types(self) -> dict[str, str]:
        return {c.name: CASE_KINDS[c.kind] for c in self.a.cases}

    def _combination_table(self) -> pd.DataFrame:
        rows = []
        for c in self.combinations:
            kind = "Envelope" if c.envelope else "Linear Add"
            for k, (load, factor) in enumerate([*c.cases, *c.combos]):
                rows.append({"Name": c.name, "Type": kind if not k else None, "LoadName": load, "SF": float(factor)})
        return pd.DataFrame(rows, columns=["Name", "Type", "LoadName", "SF"])

    # ---- results ----
    def station_index(self) -> pd.DataFrame:
        """One row per output station: member, distance along it, element, distance along that."""
        if not hasattr(self, "_stations"):
            e = self.mesh.elements
            part = {k: n for ks in self.mesh.pieces.values() for n, k in enumerate(ks)}
            many = {name: len(ks) > 1 for name, ks in self.mesh.pieces.items()}
            index = self.a.station_index
            names = np.array([x.frame for x in e], dtype=object)
            element = np.array([f"{x.frame}-{part[k] + 1}" if many[x.frame] else x.frame for k, x in enumerate(e)],
                               dtype=object)
            start = np.array([x.start for x in e])
            self._stations = pd.DataFrame({"UniqueName": names[index], "Station": start[index] + self.a.station_x,
                                           "Element": element[index], "ElemStation": self.a.station_x})
        return self._stations

    def frame_force(self, cases: list[str]) -> pd.DataFrame:
        base, parts = self.station_index(), []
        wanted = set(cases)
        for c in self.a.cases:
            if c.name not in wanted:
                continue
            t = base.copy()
            t["OutputCase"] = c.name
            t["StepType"] = "Max" if c.kind == "LinRespSpec" else ("Step" if c.step else "Single Value")
            t["StepNumber"] = c.step or 0
            t[["P", "V2", "V3", "T", "M2", "M3"]] = c.F
            parts.append(t)
        return pd.concat(parts, ignore_index=True)

    def _forces(self, kind: str) -> pd.DataFrame:
        t = self.frame_force(self._cases)
        frames = {f.name: f for f in self.b.frames.values() if f.kind == kind}
        t = t[t["UniqueName"].isin(set(frames))].reset_index(drop=True)
        t.insert(0, "Story", t["UniqueName"].map({n: f.story for n, f in frames.items()}))
        t.insert(1, kind.capitalize(), t["UniqueName"].map(self.bay))
        types = self.case_types()
        t["CaseType"] = t["OutputCase"].map({n: "LinRespSpec" if v == "Response Spectrum" else "LinStatic"
                                             for n, v in types.items()})
        t["StepNumber"] = t["StepNumber"].where(t["StepType"] == "Step", None)
        t["StepType"] = t["StepType"].map({"Single Value": None, "Step": "Step By Step", "Max": "Max"})
        return t

    def expand(self, name: str) -> dict[str, float]:
        """The load cases of a linear combination and their factors."""
        found = {c.name: c for c in self.combinations}
        if name not in found:
            return {name: 1.0}
        out: dict[str, float] = defaultdict(float)
        for load, factor in [*found[name].cases, *found[name].combos]:
            for case, value in self.expand(load).items():
                out[case] += factor * value
        return dict(out)

    def _displacements(self) -> pd.DataFrame:
        """Joint displacements of the selected cases and combinations. A static combination with
        a stepped case gives a row per step; with a spectrum, Max and Min."""
        parts = []
        n = len(self.mesh.xyz)
        story = [self.story_of(p[2]) for p in self.mesh.xyz]
        for name, kind, step, U in [r for c in [*self._cases, *self._combos] for r in self.results(c, "U")]:
            t = pd.DataFrame(U[:n], columns=["Ux", "Uy", "Uz", "Rx", "Ry", "Rz"])
            t.insert(0, "Story", story)
            t.insert(1, "Label", [str(k + 1) for k in range(n)])
            t.insert(2, "UniqueName", [str(k + 1) for k in range(n)])
            t.insert(3, "OutputCase", name)
            t.insert(4, "CaseType", "Combination" if name in self._combos else "LinStatic")
            t.insert(5, "StepType", kind)
            t.insert(6, "StepNumber", step)
            parts.append(t)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["Story", "Label", "UniqueName", "OutputCase", "CaseType", "StepType", "StepNumber", "Ux", "Uy",
                     "Uz", "Rx", "Ry", "Rz"])

    def results(self, name: str, what: str) -> list[tuple[str, str | None, int | None, np.ndarray]]:
        """The results ``what`` ("U", "R", "W", "F") of a case or combination, one entry per step."""
        factors = self.expand(name)
        fixed, stepped, spectral = 0.0, {}, 0.0
        for case, factor in factors.items():
            for c in (c for c in self.a.cases if c.name == case):
                value = factor * getattr(c, what)
                if c.kind == "LinRespSpec":
                    spectral = spectral + np.abs(value)
                elif c.step:
                    stepped.setdefault(c.step, []).append(value)
                else:
                    fixed = fixed + value
        rows = [(k, fixed + sum(v)) for k, v in sorted(stepped.items())] or [(None, fixed)]
        out = []
        for step, value in rows:
            kind = "Step By Step" if step else None
            if np.ndim(spectral):
                out += [(name, "Max", step, value + spectral)]
                if len(factors) > 1:
                    out += [(name, "Min", step, value - spectral)]
            else:
                out.append((name, kind, step, value))
        return out


class _Model:
    """The few ``SapModel`` calls sdt makes while it extracts and designs."""

    def __init__(self, tables: ModelTables):
        t = self.tables = tables

        def select(kind):
            def set_names(names, *_):
                setattr(t, kind, [str(n) for n in names])
                return 0
            return set_names

        self.DatabaseTables = SimpleNamespace(
            SetLoadCasesSelectedForDisplay=select("_cases"), SetLoadCombinationsSelectedForDisplay=select("_combos"),
            SetLoadPatternsSelectedForDisplay=lambda *_: 0)
        names = list(t.patterns)
        self.LoadPatterns = SimpleNamespace(
            GetNameList=lambda *_: (len(names), names, 0),
            GetLoadType=lambda name, *_: (PATTERN_TYPES[t.patterns[name]], 0))
        combos = [c.name for c in t.combinations]
        self.RespCombo = SimpleNamespace(GetNameList=lambda *_: (len(combos), combos, 0))
        cases = t.a.names()
        self.LoadCases = SimpleNamespace(GetNameList=lambda *_: (len(cases), cases, 0))
        self.AreaObj = SimpleNamespace(
            GetPoints=lambda name, *_: (len(t.floor_points[name]), t.floor_points[name], 0),
            GetOpening=lambda name, *_: (t.b.slabs[name].opening, 0))
        self.FrameObj = SimpleNamespace(GetLocalAxes=lambda name, *_: (t.b.frames[name].angle, False, 0))
        stories = ["Base", *[s.name for s in t.b.stories]]
        z = [t.b.base, *[s.elevation for s in t.b.stories]]
        self.Story = SimpleNamespace(GetStories=lambda *_: (len(stories) - 1, stories, z,
                                                            [0.0, *np.diff(z).tolist()], 0))
        self._output: list[str] = []
        self.Results = SimpleNamespace(
            Setup=SimpleNamespace(DeselectAllCasesAndCombosForOutput=self._clear,
                                  SetCaseSelectedForOutput=self._choose, SetOptionMultiStepStatic=lambda *_: 0),
            FrameForce=self._frame_force)

    def _clear(self) -> int:
        self._output = []
        return 0

    def _choose(self, case, *_):
        self._output.append(case)
        return 0

    def _frame_force(self, *_):
        table = self.tables.frame_force(self._output)
        columns = ["UniqueName", "Station", "Element", "ElemStation", "OutputCase", "StepType", "StepNumber", "P", "V2",
                   "V3", "T", "M2", "M3"]
        return (len(table), *(table[c].tolist() for c in columns), 0)

    def GetModelFilename(self, *_) -> str:
        return self.tables.model_path

    def GetModelIsLocked(self) -> bool:
        return True

    def SetModelIsLocked(self, *_) -> int:
        return 0


# without slabs, or without concrete beams or columns: these come with their headings and no rows
MAY_BE_EMPTY = ("Shell Uniform Load Sets", "Floor Object Connectivity", "Slab Property Definitions", "Area Assignments - Section Properties",
                "Area Load Assignments - Uniform", "Frame Section Property Definitions - Concrete Rectangular",
                "Frame Section Property Definitions - Concrete Beam Reinforcing",
                "Frame Section Property Definitions - Concrete Column Reinforcing", "Material Properties - Concrete Data",
                "Material Properties - Rebar Data",
                "Beam Object Connectivity", "Column Object Connectivity")      # a steel roof alone on its supports has no column
_TABLES = {
    "Beam Object Connectivity": lambda t: t._frames("beam"),
    "Column Object Connectivity": lambda t: t._frames("column"),
    "Floor Object Connectivity": lambda t: t._floors(),
    "Point Object Connectivity": lambda t: t._joints(),
    "Story Definitions": lambda t: t._stories(),
    "Joint Assignments - Restraints": lambda t: t._supports(),
    "Frame Assignments - Section Properties": lambda t: t._by_frame(
        lambda f: {"Shape": "Steel" if t.b.sections[f.section].steel else "Concrete Circle" if t.b.sections[f.section].circular else "Concrete Rectangular",
                   "AutoSelect": "N.A.", "SectProp": f.section}),
    "Frame Assignments - Insertion Point": lambda t: t._by_frame(
        lambda f: {"CardinalPt": CARDINAL.get(f.cardinal, str(f.cardinal)), "Mirror2": "No", "Mirror3": "No",
                   "NoTransform": "Yes"}),
    # ETABS lists only turned frames; sdt 0.21.2 stops on an empty table, so all are listed here
    "Frame Assignments - Local Axes": lambda t: t._by_frame(lambda f: {"Angle": f.angle}),
    "Frame Assignments - Releases and Partial Fixity": lambda t: (
        lambda v: v[(v[["M3I", "M3J", "M2I", "M2J"]] == "Yes").any(axis=1)].reset_index(drop=True))(
        t._by_frame(lambda f: {f"{m}{e}": "Yes" if m in r.split() else "No" for e, r in
                               (("I", f.release_i), ("J", f.release_j)) for m in ("T", "M2", "M3")})),
    "Frame Section Property Definitions - Concrete Rectangular": lambda t: t._rectangular(),
    "Frame Section Property Definitions - Concrete Circle": lambda t: t._circular(),
    "Frame Section Property Definitions - Concrete Beam Reinforcing": lambda t: t._beam_bars(),
    "Frame Section Property Definitions - Concrete Column Reinforcing": lambda t: t._column_bars(),
    "Frame Section Property Definitions - Summary": lambda t: pd.DataFrame({"Name": list(t.b.sections)}),
    "Material Properties - Concrete Data": lambda t: pd.DataFrame(
        [{"Material": m.name, "Fc": m.fc} for m in t.b.materials.values() if not getattr(m, "steel", False)], columns=["Material", "Fc"]),
    "Material Properties - Rebar Data": lambda t: t._rebar(),
    "Slab Property Definitions": lambda t: pd.DataFrame(
        [{"Name": n, "Thickness": h} for n, h in {t.slab_section(s): s.thickness for s in t.b.slabs.values()}.items()],
        columns=["Name", "Thickness"]),
    "Area Assignments - Section Properties": lambda t: pd.DataFrame(
        [{"Story": s.story, "Label": s.name, "UniqueName": s.name, "SectProp": t.slab_section(s),
          "PropType": "Opening" if s.opening else "Slab"} for s in t.b.slabs.values()],
        columns=["Story", "Label", "UniqueName", "SectProp", "PropType"]),
    "Area Load Assignments - Uniform": lambda t: t._area_loads(),
    "Load Case Definitions - Summary": lambda t: pd.DataFrame(
        [{"Name": n, "Type": k} for n, k in t.case_types().items()]),
    "Load Combination Definitions": lambda t: t._combination_table(),
}
