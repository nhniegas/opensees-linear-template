"""An ETABS model read into a ``Building``, to compare whole buildings (master only, not a job tool).

    from from_etabs import read_building
    building, settings = read_building(definitions, results)

``definitions``: ETABS tables by name (N, mm) of the assignments, properties and loads. Covers what
the template models: concrete frames, shear walls, membrane slabs, rigid diaphragms. The frames keep
their ETABS names.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from osd.analysis.run import Settings  # noqa: E402
from osd.loads.lateral import Seismic, Wind  # noqa: E402
from osd.model.building import Building, Frame, PointLoad, Wall  # noqa: E402


def number(series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def by_name(table: pd.DataFrame | None) -> dict[str, dict]:
    return {} if table is None or table.empty else {str(r["UniqueName"]): r for r in table.to_dict("records")}


def corners(table: pd.DataFrame) -> dict[str, tuple[str, list[str]]]:
    """Area -> (story, joints); an area with more than four corners has more than one row."""
    out: dict[str, tuple[str, list[str]]] = {}
    for r in table.to_dict("records"):
        name = str(r["UniqueName"])
        story, points = out.setdefault(name, (str(r["Story"]), []))
        points += [str(r[f"UniquePt{k}"]) for k in range(1, 5) if r[f"UniquePt{k}"] not in (None, "", "None")]
    return out


def exact_weights(d: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Unit weight of each concrete from the weight of its columns: the material table shows two
    digits only (2.4E-05 for 2.3563E-05, 1.9 % of the weight of the building)."""
    listed = d.get("Material List by Section Property")
    if listed is None:
        return {}
    names = d["Frame Section Property Definitions - Concrete Rectangular"].set_index("Name")
    out = {}
    for r in listed[listed["ObjectType"] == "Column"].to_dict("records"):
        if r["Section"] in names.index:
            q = names.loc[r["Section"]]
            out[str(q["Material"])] = float(r["Weight"]) / (float(q["t2"]) * float(q["t3"]) * float(r["Length"]))
    return out


def read_building(d: dict[str, pd.DataFrame], title: str = "") -> tuple[Building, Settings]:
    b = Building(title)
    s = d["Story Definitions"]
    base = float(d["Tower and Base Story Definitions"]["BSElev"].iloc[0])
    b.set_stories(base, list(zip(s["Story"].astype(str), number(s["Height"])))[::-1])
    p = d["Point Object Connectivity"]
    xyz = {str(n): (float(x), float(y), float(z)) for n, x, y, z in zip(p["UniqueName"], p["X"], p["Y"], p["Z"])}

    basic = d["Material Properties - Basic Mechanical Properties"].set_index("Material")
    heavier = exact_weights(d)
    for r in d["Material Properties - Concrete Data"].to_dict("records"):
        m = basic.loc[r["Material"]]
        b.concrete(str(r["Material"]), float(r["Fc"]), E=float(m["E1"]), nu=float(m["U12"]), weight=heavier.get(str(r["Material"]), float(m["UnitWeight"])))
    fy = dict(zip(d["Material Properties - Rebar Data"]["Material"], number(d["Material Properties - Rebar Data"]["Fy"])))
    bars = {str(r["Name"]): r for k in ("Beam", "Column") for r in
            d[f"Frame Section Property Definitions - Concrete {k} Reinforcing"].to_dict("records")}

    def steel(name: str) -> dict:
        r = bars.get(name)
        return {} if r is None else {"fy": fy[r["RebarMatL"]], "fys": fy[r["RebarMatC"]]}

    used = set(d["Frame Assignments - Section Properties"]["SectProp"])
    for r in d["Frame Section Property Definitions - Concrete Rectangular"].to_dict("records"):
        if r["Name"] in used:
            b.section(r["Name"], r["Material"], float(r["t2"]), float(r["t3"]), **steel(r["Name"]))
    for r in d["Frame Section Property Definitions - Concrete Circle"].to_dict("records"):
        if r["Name"] in used:
            b.section(r["Name"], r["Material"], float(r["t3"]), float(r["t3"]), circular=True, **steel(r["Name"]))

    for r in d["Load Pattern Definitions"].to_dict("records"):
        if r["IsAuto"] == "No" and r["Type"] not in ("Seismic", "Seismic (Drift)", "Wind"):
            b.pattern(str(r["Name"]), str(r["Type"]), float(r["SelfWtMult"]))
    b.mass_source = {str(n): float(f) for n, f in zip(d["Mass Source Definition"]["LoadPattern"],
                                                      d["Mass Source Definition"]["Multiplier"])}
    t = d["P-Delta Option Definition"]
    b.pdelta = {str(n): float(f) for n, f in zip(t["LoadPattern"], t["ScaleFactor"])}

    section, mods, angle, ends, release, insertion = (by_name(d.get("Frame Assignments - " + n)) for n in (
        "Section Properties", "Property Modifiers", "Local Axes", "End Length Offsets", "Releases and Partial Fixity",
        "Insertion Point"))
    for kind in ("Beam", "Column"):
        for r in d[f"{kind} Object Connectivity"].to_dict("records"):
            n = str(r["UniqueName"])
            m = {k: float(mods[n][c]) for k, c in (("A", "AMod"), ("J", "JMod"), ("I22", "I2Mod"), ("I33", "I3Mod"),
                                                   ("V2", "A2Mod"), ("V3", "A3Mod"), ("W", "WMod"))} if n in mods else {}
            free = {e: " ".join(k for k in ("T", "M2", "M3") if n in release and release[n][k + e] == "Yes") for e in "IJ"}
            b.frames[n] = Frame(n, kind.lower(), str(r["Story"]), xyz[str(r["UniquePtI"])], xyz[str(r["UniquePtJ"])],
                                str(section[n]["SectProp"]), float(angle[n]["Angle"]) if n in angle else 0.0, m,
                                free["I"], free["J"], float(ends[n]["RigidFact"]),
                                int(str(insertion[n]["CardinalPt"]).split()[0]))

    areas = by_name(d["Area Assignments - Section Properties"])
    floor_of = by_name(d["Area Assignments - Diaphragms"])
    turned = by_name(d["Area Assignments - Local Axes"])
    slabs = {str(r["Name"]): r for r in d["Slab Property Definitions"].to_dict("records")}
    loads: dict[str, dict[str, float]] = {}
    for r in d["Area Load Assignments - Uniform"].to_dict("records"):
        own = loads.setdefault(str(r["UniqueName"]), {})
        own[str(r["LoadPattern"])] = own.get(str(r["LoadPattern"]), 0.0) + float(r["Load"])
    skipped = []
    floors = corners(d["Floor Object Connectivity"])
    if "Null Area Object Connectivity" in d:             # ETABS lists the openings there
        floors.update(corners(d["Null Area Object Connectivity"]))
    for n, (story, points) in floors.items():
        if n not in areas:
            skipped.append(n)
            continue
        outline = [xyz[q][:2] for q in points]
        name = str(areas[n]["SectProp"])
        if areas[n]["PropType"] == "Opening":
            b.slab(n, outline, story, 0.0, "", opening=True)
            continue
        prop = slabs[name]
        b.slab(n, outline, story, float(prop["Thickness"]), str(prop["Material"]), one_way=prop["OneWayLoad"] == "Yes",
               span_angle=float(turned[n]["Angle"]) if n in turned else 0.0, loads=loads.get(n, {}),
               diaphragm=str(floor_of[n]["Diaphragm"]) if n in floor_of else "None")
    # where two slabs overlap ETABS keeps one, here the smaller: the weight and the loads of the other are gone
    floor = [(x, Polygon(x.outline).buffer(0)) for x in b.slabs.values() if not x.opening]
    for x, p in floor:
        for y, q in floor:
            if x is not y and x.story == y.story and (p.area, x.name) > (q.area, y.name) and p.intersection(q).area > 1e5:
                x.holes.append(list(y.outline))
                print(f"slab {x.name}: {p.intersection(q).area / 1e6:.1f} m2 under slab {y.name} left out, as in ETABS")
    # ETABS takes the load off only where an opening lies inside one slab; one that crosses the edge
    # between two slabs leaves the load on (seen in the story masses of a full-size model)
    shapes = {x.name: (x.story, Polygon(x.outline).buffer(5.0)) for x in b.slabs.values() if not x.opening}
    for n in [x.name for x in b.slabs.values() if x.opening]:
        hole = Polygon(b.slabs[n].outline)
        if not any(story == b.slabs[n].story and shape.covers(hole) for story, shape in shapes.values()):
            del b.slabs[n]
    if skipped:
        print("areas with no section, left out:", len(skipped))
    if "Wall Object Connectivity" in d:
        props = {str(r["Name"]): r for r in d["Wall Property Definitions - Specified"].to_dict("records")}
        stiff = by_name(d.get("Area Assignments - Stiffness Modifiers"))
        for n, (story, points) in corners(d["Wall Object Connectivity"]).items():
            q = np.array([xyz[x] for x in points])
            low = q[q[:, 2] < q[:, 2].mean()]
            prop, m = props[str(areas[n]["SectProp"])], stiff.get(n)
            b.walls[n] = Wall(n, story, tuple(low[0, :2]), tuple(low[1, :2]), float(q[:, 2].min()), float(q[:, 2].max()),
                              float(prop["Thickness"]), str(prop["Material"]), n,
                              {k: float(m[k + "Mod"]) if m else 1.0 for k in ("f11", "f22", "f12", "m11", "m22", "m12")})
    b.wall_mesh = 1e9                       # as in ETABS: one element for a wall panel unless it is meshed
    b.loose_joints = True
    b.bare_edges_carry = True
    for story in {str(r["Story"]) for r in floor_of.values() if r["Diaphragm"] != "None"}:
        b.diaphragms[story] = next(str(r["Diaphragm"]) for r in floor_of.values()
                                   if r["Story"] == story and r["Diaphragm"] != "None")

    # a curved beam is taken along its chord; ETABS joins it to others at its two ends only
    t = d["Beam Object Connectivity"]
    for n in t["UniqueName"][~t["CurveType"].isin(["Straight", "None", None])] if "CurveType" in t else ():
        b.frames[str(n)].joined = False
        print(f"beam {n} is curved: along its chord here, joined at its ends")
    t = d.get("Frame Loads Assignments - Distributed")
    for r in [] if t is None else t.to_dict("records"):
        frame = b.frames[str(r["UniqueName"])]
        way = {"Gravity": "down", "Global-X": "X", "Global-Y": "Y", "Local-2": "2", "Local-3": "3"}[str(r["Dir"])]
        b.line_load(frame.name, str(r["LoadPattern"]), float(r["ForceA"]), float(r["ForceB"]),
                    float(r["RelDistA"]) * frame.length, float(r["RelDistB"]) * frame.length, way)
    t = d.get("Frame Loads Assignments - Point")
    for r in [] if t is None else t.to_dict("records"):
        if r["LoadType"] != "Force" or r["Dir"] != "Gravity":
            raise ValueError(f"point load on {r['UniqueName']}: only gravity forces are read, not {r['LoadType']} {r['Dir']}")
        f = b.frames[str(r["UniqueName"])]
        at = tuple(float(x) for x in np.array(f.i) + float(r["RelDist"]) * np.subtract(f.j, f.i))
        b.point_loads.append(PointLoad(at, str(r["LoadPattern"]), (0.0, 0.0, -float(r["Force"]), 0.0, 0.0, 0.0)))
    t = d.get("Joint Loads Assignments - Force")
    for r in [] if t is None else t.to_dict("records"):
        if str(r["LoadPattern"]) in b.patterns:
            b.point_loads.append(PointLoad(xyz[str(r["UniqueName"])], str(r["LoadPattern"]), tuple(
                float(r[k]) for k in ("FX", "FY", "FZ", "MX", "MY", "MZ"))))
    for r in d["Joint Assignments - Restraints"].to_dict("records"):
        b.supports[xyz[str(r["UniqueName"])]] = " ".join(k for k in ("UX", "UY", "UZ", "RX", "RY", "RZ") if r[k] == "Yes")
    return b, read_settings(d)


def read_settings(d: dict[str, pd.DataFrame]) -> Settings:
    e = d["Load Pattern Definitions - Auto Seismic - UBC 97"].iloc[0]
    winds = d["Load Pattern Definitions - Auto Wind - ASCE 7-10"]
    winds = winds[(winds["IsAuto"] == "No") & winds["Exposure"].isin(["Diaphragms"])]
    w = winds.iloc[0]
    same = [c for c in ("WindSpeed", "ExpType", "kzt", "GustFact", "Kd", "BotStory", "TopStory", "Parapet") if winds[c].nunique() > 1]
    if same:
        print("wind patterns differ in", ", ".join(same), "- the first is used for all")
    seismic = Seismic(ca=float(e["Ca"]), cv=float(e["Cv"]), r=float(e["R"]), importance=float(e["I"]),
                      bottom=str(e["BotStory"]), top=str(e["TopStory"]),
                      period_cap=1.4)
    # with typed Ca and Cv ETABS caps the period at 1.4 TA in some models and at 1.3 TA in others: from its run
    top = d["Story Definitions"]
    heights = pd.to_numeric(top["Height"])
    names = [str(x) for x in top["Story"]]
    level = {n: float(heights.iloc[k:].sum()) for k, n in enumerate(names)}
    used = pd.to_numeric(e.get("TUsed"), errors="coerce")
    if used is not None and np.isfinite(used):
        ta = seismic.ct * ((level[seismic.top] - level.get(seismic.bottom, 0.0)) / 1000) ** 0.75
        seismic.period_cap = next((c for c in (1.3, 1.4) if abs(float(used) / ta - c) < 0.01), 1.4)
    wind = Wind(speed_mph=float(w["WindSpeed"]), exposure=str(w["ExpType"]), kzt=float(w["kzt"]), gust=float(w["GustFact"]),
                kd=float(w["Kd"]), bottom=str(w["BotStory"]), top=str(w["TopStory"]),
                parapet=float(w["ParapetHt"] or 0.0) if w["Parapet"] == "Yes" else 0.0, drop_undiaphragmed=True)
    t = d["Load Case Definitions - Response Spectrum"]
    spectra = {str(r["Name"]): ("X" if r["LoadName"] == "U1" else "Y", float(r["TransAccSF"])) for r in t.to_dict("records")}
    modes = int(float(d["Modal Case Definitions - Eigen"]["MaxModes"].dropna().iloc[0]))
    return Settings(seismic=seismic, wind=wind, wind_cases=tuple(winds["Name"].astype(str)), spectra=spectra, modes=modes)
