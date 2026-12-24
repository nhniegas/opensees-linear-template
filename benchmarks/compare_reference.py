"""Compare an OpenSees analysis with the ETABS tables read by ``make_reference.py``.

    python benchmarks/compare_reference.py t34
"""
from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
FORCES = ["P", "V2", "V3", "T", "M2", "M3"]


def load_model(folder: Path):
    spec = importlib.util.spec_from_file_location("model", folder / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def force_table(a) -> pd.DataFrame:
    """ETABS layout: one row per case, step and station, the station measured along the frame."""
    e = a.mesh.elements
    frame = np.array([x.frame for x in e])[a.station_index]
    start = np.array([x.start for x in e])[a.station_index]
    piece = {k: n for ks in a.mesh.pieces.values() for n, k in enumerate(ks)}
    part = np.array([piece[k] for k in a.station_index])
    out = []
    for c in a.cases:
        t = pd.DataFrame(c.F, columns=FORCES)
        t.insert(0, "x", start + a.station_x)
        t.insert(0, "part", part)
        t.insert(0, "frame", frame)
        t.insert(0, "step", c.step or 0)
        t.insert(0, "case", c.name)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def etabs_table(d) -> pd.DataFrame:
    keep = []
    for name in ("Element Forces - Beams", "Element Forces - Columns"):
        t = d[name].copy()
        t["step"] = pd.to_numeric(t["StepNumber"], errors="coerce").fillna(0).astype(int)
        t = t[t["CaseType"].isin(["LinStatic", "LinRespSpec"])]
        size = t["UniqueName"].astype(str).str.len()              # elements are "name" or "name-1", "name-2"
        rest = [e[n + 1:] for e, n in zip(t["Element"].astype(str), size)]
        t["part"] = [int(r) - 1 if r.isdigit() else 0 for r in rest]
        t = t.rename(columns={"OutputCase": "case", "UniqueName": "frame", "Station": "x"})
        for c in ["x", *FORCES]:
            t[c] = pd.to_numeric(t[c])
        keep.append(t[["case", "step", "frame", "part", "x", *FORCES]])
    return pd.concat(keep, ignore_index=True)


def member_report(ours: pd.DataFrame, ref: pd.DataFrame, show: int = 12) -> pd.DataFrame:
    """Per case and force: the largest difference over the largest force of that member and case,
    for members whose force counts (over 2 % of the largest in the case)."""
    key = ["case", "step", "frame", "part", "n"]
    for t in (ours, ref):
        t["n"] = t.groupby(["case", "step", "frame", "part"]).cumcount()
    m = ref.merge(ours, on=key, suffixes=("", "_o"), how="left")
    lost = m["x_o"].isna().sum()
    off = (m["x"] - m["x_o"]).abs().max()
    print(f"stations: ETABS {len(ref)}, ours {len(ours)}, not matched {lost}, largest station offset {off:.2f} mm")
    rows = []
    for f in FORCES:
        g = m.assign(d=(m[f] - m[f + "_o"]).abs(), a=m[f].abs()).groupby(["case", "step", "frame"])[["d", "a"]].max()
        top = g.groupby(level=["case", "step"])["a"].transform("max")
        g = g[(g["a"] > 0.02 * top) & (g["a"] > 1.0)]
        g["pct"] = 100 * g["d"] / g["a"]
        g["force"] = f
        rows.append(g.reset_index())
    r = pd.concat(rows)
    print(r.pivot_table(index="case", columns="force", values="pct", aggfunc="max")[FORCES].round(2).to_string())
    print("share of member forces within 3 %:", round(100 * (r["pct"] <= 3).mean(), 2), "%")
    print(r[r["pct"] > 3].sort_values("pct", ascending=False).head(show).round(2).to_string())
    return r


def pier_report(a, d) -> None:
    """Pier forces: the difference over the largest force of that pier and case."""
    t = d["Pier Forces"].copy()
    t["step"] = pd.to_numeric(t["StepNumber"], errors="coerce").fillna(0).astype(int)
    t = t[t["CaseType"].isin(["LinStatic", "LinRespSpec"])].rename(columns={"OutputCase": "case"})
    for c in FORCES:
        t[c] = pd.to_numeric(t[c])
    rows = [{"case": c.name, "step": c.step or 0, "Story": k.story, "Pier": k.pier, "Location": k.location,
             **dict(zip(FORCES, c.W[n]))} for c in a.cases for n, k in enumerate(a.piers)]
    m = t.merge(pd.DataFrame(rows), on=["case", "step", "Story", "Pier", "Location"], suffixes=("", "_o"))
    print(f"piers: ETABS {len(t)} rows, matched {len(m)}")
    out = {}
    for f in ("P", "V2", "M3"):
        g = m.assign(d=(m[f] - m[f + "_o"]).abs(), a=m[f].abs()).groupby(["case", "step", "Pier"])[["d", "a"]].max()
        g = g[g["a"] > 0.05 * g.groupby(level=["case", "step"])["a"].transform("max")]
        out[f] = (100 * g["d"] / g["a"]).groupby(level="case").max()
    print("largest pier difference, %\n", pd.DataFrame(out).round(2).to_string())
    q = m[(m.case.isin(["SELFWEIGHT", "EQXPE", "EQYPE"]))]
    print(q[["case", "Story", "Pier", "Location", "P", "P_o", "V2", "V2_o", "M3", "M3_o"]].round(0).to_string())


def main(name: str) -> None:
    folder = HERE / name
    from osd.analysis.run import analyze
    module = load_model(folder)
    a = analyze(module.build(), module.settings(), print)
    print(f"analysed in {a.seconds:.1f} s")
    d = pickle.load(open(folder / "reference" / "etabs_cases.pkl", "rb"))
    rs = d["Load Case Definitions - Response Spectrum"].set_index("Name")["TransAccSF"].astype(float)
    for c in a.cases:                       # compare the spectrum cases at the scale ETABS ran them with
        if c.kind == "LinRespSpec":
            k = rs[c.name] / a.scales[c.name]
            c.F, c.W, c.R, c.story, c.U = c.F * k, c.W * k, c.R * k, c.story * k, c.U * k
            a.scales[c.name] = rs[c.name]
    s = d["Mass Summary by Diaphragm"].set_index("Story")
    for f in a.engine.floors:
        r = s.loc[f.story].astype(object)
        print(f"{f.story:4} mass {f.mass:9.4f} / {r.MassX}   MMI {f.inertia:.6g} / {r.MMI}   "
              f"CM {f.x:.1f},{f.y:.1f} / {r.XM},{r.YM}")
    t = pd.to_numeric(d["Modal Periods And Frequencies"]["Period"]).to_numpy()
    print("T    ours ", np.round(a.modes.periods, 3)), print("T    ETABS", t)
    base = d["Base Reactions"]
    for c in a.cases:
        r = base[(base.OutputCase == c.name) & ((base.StepNumber.astype(str) == str(c.step)) if c.step else True)]
        if c.kind == "LinStatic" and len(r) and (c.step or 1) < 3:
            total = c.R.sum(axis=0)
            print(f"{c.name:15}{c.step or '':3} " + "  ".join(
                f"{total[k]:12.0f}/{float(r.iloc[0][n]):12.0f}" for k, n in enumerate(("FX", "FY", "FZ"))))
        elif len(r) and c.kind != "LinStatic":
            print(f"{c.name:15}    story V", np.round(c.story[0], 0), "/", r.iloc[0].FX, r.iloc[0].FY, r.iloc[0].MZ,
                  " scale", round(a.scales[c.name], 2))
    member_report(force_table(a), etabs_table(d))
    if a.piers and "Pier Forces" in d:
        pier_report(a, d)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "t34")
