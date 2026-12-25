"""An OpenSees analysis against the ETABS run of the same model (``osd compare``).

Limits: 1 % on global results, 3 % on member forces that count. What is outside is listed, never tuned.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

FORCES = ["P", "V2", "V3", "T", "M2", "M3"]
GLOBAL, MEMBER = 1.0, 3.0               # %


def force_table(a) -> pd.DataFrame:
    """ETABS layout: one row per case, step and station, the station measured along the frame."""
    from osd.etabs.generate import objects, turned

    e = a.mesh.elements
    names, starts, parts, back = [""] * len(e), np.zeros(len(e)), np.zeros(len(e), int), {}
    ends = np.zeros(len(e))                                # length of the object, where ETABS runs it from J to I
    for name, f, p, q, start, long, *_ in objects(a.building):
        own = [k for k in a.mesh.pieces[f.name] if start - 1.0 <= e[k].start < start + long - 1.0]
        for n, k in enumerate(own):
            names[k], starts[k], parts[k] = name, e[k].start - start, n
            if turned(p, q):
                ends[k], parts[k] = long, len(own) - 1 - n
            if e[k].tangent is not None:                  # ETABS has the forces along the straight piece
                back[k] = np.transpose(e[k].to_tangent(), (0, 2, 1))
    frame, start, part = np.array(names)[a.station_index], starts[a.station_index], parts[a.station_index]
    first = np.searchsorted(a.station_index, np.arange(len(e) + 1))
    x, turns = start + a.station_x, ends[a.station_index] > 0
    x = np.where(turns, ends[a.station_index] - x, x)
    order = np.concatenate([np.arange(first[k], first[k + 1])[::-1 if ends[k] else 1] for k in range(len(e))])
    out = []
    for c in a.cases:
        F = c.F.copy()
        for rows in a.floor_chords:                        # ETABS has no axial force in what lies in a rigid floor
            F[rows, 0] = 0.0
        for k, turn in back.items():
            # an absolute (spectrum) result cannot be turned back: those rows are left out
            F[first[k]:first[k + 1]] = (np.einsum("sij,sj->si", turn, F[first[k]:first[k + 1]]) if c.kind == "LinStatic" else np.nan)
        if c.kind == "LinStatic":
            F[np.ix_(turns, [1, 4])] *= -1                 # V2 and M2 of the other end
        t = pd.DataFrame(F, columns=FORCES)
        t.insert(0, "x", x)
        t.insert(0, "part", part)
        t.insert(0, "frame", frame)
        t.insert(0, "step", c.step or 0)
        t.insert(0, "case", c.name)
        out.append(t.iloc[order])
    return pd.concat(out, ignore_index=True)


def etabs_table(d) -> pd.DataFrame:
    keep = []
    for name in ("Element Forces - Beams", "Element Forces - Columns", "Element Forces - Braces"):   # a brace: part of an arch
        if name not in d or not len(d[name]):
            continue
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


def _at_stations(ours: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Our forces at the stations of ETABS, by straight lines, in the members where it has other stations."""
    by = ["case", "step", "frame", "part"]
    a, c = (t.groupby(by).size() for t in (ours, ref))
    both = a.index.intersection(c.index)
    odd = set(both[(a[both] != c[both]).to_numpy()].get_level_values("frame"))
    if not odd:
        return ours
    out, mine = [ours[~ours["frame"].isin(odd)]], ours[ours["frame"].isin(odd)].groupby(by)
    for k, t in ref[ref["frame"].isin(odd)].groupby(by):
        if k in mine.groups:
            g = mine.get_group(k)
            out.append(t[[*by, "n", "x"]].assign(**{f: np.interp(t["x"], g["x"], g[f]) for f in FORCES}))
    return pd.concat(out, ignore_index=True)


def member_report(ours: pd.DataFrame, ref: pd.DataFrame, show: int = 12, print=print, member: dict | None = None) -> pd.DataFrame:
    """Per case and force: the largest difference over the largest force of that member and case,
    for members whose force counts (over 2 % of the largest in the case). ``member``: the curved beam that an
    object of ETABS is a piece of; its pieces count as one member."""
    key = ["case", "step", "frame", "part", "n"]
    for t in (ours, ref):
        t["n"] = t.groupby(["case", "step", "frame", "part"]).cumcount()
    ours = _at_stations(ours, ref)
    m = ref.merge(ours, on=key, suffixes=("", "_o"), how="left")
    m["frame"] = m["frame"].replace(member or {})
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
    print(r.pivot_table(index="case", columns="force", values="pct", aggfunc="max").reindex(columns=FORCES).round(2).to_string())
    print(f"share of member forces within 3 %: {100 * (r['pct'] <= 3).mean():.2f} %")
    print(r[r["pct"] > 3].sort_values("pct", ascending=False).head(show).round(2).to_string())
    return r


def pier_report(a, d, print=print) -> None:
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
    print("largest pier difference, %\n" + pd.DataFrame(out).round(2).to_string())
    q = m[(m.case.isin(["SELFWEIGHT", "EQXPE", "EQYPE"]))]
    print(q[["case", "Story", "Pier", "Location", "P", "P_o", "V2", "V2_o", "M3", "M3_o"]].round(0).to_string())


def scale_spectra(a, d) -> None:
    """Bring the spectrum cases to the scale ETABS ran them with."""
    name = "Load Case Definitions - Response Spectrum"
    if name not in d:
        return
    rs = d[name].set_index("Name")["TransAccSF"].astype(float)
    for c in a.cases:
        if c.kind == "LinRespSpec" and c.name in rs:
            k = rs[c.name] / a.scales[c.name]
            c.F, c.R, c.story, c.U, c.base = c.F * k, c.R * k, c.story * k, c.U * k, c.base * k
            c.W = None if c.W is None else c.W * k
            a.scales[c.name] = float(rs[c.name])


def global_report(a, d) -> pd.DataFrame:
    """Masses, periods and base reactions: ours, ETABS and the difference in %."""
    rows = []
    if "Mass Summary by Diaphragm" in d and len(d["Mass Summary by Diaphragm"]):
        s = d["Mass Summary by Diaphragm"].set_index("Story")
        rows += [(f"mass {f.story}, t", f.mass, float(s.loc[f.story].MassX)) for f in a.engine.floors if f.story in s.index]
    if a.modes is not None and "Modal Periods And Frequencies" in d:
        t = pd.to_numeric(d["Modal Periods And Frequencies"]["Period"]).to_numpy()
        rows += [(f"T{n + 1}, s", float(x), float(y)) for n, (x, y) in enumerate(zip(a.modes.periods[:3], t))]
    base = d["Base Reactions"]
    for c in a.cases:
        r = base[(base.OutputCase == c.name) & ((base.StepNumber.astype(str) == str(c.step)) if c.step else True)]
        if not len(r):
            continue
        total = c.R.sum(axis=0) if c.kind == "LinStatic" else c.base
        for k, axis in enumerate(("FX", "FY", "FZ") if c.kind == "LinStatic" else ("FX", "FY")):
            rows.append((f"{c.name}{f' step {c.step}' if c.step else ''} {axis}, kN", float(total[k]) / 1e3,
                         float(r.iloc[0][axis]) / 1e3))
    t = pd.DataFrame(rows, columns=["result", "OpenSees", "ETABS"])
    big = t["ETABS"].abs().max()
    # a cross direction: small in both, so a load that only one of them has is not passed over
    small = t["result"].str.endswith("kN") & (t[["OpenSees", "ETABS"]].abs().max(axis=1) < 5e-3 * big)
    t["%"] = np.where(small, 0.0, 100 * (t["OpenSees"] - t["ETABS"]).abs() / t["ETABS"].abs().clip(lower=1e-9))
    return t


def compare_with(a, path, folder, say=print) -> int:
    """The comparison of a job; the tables go to ``folder``. 1 when a result is outside its limit."""
    with open(path, "rb") as handle:
        d = pickle.load(handle)
    scale_spectra(a, d)
    g = global_report(a, d)
    say(g.round(3).to_string(index=False))
    from osd.etabs.generate import objects

    m = member_report(force_table(a), etabs_table(d), print=say,
                      member={name: f.name for name, f, *_ in objects(a.building) if f.path})
    if a.piers and "Pier Forces" in d:
        pier_report(a, d, print=say)
    g.to_csv(Path(folder) / "compare_global.csv", index=False)
    m.sort_values("pct", ascending=False).to_csv(Path(folder) / "compare_members.csv", index=False)
    out_g, out_m = g[g["%"] > GLOBAL], m[m["pct"] > MEMBER]
    say(f"Global results over {GLOBAL:g} %: {len(out_g)} of {len(g)}. Member forces over {MEMBER:g} %: "
        f"{len(out_m)} of {len(m)}, in {out_m['frame'].nunique()} members. All in {folder}")
    return int(bool(len(out_g) or len(out_m)))
