"""Design t34 from OpenSees results and compare with the design sdt made from ETABS results.

    python benchmarks/compare_design.py forces|beams|columns <sdt design data .pkl>

The two designs use the same code, options and load combinations, so a difference comes from
the analysis alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "core"), str(HERE)]

from compare_reference import load_model  # noqa: E402

from osd.analysis.run import analyze  # noqa: E402
from osd.design import members as md  # noqa: E402

FORCES = ["P", "V2", "V3", "T", "M2", "M3"]


def ours(combos: list[str]):
    model = load_model(HERE / "t34")
    options = md.DesignOptions()
    connector = md.connect(analyze(model.build(), model.settings()), options)
    named = {c.name for c in connector.combinations}
    print("combinations of the reference we do not have:", sorted(set(combos) - named))
    print("ours only:", [c for c in md.strength_combinations(connector.combinations) if c not in combos])
    for c in connector.combinations:
        c.design = c.name in combos
    return options, *md.extract(connector, options)


def compare_forces(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Governing force of every member: the largest over all combinations."""
    x, y = (t.assign(**{f: t[f].abs() for f in FORCES}).groupby("UniqueName")[FORCES].max() for t in (a, b))
    print("rows", len(a), len(b), "members", len(x), len(y))
    for f in FORCES:
        d = pd.DataFrame({"etabs": y[f], "ours": x[f]})
        d = d[d["etabs"] > 0.05 * d["etabs"].max()]
        d["pct"] = 100 * (d["ours"] / d["etabs"] - 1)
        worst = d.reindex(d["pct"].abs().sort_values(ascending=False).index).head(3)
        print(f"{f:3s} {len(d):4d} members, largest difference {d['pct'].abs().max():5.2f} %, median "
              f"{d['pct'].abs().median():.2f} %  " + ", ".join(
                  f"{n} {r.etabs:.1f}/{r.ours:.1f}" for n, r in worst.iterrows()))


def compare_table(a: pd.DataFrame, b: pd.DataFrame, keys: list[str], limit: float = 0.03) -> None:
    """Ratios within ``limit``; texts and bar counts equal."""
    a, b = a.copy(), b.copy()
    for t in (a, b):
        t["_n"] = t.groupby(keys).cumcount()
    m = b.merge(a, on=[*keys, "_n"], how="outer", suffixes=("", "_o"), indicator=True)
    print("rows ETABS / ours / matched:", len(b), len(a), int((m["_merge"] == "both").sum()))
    m = m[m["_merge"] == "both"]
    for c in b.columns:
        if c in keys or c == "_n" or c + "_o" not in m:
            continue
        p, q = m[c], m[c + "_o"]
        n, o = (pd.to_numeric(v.astype(str), errors="coerce") for v in (p, q))      # True / False stay text
        if n.notna().sum() and n.notna().sum() == p.notna().sum():
            ratio = any(k in c.upper() for k in ("DCR", "RATIO", "D/C", "UTIL"))
            gap = (n - o).abs() if ratio else (n - o).abs() / n.abs().clip(lower=1e-9)
            off = gap > (limit if ratio else 0.03)
            if off.any():
                k = gap.idxmax()
                print(f"  {c:44s} {int(off.sum()):5d} off, worst {n[k]:.3f} / {o[k]:.3f}  {[m[x][k] for x in keys]}")
        else:
            off = p.astype(str) != q.astype(str)
            if off.any():
                k = off.idxmax()
                print(f"  {c:44s} {int(off.sum()):5d} differ, first {str(p[k])[:60]} / {str(q[k])[:60]}")


def main() -> None:
    what, path = sys.argv[1:3]
    from design.concrete.workflow import StoreReader

    with open(path, "rb") as file:
        store = StoreReader(file).load()
    options, tables, notes = ours(list(store.inputs["combos"]))
    print("notes:", notes)
    if what == "forces":
        compare_forces(tables["FACTORED LOADS"], store.tables["FACTORED LOADS"])
        return
    beams = md.design_beams(tables, options)
    if what == "beams":
        print(beams["Design_Status"].value_counts().to_dict(), store.beam_results["Design_Status"].value_counts().to_dict())
        compare_table(beams, store.beam_results, list(beams.columns[:2]))
        return
    columns, _, joints = md.design_columns(tables, beams, options)
    for t in (columns, store.column_report):
        print(t["Column_Design_Status"].value_counts().to_dict())
    np.save(HERE / "t34" / "output" / "columns_done.npy", np.array([len(columns)]))
    columns.to_pickle(HERE / "t34" / "output" / "columns.pkl")
    compare_table(columns, store.column_report, ["UniqueName", "Combo", "Station"] if "Station" in columns
                  else list(columns.columns[:3]))


if __name__ == "__main__":
    main()
