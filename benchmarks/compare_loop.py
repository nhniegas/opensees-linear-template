"""The design loop on t34 against the ETABS loops of sdt, without and with resizing for drift.

    python benchmarks/compare_loop.py strength|drift "<folder of the sdt scenarios>"

``<folder>`` holds the references of the sdt regression test, ``t34 design reference`` and ``t34
design drift reference`` (``01 design.pkl``: the summary its loop returned on ETABS). The loop starts
from the same sizes with the same answers and combinations. Then the ETABS final sizes are analysed
and designed in OpenSees, so the ratios are compared at equal sizes. Written to
``benchmarks/t34/output/loop``. About two minutes; the two can go side by side.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "core"), str(HERE)]

from compare_reference import load_model  # noqa: E402

from osd.design.members import DesignOptions, design_beams, design_columns  # noqa: E402
from osd.loop.bench import OpenSeesBench  # noqa: E402
from osd.loop.run import member_ratios, run_loop, write_proposal  # noqa: E402
from osd.loop.settings import read_options  # noqa: E402
from osd.results.drift import CENTRE, DriftOptions  # noqa: E402

RUNS = {"strength": ("t34 design reference", 400.0), "drift": ("t34 design drift reference", 1000.0)}
# the answers of the ETABS runs
DESIGN = DesignOptions(gravity_combo="ULS 102 1.2 DL + 1.6 Lr + f LL", carrier_depth=False, compatibility_torsion=False)


def governing(q: dict) -> str:
    q = {k: v for k, v in q.items() if v == v}
    return f"{max(q, key=q.get)} {max(q.values()):.3f}" if q else ""


def failing_columns(report: pd.DataFrame) -> set[str]:
    return set(report["UniqueName"].astype(str)[report["Column_Design_Status"].astype(str).to_numpy() == "FAIL"])


def main(which: str, runs: str) -> None:
    begin = time.time()
    name, wind = RUNS[which]
    with open(Path(runs) / name / "01 design.pkl", "rb") as handle:
        ref = pickle.load(handle)
    folder = HERE / "t34" / "output" / "loop" / which
    drift = DriftOptions(reference=CENTRE, wind_denominator=wind, service_factor=1.4, seismic="static")
    module, combos = load_model(HERE / "t34"), sorted(set(ref["columns"]["Combo"].astype(str)))
    options = read_options({"resize_for_drift": which == "drift"})
    r = run_loop(module.build, module.settings(), DESIGN, drift, options, log_path=folder / "loop.log", combos=combos,
                 verbose=False)
    write_proposal(r, folder)
    final = dict(r.before)
    changes = [tuple(c[k] if isinstance(c, dict) else getattr(c, k) for k in ("member", "old", "new", "reason"))
               for c in ref["changes"]]
    final.update({member: new for member, _, new, _ in changes})
    mine = [(c.member, c.old, c.new, c.reason) for c in r.changes]
    out = [f"t34, {which}: {len(combos)} combinations, {time.time() - begin:.0f} s", "", f"{'':34}{'OpenSees':>14}{'ETABS':>14}"]
    out += [f"{k:34}{a!s:>14}{b!s:>14}" for k, a, b in (
        ("status", r.status, ref["status"]), ("iterations", r.iterations, ref["iterations"]),
        ("section changes", len(mine), len(changes)), ("members failing", len(r.failing), len(ref["failing"])),
        ("not fixed by a larger size", len(r.stuck), len(ref["stuck"])),
        ("drift checks failing", len(r.drift_failures), len(ref["drift"]["failed"])))]
    out += [f"drift: {r.drift_note or '-'} | {ref['drift_note'] or '-'}",
            "failing members: " + ("the same" if set(r.failing) == set(ref["failing"]) else
                                   f"differ {sorted(set(r.failing) ^ set(ref['failing']))}"),
            f"changes with the same member, sizes and order: {sum(a[:3] == b[:3] for a, b in zip(mine, changes))}; "
            f"with the same reason too: {sum(a == b for a, b in zip(mine, changes))} of {len(changes)}",
            f"irregular: {r.irregularity.irregular}; Ax {r.ax or 1.0}; rho "
            + ", ".join(f"{d} {x.rho:.3f}" for d, x in r.rho.items()) + f"; extra rounds {r.irregularity_rounds}",
            f"concrete m3: {sum(r.volume_before.values()):.1f} -> {sum(r.volume_after.values()):.1f}"]
    out += [f"  reason {a[0]}: {a[3]} | {b[3]}" for a, b in zip(mine, changes) if a[:3] == b[:3] and a[3] != b[3]][:8]
    ours, theirs = member_ratios(r.beams, r.columns), member_ratios(ref["beams"], ref["columns"])
    other = {n: (s, r.after[n]) for n, s in final.items() if s != r.after[n]}
    out += ["", f"final sizes: {len(final) - len(other)} of {len(final)} the same"]
    out += [f"  {n}: ETABS {a} ({governing(theirs[n])}) | OpenSees {b} ({governing(ours[n])})"
            for n, (a, b) in other.items()]

    bench = OpenSeesBench(module.build, module.settings(), DESIGN, drift, options, sizes=final, combos=combos,
                          verbose=False)
    bench.extract()
    beams = design_beams(bench.tables, DESIGN)
    columns, _, _ = design_columns(bench.tables, beams, DESIGN)
    equal = member_ratios(beams, columns)
    t = pd.DataFrame([{"member": n, "check": k, "ETABS": v, "OpenSees": equal[n].get(k)} for n, q in theirs.items()
                      for k, v in q.items() if v == v])
    t["d"] = (t["OpenSees"] - t["ETABS"]).abs()
    t.to_csv(folder / "equal_sizes.csv", index=False)
    a, b = failing_columns(columns), failing_columns(ref["columns"])
    out += ["", "at the ETABS final sizes, the difference of each ratio (demand / limit):",
            t.groupby("check")["d"].describe()[["count", "mean", "max"]].round(4).to_string(),
            f"over 0.03: {int((t['d'] > 0.03).sum())} of {len(t)}",
            f"columns failing: {len(a)} and {len(b)}, " + ("the same" if a == b else f"differ {sorted(a ^ b)}")]
    # the reference keeps its (combination, story) keys as text
    kept = {(level, k): v[0] for level, rows in ref["drift"]["report"]["story_drifts"].items() for k, v in rows.items()}
    now = {(level, str(k)): v[0] for level, rows in bench.drift_report().story_drifts.items() for k, v in rows.items()}
    gaps = [abs(now[k] / v - 1) for k, v in kept.items() if k in now and v > 1e-5]
    out.append(f"story drifts: {len(gaps)} of {len(kept)} compared, largest difference "
               + (f"{100 * max(gaps):.2f} %" if gaps else "unknown"))
    if not gaps:
        out.append(f"  their keys {list(kept)[:2]}; ours {list(now)[:2]}")
    (folder / "comparison.txt").write_text("\n".join(out) + "\n", "utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2])
