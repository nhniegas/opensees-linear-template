"""One job: its files in ``job/``, and the whole calculation from them.

``job/model.py`` gives the building, the yaml files everything that is decided about it. The order of
the calculation: analyse, torsion amplification Ax (and analyse again when it counts), redundancy rho,
member design, irregularity, spectrum scaling for a regular structure, drift.
"""
from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from osd import paths
from osd.analysis.run import Analysis, Settings, analyze
from osd.design.members import DesignOptions, MemberDesign, design_members
from osd.loads.lateral import Seismic, Wind
from osd.results.drift import DriftOptions, check_drift, no_drift
from osd.steel.shapes import COLD

KPH_PER_MPH = 1.609344


class JobError(RuntimeError):
    """Something in the job files that the user has to settle."""


def _known(cls, given: dict, where: str, skip=()) -> dict:
    names = {f.name for f in fields(cls)} - set(skip)
    wrong = sorted(set(given) - names)
    if wrong:
        raise JobError(f"{where}: unknown {', '.join(wrong)}. Known: {', '.join(sorted(names))}")
    return given


@dataclass
class Criteria:
    settings: Settings
    drift: DriftOptions
    system: str = "C1"                      # row of NSCP Table 208-11A, by its key in sdt
    rho: float | None = None                # None: calculated
    judged_regular: bool = False            # the types a program cannot judge were judged regular by the engineer
    spectrum_ratio: float | None = None     # None: 1.0, or 0.9 for a structure judged regular


def read_criteria(data: dict) -> Criteria:
    data = dict(data)
    where = "criteria.yaml"
    seismic = data.pop("seismic", None)
    wind = data.pop("wind", None)
    settings = Settings(seismic=None, wind=None, modes=int(data.pop("modes", 12)), pdelta=bool(data.pop("pdelta", True)))
    if seismic:
        settings.seismic = Seismic(**_known(Seismic, seismic, f"{where} seismic"))
    if wind:
        wind = dict(wind)
        if "speed_kph" in wind:
            wind["speed_mph"] = float(wind.pop("speed_kph")) / KPH_PER_MPH
        settings.wind_cases = tuple(wind.pop("cases", ["WX"]))
        settings.wind = Wind(**_known(Wind, wind, f"{where} wind", ("drop_undiaphragmed",)))
    ratio = data.pop("spectrum_ratio", "auto")
    rho = data.pop("rho", "auto")
    drift = DriftOptions(**_known(DriftOptions, data.pop("drift", None) or {}, f"{where} drift"))
    out = Criteria(settings, drift, str(data.pop("system", "C1")), None if rho == "auto" else float(rho),
                   bool(data.pop("judged_regular", False)), None if ratio == "auto" else float(ratio))
    if data:
        raise JobError(f"{where}: unknown {', '.join(data)}")
    return out


@dataclass
class Run:
    """Everything calculated for one set of sizes."""

    analysis: Analysis
    options: DesignOptions
    design: MemberDesign | None = None
    irregularity: object | None = None
    drift: object | None = None
    ax: dict = field(default_factory=dict)
    rho: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Job:
    def __init__(self, root: Path | str = paths.ROOT):
        self.root = Path(root).resolve()
        self.folder = self.root / "job"
        self.output = self.root / "output"

    # ---- files ----
    def yaml(self, name: str) -> dict:
        path = self.folder / name
        data = (yaml.safe_load(path.read_text("utf-8")) if path.exists() else None) or {}
        if not isinstance(data, dict):
            raise JobError(f"{name}: expected 'name: value' lines")
        return data

    def model(self):
        path = self.folder / "model.py"
        if not path.exists():
            raise JobError(f"{path} is missing: it defines build(sizes) -> Building")
        spec = importlib.util.spec_from_file_location("job_model", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @property
    def sizes_file(self) -> Path:
        return self.folder / "sizes.yaml"

    def sizes(self) -> dict[str, str]:
        from osd.loop.sizes import read_sizes
        return read_sizes(self.sizes_file) if self.sizes_file.exists() else {}

    def building(self, sizes: dict[str, str] | None = None, log=print):
        from osd.loop.sizes import build_with
        return self._named(build_with(self.model().build, self.sizes() if sizes is None else sizes, log))

    def criteria(self) -> Criteria:
        return read_criteria(self.yaml("criteria.yaml"))

    def design_options(self) -> DesignOptions:
        given = self.yaml("design.yaml")
        given = _known(DesignOptions, {k: v for k, v in given.items() if k not in ("slabs", "walls")}, "design.yaml")
        given["system"] = str(self.yaml("criteria.yaml").get("system", "C1"))     # which rules the steel frames follow
        base = DesignOptions()
        for k in ("beam_bars", "column_bars"):
            if k in given:
                given[k] = {**getattr(base, k), **given[k]}
        for k in ("full_live", "earth_cover_stories"):
            if k in given:
                given[k] = tuple(str(v) for v in given[k] or ())
        try:
            return replace(base, **given)
        except (TypeError, ValueError) as e:
            raise JobError(f"design.yaml: {e}") from e

    def project(self) -> dict:
        """Titles for sheets and reports."""
        return self.yaml("project.yaml")

    def holds(self) -> list[dict]:
        """``holds.yaml``: what the engineer keeps open. Each needs a reason, and a member or the item it covers."""
        out = self.yaml("holds.yaml").get("holds") or []
        for h in out:
            wrong = set(h) - {"member", "check", "covers", "reason"}
            if wrong or not str(h.get("reason") or "").strip():
                raise JobError(f"holds.yaml: each hold has a reason, and member (check) or covers: {h}")
        return out

    def unconfirmed(self) -> list[dict]:
        """The lines of the job's yaml files whose comment says HOLD, as holds: they go on the sheets and in the report."""
        out = []
        for name in ("criteria.yaml", "design.yaml"):
            path, part, block = self.folder / name, "", ""
            for line in path.read_text("utf-8").splitlines() if path.exists() else []:
                part = line.split(":")[0] if re.match(r"\w", line) else part
                block = line.split(":")[0].strip() if re.match(r" {0,2}\w", line) else block
                if part == "steel" and not self.has_steel:      # nothing in the model to confirm it for
                    continue
                if part == "steel" and block == "purlins" and not self.has_cold:
                    continue
                found = re.match(r"^\s*(\w+)\s*:\s*([^#]+?)\s*#\s*HOLD\b[\s:-]*(.*)$", line)
                if found:
                    key, value, why = found.groups()
                    out.append({"covers": f"{name} {key}", "reason": f"{key} = {value} to be confirmed" + (f" ({why})" if why else "")})
        return out

    # ---- walls: the piers carry the names sdt gives the legs, in every command: rho and the wall design read them ----
    has_steel = False                       # the building read last has steel members
    has_cold = False                        # and cold-formed ones

    def _named(self, building):
        steel = [s for s in (building.sections[f.section] for f in building.frames.values()) if s.steel]
        self.has_steel, self.has_cold = bool(steel), any(s.shape.kind in COLD for s in steel)
        if building.walls:
            from osd.loop.walls import label_legs
            label_legs(building)
        return building

    def _design(self, run: Run, progress) -> None:
        from osd.design.panels import add_panels
        given = self.yaml("design.yaml")
        run.design = design_members(run.analysis, run.options, progress)
        add_panels(run.design, run.analysis, run.options, given.get("slabs"), given.get("walls"), progress)

    # ---- the calculation ----
    def analyse(self, building=None, log=print, criteria: Criteria | None = None,
                options: DesignOptions | None = None) -> Run:
        """Analysis with Ax and rho, without member design."""
        from osd.irregularity.seismic_factors import redundancy, torsion_amplification

        c = criteria or self.criteria()
        s = c.settings
        if c.spectrum_ratio:
            s.spectrum_ratio = c.spectrum_ratio
        b = self._named(building if building is not None else self.building(log=log))
        a = analyze(b, s, log)
        run = Run(a, options or self.design_options())
        if s.seismic and a.modes is not None:
            run.ax = torsion_amplification(a)
            if run.ax:
                worst = max(v for x in run.ax.values() for v in x.values())
                run.notes.append(f"Torsion amplified: Ax up to {worst:.2f} (NSCP 208.5.1.4)")
                log(run.notes[-1] + "; analysing again")
                run.analysis = a = analyze(b, replace(s, amplify=run.ax), log)
            if c.rho is None:
                run.rho = redundancy(a, c.system)
                rho = max((r.rho for r in run.rho.values()), default=1.0)
            else:
                rho = c.rho
            run.options = replace(run.options, rho=rho)
            log(f"Redundancy factor rho = {rho:.2f}" + (" (given)" if c.rho is not None else ""))
        return run

    def calculate(self, building=None, log=print, progress=None, criteria: Criteria | None = None,
                  options: DesignOptions | None = None) -> Run:
        """Analysis, design, irregularity and drift."""
        from osd.irregularity.check import check_irregularity

        c = criteria or self.criteria()
        run = self.analyse(building, log, c, options)
        self._design(run, progress)
        if run.analysis.settings.seismic and run.analysis.modes is not None:
            run.irregularity = check_irregularity(run.analysis, run.design.columns)
            if c.spectrum_ratio is None and run.irregularity.is_regular and c.judged_regular:
                # NSCP 208.5.3.5.4: 90 % of the static base shear for a regular structure
                s = replace(run.analysis.settings, spectrum_ratio=0.9)
                run.analysis = analyze(run.analysis.building, s, log)
                self._design(run, progress)
                run.irregularity = check_irregularity(run.analysis, run.design.columns)
                run.notes.append("Regular structure: spectrum scaled to 90 % of the static base shear")
            elif c.spectrum_ratio is None:
                run.notes.append("Spectrum scaled to 100 % of the static base shear"
                                 + ("" if run.irregularity.irregular else ": the judged irregularity types are not confirmed"))
        run.drift = check_drift(run.analysis, c.drift, run.options)
        if run.drift is None:
            run.notes.append(f"Story drift is not checked: {no_drift(run.analysis)}")
        return run


def open_items(run: Run) -> list[str]:
    """What does not pass besides the beams and columns: walls, slabs, drift. For the design summary and the sheets."""
    from etabs_api.workflows.drift_check import failures

    out = [f"Wall {x}" for x in run.design.wall_design.failing] if run.design and run.design.wall_design else []
    if run.design and getattr(run.design, "steel", None) is not None:
        out += [f"Steel system: {x}" for x in run.design.steel.problems]
    if run.design and run.design.slabs:
        out += [f"Slab {d.mark or d.panel.areas[0]} at {d.panel.story} ({' '.join(d.panel.areas)}): "
                + ("; ".join(d.flags) or "does not pass") for d in run.design.slabs.designs if not d.passed]
    if run.drift:
        out += [f"Drift, {level}: {f.text}" for level, f in failures(run.drift)]
    return out


# ---- a short record of the results, to see what a change does ----
BEAM_FORCES = ("Mu_left", "Mu_mid", "Mu_right", "Vu_left", "Vu_right")


def summary(run: Run) -> dict:
    a = run.analysis
    out: dict = {"template": paths.VERSION, "global": {}, "beams": {}, "columns": {}, "steel": {}}
    g = out["global"]
    if a.modes is not None:
        g.update({f"T{n + 1}, s": round(float(t), 4) for n, t in enumerate(a.modes.periods[:3])})
    for name, f in a.statics.items():
        g[f"V {name}, kN"] = round(f.base_shear / 1e3, 1)
        g["W, kN"] = round(f.weight / 1e3, 1)
    g.update({f"scale {k}": round(float(v), 2) for k, v in a.scales.items()})
    g.update({f"Ax {d} {s}": round(v, 3) for d, x in run.ax.items() for s, v in x.items()})
    g["rho"] = run.options.rho
    for case in a.cases:
        if case.D is not None and case.name.startswith("EQ"):
            for k, axis in enumerate("XY"):
                key = f"drift {axis}"
                g[key] = round(max(g.get(key, 0.0), float(np.abs(case.D[:, k]).max())), 6)
    d = run.design
    if d is not None and d.beams is not None and len(d.beams):
        t = d.beams
        have = [c for c in BEAM_FORCES if c in t]
        for name, rows in t.groupby(t["UniqueName"].astype(str)):
            forces = rows[have].apply(pd.to_numeric, errors="coerce").abs().max()
            out["beams"][name] = {"section": str(rows["SectProp"].iloc[0]),
                                  "status": "OK" if (rows["Design_Status"] == "OK").all() else "FAIL",
                                  "M": round(float(forces[[c for c in have if c[0] == "M"]].max()), 1),
                                  "V": round(float(forces[[c for c in have if c[0] == "V"]].max()), 1)}
    if d is not None and d.columns is not None and len(d.columns):
        t = d.columns
        for name, rows in t.groupby(t["UniqueName"].astype(str)):
            use = pd.to_numeric(rows["Flexure_Utilization"], errors="coerce").max()
            out["columns"][name] = {"section": str(rows["Section"].iloc[0]),
                                    "status": "OK" if (rows["Column_Design_Status"] == "PASS").all() else "FAIL",
                                    "PMM": round(float(use), 3) if pd.notna(use) else None}
    if d is not None and d.steel is not None:
        for row in d.steel.table.to_dict("records"):
            out["steel"][row["UniqueName"]] = {"section": row["Section"], "status": row["Status"], "strength": row["Strength ratio"],
                                               "ratio": row["Ratio"]}
    return out


ONE = {"beams": "beam", "columns": "column", "steel": "steel member"}


def compare(old: dict, new: dict, tolerance: float = 0.005) -> list[str]:
    """What differs between two summaries, in words. ``tolerance``: relative, for numbers."""
    out = []

    def differs(a, b) -> bool:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(a - b) > tolerance * max(abs(a), abs(b), 1e-9)
        return a != b

    for k in dict.fromkeys([*old.get("global", {}), *new.get("global", {})]):
        a, b = old.get("global", {}).get(k), new.get("global", {}).get(k)
        if differs(a, b):
            out.append(f"{k}: {a} -> {b}")
    for kind in ("beams", "columns", "steel"):
        before, after = old.get(kind, {}), new.get(kind, {})
        for n in sorted(set(before) | set(after)):
            if n not in before or n not in after:
                out.append(f"{ONE[kind]} {n}: {'new' if n in after else 'gone'}")
                continue
            changed = [f"{k} {before[n].get(k)} -> {v}" for k, v in after[n].items() if differs(before[n].get(k), v)]
            if changed:
                out.append(f"{ONE[kind]} {n}: " + ", ".join(changed))
    return out


def save_summary(run: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary(run), indent=1, default=float), "utf-8", newline="\n")
