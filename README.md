# OpenSees linear design template

Linear static and response spectrum analysis of reinforced concrete buildings in OpenSeesPy, with member design to
**NSCP 2015**: from a building written in Python to the report and the drawings, without ETABS.

It covers concrete frames and shear walls, membrane slabs and rigid diaphragms. The design rules are those of
[structural-design-toolkit](https://github.com/nhniegas/structural-design-toolkit) (sdt), copied unchanged into
`core/sdt`. ETABS is used only to check the template; a job does not need it.

> The engineer of record is responsible for the design. Values marked HOLD in a job are not confirmed.

## Set up

Windows, with [uv](https://docs.astral.sh/uv/):

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1     # makes .venv (Python 3.12), then runs the doctor
```

MiKTeX is needed for calculation PDFs, AutoCAD for DWG and plots, ETABS only to verify.

## Start a job

```powershell
.\osd new-job "C:\path\to\2027 PROJECT"      # from this folder: the job gets its own copy of the template
cd "C:\path\to\2027 PROJECT"
powershell -ExecutionPolicy Bypass -File setup.ps1
```

| Job file | Holds |
|---|---|
| `job/brief.md` | what is asked, decisions, HOLD items |
| `job/model.py` | the building: grids, stories, sections, members, slabs, loads |
| `job/sizes.yaml` | the accepted size of each member |
| `job/criteria.yaml` | seismic, wind, drift |
| `job/design.yaml` | bars, covers, the design options |
| `job/loop.yaml`, `drawings.yaml`, `batch.yaml` | the design loop, the sheets, the options to compare |
| `job/holds.yaml` | what the engineer keeps open, with the reason |
| `job/project.yaml` | titles |

A value whose comment says `HOLD` in `criteria.yaml` or `design.yaml` is listed in the report and printed on the sheets
until the word is taken out.

Company files stay out of this repository. Put their places in `settings.local.yaml` (git ignores it; `new-job` copies it):

```yaml
drafting_standard: "C:/..."      # sheets, plot styles and AutoCAD tools; without it: plain sheets
title_block: "C:/..."            # optional
report_template: "C:/....docx"   # without it: a plain report
```

## Commands

| Command | Does |
|---|---|
| `osd check` | loose ends, beams that just miss each other, lost load, supports |
| `osd analyze` | periods, base shears, Ax and rho, equilibrium, modal mass |
| `osd design` | beams, columns, joints, slabs and walls with their present sizes; irregularity; drift |
| `osd irregularity` | NSCP Tables 208-9 and 208-10 and what follows from them |
| `osd loop` | resizes members until they pass, then for drift; proposes sizes |
| `osd accept-sizes` | writes the proposed sizes to `sizes.yaml` |
| `osd view` | 3D model, deflected shape, modes, force diagrams, design ratios, story plots |
| `osd report` | report in Word, calculation PDFs, tables in Excel |
| `osd draw --checkprint` / `--submittal` | plans and schedules |
| `osd run` | all of the above in order (not the loop) |
| `osd batch` | several options side by side, in parallel |
| `osd etabs`, `osd compare` | the same model in ETABS, and the differences (verification only) |
| `osd update`, `osd freeze` | take a newer template, or keep this one |

Exit code 0: everything passes. 1: finished, and something does not pass. 2: stopped.

An update never touches `job/` or `output/`. It lists the results that change, and refuses when template files were
edited in the job.

## How well it matches ETABS

Compared with ETABS 22 on the same models. "Forces" are the member forces over 2 % of the largest in their load case,
each measured against the largest force of that member and case.

| Benchmark | Periods, base shear | Member forces within 3 % |
|---|---|---|
| `t34`: 4 levels, frame, 149 members | 0.1 % | 99.97 % |
| `wall1`: 4 levels, frame and shear walls, 84 members | 1.4 % | 74 % |
| a full-size frame of 2,602 members (not in this repository) | 0.7 % | 92 % (95 % of the forces over a quarter of the largest, away from its basement wall) |

What differs, and why:

- **Stories over a sub-level** (a landing or footing step where only a few columns have a joint). The template measures the
  story to the next level where at least half of its columns have a joint. ETABS measures it to the sub-level, with the
  shear of the few columns only, so its story stiffness there is not that of the story.
- **Beams and columns that join a wall.** The two programs have different shell elements, and the forces there depend on
  the mesh in both. Use the default wall mesh (1.25 m or finer) and check these members.
- **Slab panels with skew edges.** ETABS puts part of their load on the corner joints; here it goes to the beams.
- **Round columns.** ETABS's torsion constant is 2.6 % low.
- **Period cap.** ETABS with typed Ca and Cv caps T at 1.4 TA. Here NSCP 208.5.2.2 applies: 1.3 TA in Zone 4.
- **Wind** on stories without a diaphragm is lost in ETABS; here it goes to the floors.

On `t34`, design from OpenSees forces gives the same verdict as design from ETABS forces for every beam and column.
On the full-size frame it was checked on 44 columns: the same verdict in every check. Its member design takes about
16 minutes (2,113 beams, 489 columns); the analysis takes half a minute.

The design loop on `t34`, against the same loop run on ETABS:

| Loop | Same section changes | Same final sizes | Beams and columns that still fail |
|---|---|---|---|
| Strength | 219 of 219 | 149 of 149 | the same 12 columns |
| Strength and drift (wind limit h/1000) | the 277 of ETABS, then 29 more | 120 of 149 | the same 12 columns |

In the second, one story drift is 0.9998 of its limit in ETABS and 1.0008 here, so this loop resizes that story once more.
At equal sizes every design ratio agrees within 0.002 and every story drift within 0.23 %.

Two ratios are in use for beams. The report gives demand over the strength of the **bars chosen**. The pictures, the batch
table and the loop give the use of the **section's limits** (most steel, most shear, deflection), which is what decides a size.

## Not covered

Steel, slabs as shells, foundations (reactions are given), nonlinear analysis, search for the cheapest frame. Slab panels
are designed whole: the slab around an opening is detailed by hand. The least wind load of NSCP 207B.4.7 is compared in the
report, not run as a load case.

## Licences

OpenSeesPy is free for research, education and internal use. A commercial product or service that uses it needs a licence
from its authors. The design code in `core/sdt` is under the MIT licence in that folder.
