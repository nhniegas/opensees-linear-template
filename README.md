# OpenSees linear design template

Linear static and response spectrum analysis of reinforced concrete and steel buildings in OpenSeesPy, with member design to
**NSCP 2015**: from a building written in Python to the report and the drawings, without ETABS.

It covers concrete frames and shear walls, steel members (wide-flange, tube, angle, channel, cold-formed purlins), steel moment frames and
braced frames, trusses, curved beams, membrane slabs and rigid diaphragms. The design rules for concrete are those of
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
.\osd new-job "C:\path\to\2027 PROJECT"      # from this folder
cd "C:\path\to\2027 PROJECT"
.\osd check
```

This folder is the **master**: it holds the code and the Python packages for all jobs. A job folder holds only its own files (about
50 kB before the results), and its `osd.cmd` runs the template from here.

**Each job is fixed to one released version.** The master keeps every released version in `releases/<version>`, read only, about 5 MB
each. Work in the master does not reach a job, and a newer release reaches it only when you say so:

| In a job | Does |
|---|---|
| `osd update` | calculates the job with its version and with the newest, on copies, and lists the results that change |
| `osd update --apply` | takes the newest version; `--to 1.11.0` takes that one, also an older one |
| `osd freeze` | refuses updates, for a job that is issued; `--off` releases it |
| `osd archive` | one zip with the job, its results and the exact version, for a submittal. Unpacked, it works without the master: run its `setup.ps1` |

| In the master | Does |
|---|---|
| `osd release` | keeps the committed template as the version in `VERSION`. New jobs start on the newest release |
| `osd release --restore <commit>` | makes a lost or damaged version again; `job/job.lock` names its commit |
| `osd link "<job>"` | points a job at this folder after the folder was moved or renamed |
| `setup.ps1` | the packages; also those of older versions that jobs may still use |

`osd update` does not touch `job/` (but for `job.lock`) or `output/`: after `--apply` run `osd run` again. A job made before version 1.11.0
has its own copy of the template and goes on working with it.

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

Company files stay out of this repository. Put their places in `settings.local.yaml` in the master (git ignores it). A job may have one of
its own for what differs:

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
| `osd design` | beams, columns, joints, slabs, walls and steel members with their present sizes; irregularity; drift |
| `osd irregularity` | NSCP Tables 208-9 and 208-10 and what follows from them |
| `osd loop` | resizes members until they pass, then for drift; proposes sizes |
| `osd accept-sizes` | writes the proposed sizes to `sizes.yaml` |
| `osd view` | 3D model, deflected shape, modes, force diagrams, design ratios, story plots |
| `osd review` | the whole model, its results and its design in one HTML file, to go through member by member |
| `osd report` | report in Word, calculation PDFs, tables in Excel |
| `osd draw --checkprint` / `--submittal` | plans and schedules |
| `osd run` | check, design, views, report and check print, in order |
| `osd batch` | several options side by side, in parallel |
| `osd etabs`, `osd compare` | the same model in ETABS, and the differences (verification only) |
| `osd update`, `osd freeze`, `osd archive` | the template version of the job, see *Start a job* |

Exit code 0: everything passes. 1: finished, and something does not pass. 2: stopped.

## Curved beams

```python
# curved in plan: through a point, or by its radius and the side it bulges to (seen from start to end)
b.curved_beam("2GX-3", ("B", "2"), ("C", "2"), "2F", "G_500X700_C04_G60", through=(9000, 8500), joints=[0.5])
b.curved_beam("2BX-9", ("A", "1"), (-1500, -1500), "2F", "B_300X500_C04_G60", radius=1500, side="right")
# an arch: the height of its crown over the story
b.curved_beam("RDBX-9", ("A", "1"), ("B", "1"), "RD", "B_300X500_C04_G60", rise=1500)
b.beam("2BY-1", (9000, "2"), b.on_curve("2GX-3", 0.5), "2F", "B_300X500_C04_G60")      # lands on a joint of the curve
b.slab("S3", [(9000, 6000), *b.along("2GX-3")], "2F", 125, "C04")                      # a slab that follows it
```

A curved beam is one member, analysed as straight pieces of 5 degrees or less and designed, resized, drawn and marked as one.
Against closed forms: moments and torsion within 0.3 % of the largest moment, deflection within 0.3 %. `benchmarks/curve1`
has one of each kind.

- **Torsion** of a beam curved in plan is needed for equilibrium. It is designed for all of it (NSCP 422.7.3.1; ACI 22.7.3.1),
  and its torsion stiffness is kept: 0.35 of the gross J, the factor of its bending stiffness. NSCP gives no value for J:
  confirm it for the job, or give `mods`.
- **Deflection** is that of the analysis, which has the twist, with the effective inertia of the designed section (NSCP 424.2.3).
  The softening of the torsion stiffness by cracking is taken the same as that in bending.
- **Arches.** Above 0.10 f'c Ag of compression, or with tension that counts, the design says FAILED: a beam design does not cover it.
- A column, wall or support between the two ends is refused: make it two beams there.
- A slab with a curved edge is designed on its bounding rectangle, and flagged.
- Dimensions of the curve (radius, centre) are not put on the plans.

## Steel members

```python
b.steel("A992", 345, 450)                                                          # name, Fy, Fu in MPa
b.column("2F-C4A", ("D", "1"), "2F", "W14X90_A992")                                # shape_steel is the section name
b.beam("2FBY-1", (16667, "1"), (16667, "2"), "2F", "W18X50_A992", pinned=True)      # pinned: a shear connection
b.curved_beam("2FGX-3", ("C", "2"), ("D", "2"), "2F", "W24X146_A992", through=(18000, 8000))
```

| Shape | Name |
|---|---|
| W, HP, M, rectangular and round HSS, Pipe | as in the AISC tables: `W14X90`, `HSS14X6X1/2`, `HSS16X0.375`, `Pipe8STD` |
| rolled and built-up I in mm, d x bf x tw x tf | `H_400X200X8X13`, `BH_600X250X10X16` |
| rectangular tube in mm, design wall 0.93 t or the whole wall | `RHS_200X100X6`, `RHSS_200X100X6` |
| one angle | `L4X4X1/4`, or in mm, legs x thickness: `L_100X75X8` |
| two angles, the first leg back to back, and the gap | `2L4X4X1/4X3/8`, `2L_100X75X8X10` |
| channel | `C8X11.5`, `MC8X20`, or in mm: `CH_200X75X9X12` |
| cold-formed C or Z with lips, depth x flange x lip x thickness | `LC_150X50X20X2.3`, `LZ_200X65X20X2` (see purlins below) |

`osd design` checks each member to NSCP Chapter 5 (AISC 360-10), LRFD: local buckling, compression with slender elements,
tension, bending about both axes with lateral-torsional buckling, shear, axial force with bending, deflection, and torsion
(with warping of I-shapes, AISC Design Guide 9). The forces in one check belong to one combination. The results are in
`steel.csv`, the report, the calculation PDF, the review page and a schedule sheet. The strengths are the same as in the AISC
design examples, and as in the steel module of sdt.

- **Connections are not designed.** `steel_end_forces.csv` and the schedule sheet give the governing forces at both ends.
- **Unbraced lengths** are read from the model: a beam is held where another member meets it, a column at its floors. Whether
  the slab holds the top flange is the engineer's to say: `steel: slab_braces_beams` in `design.yaml`, false at the start.
  K is 1.0. Give `members` there for other values.
- **Deflection limits**: L/360 live and L/240 total at the start. NSCP 512.3 gives no numbers: confirm them.
- **`osd loop`** takes the lightest section that passes from the lists of the job (`steel:` in `loop.yaml`), of the same family
  as the one in the model. With an empty list the size stays. Where steel frames carry the earthquake and a story drift is over
  its limit, it stiffens the braces of that story, or the columns and beams of its moment frames. A beam that only lacks bracing
  keeps its size and is reported.
- The steel beam is not composite with the slab. For the slab design it counts as the concrete beam of the same stiffness.
- **A pinned beam is pinned at the face of its support**, as in ETABS: its end shear bends the column with half the column depth
  as arm.
- **Stability** (NSCP 503, Appendix A-7): notional loads of 0.2 % of the gravity load, K = 1.0. Above a second-order drift of 1.1
  times the first-order one, the steel members take their forces from a direct analysis with 0.8 EI, 0.8 EA and 0.3 %.
- **Not covered**: the joint between a steel beam and a concrete column. `osd check` warns of one with a moment connection.

### Trusses

```python
b.truss("RT1", ("A", "1"), ("B", "1"), "RD", "2L_100X75X8X10_A36", "2L_90X90X8X10_A36", "2L_65X65X6X10_A36",      # top, bottom, web
        depth=800, panels=8, rise=1500, size=size)                                      # kind="pratt", "howe" or "warren"
b.truss("FT1", (0, 3000), (15000, 3000), "2F", TOP, BOTTOM, WEB, depth=1000, panels=10, kind="warren", bearing="top")
b.truss_load("RT1", "LIVEROOF", 2.4)                                                    # N per mm of plan, at the joints
b.pattern("WUP", "Wind"); b.truss_load("RT1", "WUP", -3.6)                              # wind lifts the roof
b.pattern("WDOWN", "Wind"); b.truss_load("RT1", "WDOWN", 2.3)                           # wind presses it down
b.beam("RDP-1", b.truss_joint("RT1", 2)[:2], b.truss_joint("RT2", 2)[:2], "RD", "W6X15_A992", pinned=True,
       elevation=b.truss_joint("RT1", 2)[2])                                            # a purlin between two trusses
b.brace("RDX-1", low[:2], high[:2], "RD", "HSS3X3X1/4_A36", bottom=low[2], top=high[2]) # bracing in the plane of the roof
```

The members are `RT1-TC1` and `RT1-TC2` (top chord on each side of the ridge; `-TC` without one), `RT1-BC`, `RT1-D1...` and
`RT1-V1...`. A truss is flat, pitched (`rise`) or of one slope (`depth_end`), and bears on its bottom or its top chord. Each
truss has its elevation in the drawings (trusses that are alike share one) and its members in a schedule.

- **Chords** run through their joints. They buckle in the plane of the truss between its joints, and out of it between the
  members that hold them sideways. `osd check` names a chord that nothing holds.
- **A roof needs bracing in its plane**, or it moves sideways as a whole. The analysis finds the load at which the structure
  buckles and stops when that is under its P-Delta loads.
- **One angle as a web** is taken as connected by its longer leg (NSCP 505.5(1)): `members: {"RT1-D*": {leg: short}}` in
  `design.yaml` for the other. The template uses the rules for plane trusses only, not those of box and space trusses.
- **Net area of angles and channels** in webs and braces: 0.60 of the gross area until the connection is known (NSCP 504.3),
  marked HOLD.
- **Two angles** get as many connectors as NSCP 505.6.2 asks. The sheet of each member says how many.
- **A chord in a rigid floor** shows no axial force in a linear analysis, here and in ETABS. Here it is found from the webs.
- **Wind**: the calculated wind pushes only at rigid floors. Give the wind on the walls of a shed as loads in patterns `WX`
  and `WY`, and the wind on a roof in `WUP` and `WDOWN`.
- Each truss has one span. The warping of open shapes under torsion is left out for angles and channels.
- **Which way the wind acts.** `WX` and `WY` blow both ways, so the combinations take them with both signs. `WUP` only lifts and
  `WDOWN` only presses. Each combination with wind is there without the roof wind, with `WUP` and with `WDOWN`; the wind drift
  combinations leave them out. Purlins and sheets need at least 0.77 kPa each way (NSCP 207E.2.2), so a roof needs both patterns.
  `osd check` warns when `WDOWN` is missing, and when `WX` or `WY` has wind on a roof.

### Cold-formed purlins

```python
b.steel("G", 275, 400)                                                                  # Fy, Fu of the coil in MPa
x, y, z = b.truss_joint("RT1", 2)
b.beam("RP-1", (x, 0), (x, 6000), "RD", "LC_200X65X20X2.3_G", elevation=z, pinned=True, angle=-9.5)     # turned with the roof
b.line_load("RP-1", "SDL", 0.27); b.line_load("RP-1", "LIVEROOF", 1.35); b.line_load("RP-1", "WUP", -1.8)
b.line_load("RP-1", "WDOWN", 1.2)
```

`LC_` and `LZ_` are checked to Part 3 of NSCP Chapter 5 (Sections 551 to 554, AISI S100-2007), LRFD: effective widths, yielding,
lateral-torsional and distortional buckling, shear, bending with shear, web crippling, compression, axial force with bending, and
deflection with the effective section. The properties, effective sections and strengths are those of the examples in the AISI
Cold-Formed Steel Design Manual. NSCP has misprints in some equations: `core/osd/steel/cold.py` says how they are read.

What holds a purlin is not in the model. Say it under `steel: purlins` in `design.yaml`, for all of them or by member:

| Value | At the start | What it does |
|---|---|---|
| `sheathing` | `none` | `through_fastened`: the roof sheets hold the upper flange. Under uplift the strength is `R Se Fy` (NSCP 554.6.1.1) |
| `sag_rods` | 0 | the weak-axis moment is that of a beam over the rods |
| `lap` | 0 | over an inner support, each side: both purlins work together there |
| `bearing` | 0 | length of the support under the flange, for web crippling; 0: the web hangs from a cleat |
| `fly_braces` | `false` | a purlin holds only the upper flange of the rafter under it. `true`: braces run from the purlins to its lower flange too, which uplift presses |
| `insulation`, `k_phi` | 0 | less strength under uplift; stiffness of the sheets against distortional buckling |

- **The uplift rule has limits**: depth / flange 2.8 to 4.5, depth / t 60 to 170, depth up to 295 mm, Fy up to 410 MPa, laps of
  1.5 depths over inner supports. `LC_150X65X20X2.3` is outside (2.31), `LC_150X50X20X2.3` is inside. Outside, the lower
  flange counts as free between the supports: brace it and give `Lb` under `members`. The conditions on sheets and screws are
  listed with each member, for the engineer to confirm.
- `angle` turns a purlin with the roof: positive turns its top towards local 3. For a member along +Y that is +X.
- Lapped purlins are one line in the analysis, without the extra stiffness of the laps.
- **Not covered**: twisting by a load beside the shear centre, the forces of the braces (NSCP 554.3.2), the anchorage of the roof
  against sliding down (NSCP 554.6.3.1), sag rods and cleats, holes in the web, shapes without lips, fatigue.
- `osd loop` takes the purlins from the list `beams`, C from C and Z from Z.

### A steel roof on its supports

The roof can be a job of its own, on supports at its rafter ends and with no columns: leave `seismic` and `wind` out of `criteria.yaml`
and give the roof wind in `WUP` and `WDOWN`. There is then no story drift to check, and the report leaves out what belongs to concrete.

- **A rafter over a ridge** is two beams that meet. They are checked as one rafter from support to support, in deflection and
  in-plane buckling, unless something carries the ridge (a ridge beam, a column) or the joint is released.
- **How the ends are held decides the forces.** Two pinned ends push outwards on what carries them; one end free to slide does not.
  Model the end the detail really gives, and give the reactions to whoever designs the support, uplift too.
- `osd check` warns when no brace lies in the plane of the roof.
- Roof wind of the main frame and of components differ: a purlin has a small wind area and higher pressures, more so at the edges
  (NSCP 207E). The pressures are the engineer's input.

### Steel frames for the earthquake

```python
b.brace("2F-BRA1", ("A", "1"), ("A", 3500), "2F", "HSS8X8X5/8_A500")     # from the level below up to the story, pinned
b.steel("X", 345, 450, ry=1.1, rt=1.1)                                   # Ry and Rt of a steel that NSCP Table 519-1 does not have
```

Beams welded to steel columns are moment frames; braces make braced frames. `system` in `criteria.yaml` says which rules they
follow, by its row in NSCP Table 208-11B; `moment_frames` and `braced_frames` in `design.yaml` say it when the two differ.

| System | Key | Seismic zone 4 | Checked (NSCP Chapter 5, Part 2A; AISC 341-05) |
|---|---|---|---|
| SMRF | `SC1` | no height limit | steel grade, width-thickness, strong column and weak beam, beam bracing, shear with hinges, panel zone |
| OMRF | `SC3` | **not permitted** | steel grade, connection forces |
| SCBF | `SB3` | 30 m | steel grade, width-thickness, brace slenderness, share of the braces in tension, beams at V and inverted V braces |
| OCBF | `SB4` | **not permitted** | steel grade, width-thickness and slenderness of the braces, beams at V and inverted V braces |

- Columns with more than 0.4 of their strength used take the overstrength forces alone (NSCP 521.3).
- **Connection forces**: `steel_connections.csv` and a schedule sheet give what NSCP Part 2A asks of beam ends, braces and column
  bases. Doubler and continuity plates are in `steel_joints.csv`. The connections themselves are the engineer's.
- `drawings` adds the elevations of these frames, with their moment connections.
- NSCP 522.8 prints 0.06 r E/Fy for the bracing of beams in a SMRF, AISC 341-16 comes to 0.086 for A992: the NSCP value is used.
  NSCP Table 521-1 has three misprints; how they are read is said in `core/osd/steel/seismic.py`.
- Not covered: collectors, column splices, gussets, intermediate moment frames, eccentric and buckling-restrained braces. One
  overstrength factor serves both directions. The weak story check counts concrete columns only.

## Going through a model: `osd review`

`osd review --open` makes `output/review/review.html`. It is one file that needs no internet and no Python: double-click it, or
send it to someone. A building of 2,500 members takes about 12 MB.

- **The building** in 3D, plan or elevation, coloured by ratio, size, type or mark; stories and kinds of member on and off;
  force diagrams, deflected shapes and modes for any load case or combination.
- **A member**, on a click: its force diagrams with the values under the pointer and the governing combination; every design
  check with its NSCP clause and the P-M diagrams; the section to scale with its bars, hoops, crossties
  and their 135° hooks, as the column schedule draws them; its model data, loads and share of the slabs.
- **Tables** below: open items, failing members, drift, irregularity, modes, and every table of the workbook. A row selects its member.
- **Marks.** Mark a member Checked, For revision or Question, with a note. The browser keeps them; *Save marks to a file* makes
  `review_marks.json`. Put it in `job/`: the next `osd review` shows the marks again, and says where the section or the ratio
  has changed since. `osd review --marks` lists them. A mark changes nothing in the model.

`osd review --analysis` leaves the member design out. The page adds load cases to combinations itself, with the live load
reduction of each member, so an envelope there is the design force; pattern live load is only in the design tables.

## How well it matches ETABS

Compared with ETABS 22 on the same models. "Forces" are the member forces over 2 % of the largest in their load case,
each measured against the largest force of that member and case.

| Benchmark | Periods, base shear | Member forces within 3 % |
|---|---|---|
| `t34`: 4 levels, frame, 149 members | 0.1 % | 99.97 % |
| `wall1`: 4 levels, frame and shear walls, 84 members | 1.4 % | 74 % |
| `curve1`: 2 levels, curved girder, curved cantilever and arch, 30 members | 0.3 % without wind (wind 3.3 %) | 77 % (91 % without wind) |
| `steel1`: 2 levels, concrete frame with a steel bay and a steel girder curved in plan, 42 members | 0.1 % | 99 % (the rest: 3.4 % apart in the torsion of six columns) |
| `steel2`: 4 levels, steel moment frames and braced frames, 154 members | 0.04 % | 98 % (the rest: small weak-axis forces and torsion of columns, at most 0.1 kN and 0.7 kN-m apart) |
| `truss1`: a hall with floor and roof trusses on concrete columns, 229 members | 0.4 % (3rd period 6 %) | gravity, live load and wind 94 %; earthquake 28 % static, 59 % spectrum (see trusses below) |
| a full-size frame of 2,602 members (not in this repository) | 0.7 % | 92 % (95 % of the forces over a quarter of the largest, away from its basement wall) |
| a full-size frame of 2,728 members (not in this repository) | 0.2 % | 91 % (97 %) |
| a full-size frame of 2,521 members (not in this repository) | 0.1 % | 92 % without wind (earthquake 98 %, gravity 83 %) |

The last two do not count the drift pattern, which differs on purpose, and the small added-torsion cases (1 to 4 % of
the earthquake moments; 4 to 8 % apart, as those cases have no P-Delta in that ETABS model). In brackets: forces over a quarter of the largest. The first of the two has slabs over
each other, and was given the mass that ETABS counts for them. The wind of the second is not counted because ETABS lists its
steps in another order and uses another leeward pressure (below).

What differs, and why:

- **Stories over a sub-level** (a landing or footing step where only a few columns have a joint). The template measures the
  story to the next level where at least half of its columns have a joint. ETABS measures it to the sub-level, with the
  shear of the few columns only, so its story stiffness there is not that of the story.
- **Beams and columns that join a wall.** The two programs have different shell elements, and the forces there depend on
  the mesh in both. Use the default wall mesh (1.25 m or finer) and check these members.
- **Slab edges with no beam.** ETABS gives such an edge its share of the load and sends it to the joints at its ends, past
  the beams; here the beams around the slab take it. `osd check` gives the area; `b.bare_edges_carry = True` does as ETABS.
- **Slabs over each other.** ETABS keeps one and drops the weight and the loads of the other; here both act, and `osd check` warns.
- **Curved beams** go to ETABS as straight pieces (`name-1`, `name-2`, ...). On `curve1` the gravity forces of the three curved
  beams agree within 2 %, except where a slab follows the curve: ETABS shares a slab with a many-sided edge in another way
  (12 % in the shear of the curved girder under live load, 11 % in the girder behind it, 53 % at the end of the small beam that
  lands on it). The wind there is 2.6 to 3.3 % apart for the reason below. The torsion of the floors under earthquake along X,
  which is small there, is up to 5 % apart in the spectrum case. A curved beam drawn as one in ETABS joins other beams at its two ends only.
- **Trusses.** ETABS gives the static earthquake force of a joint by the height of its story, here by its own height: a pitched
  roof gets 4 % more. The mass of a floor truss goes to its ends here (3 % more on that floor). With both taken as in ETABS,
  85 % of all forces on `truss1` are within 3 %, and the rest are small. Under gravity, live load and wind the axial forces are
  within 0.7 %, the main moments within 2.5 %. ETABS moves the mass of a pitched roof to the level of its story unless
  that is switched off, which hides the force in the roof bracing and lengthens the periods of a roof with rafters. The generated
  model has it off for both.
- **Round columns.** ETABS's torsion constant is 2.6 % low.
- **Period cap.** ETABS with typed Ca and Cv caps T at 1.4 TA in some models and 1.3 TA in others. Here NSCP 208.5.2.2
  applies: 1.3 TA in Zone 4.
- **Drift forces.** ETABS leaves out the least base shears, as NSCP 208.6.5.2 allows; here they are kept.
- **Pinned purlins on trusses.** ETABS puts the pin at the face of the chord, here it is at the joint: on a trial shed the
  moment of a 6 m purlin is 4.7 % larger here (the clear length is 5.86 m).
- **Wind** on stories without a diaphragm is lost in ETABS; here it goes to the floors.
- **Wind loads of the model in a pattern that also has automatic wind** are lost in ETABS; here both act. Roof wind in `WUP` and `WDOWN` is kept.
  `osd compare` lists these cases as different.
- **Leeward wind pressure** on floors of different plan. ETABS takes the largest leeward Cp of all floors for every floor; here
  each floor has its own (one building: 5.6 % less wind along Y). NSCP Figure 207B.4-1 does not say which.

On `t34`, design from OpenSees forces gives the same verdict as design from ETABS forces for every beam and column.
On the full-size frame it was checked on 44 columns: the same verdict in every check. Its member design takes about
16 minutes (2,113 beams, 489 columns); the analysis takes half a minute.
On the two newer frames, against earlier sdt designs from ETABS forces: the same verdict for 98.7 % and 97.9 % of the beams,
and 89.5 % and 90.6 % of the columns. Most of the column differences are joint shear, where this copy of sdt gives a lower
capacity than the version used then; some are not traced.

The design loop on `t34`, against the same loop run on ETABS:

| Loop | Same section changes | Same final sizes | Beams and columns that still fail |
|---|---|---|---|
| Strength | 219 of 219 | 149 of 149 | the same 12 columns |
| Strength and drift (wind limit h/1000) | the 277 of ETABS, then 29 more | 120 of 149 | the same 12 columns |

In the second, one story drift is 0.9998 of its limit in ETABS and 1.0008 here, so this loop resizes that story once more.
At equal sizes every design ratio agrees within 0.002 and every story drift within 0.23 %.

Two ratios are in use for beams. The report gives demand over the strength of the **bars chosen**. The pictures, the batch
table and the loop give the use of the **section's limits** (most steel, most shear, deflection), which is what decides a size.

## Drawings without AutoCAD

`plot: python` in `job/drawings.yaml` prints the sheets without AutoCAD: same page size and layout, letters drawn with the pen of
their colour (slightly heavier than from AutoCAD). It gives PDF and DXF. **DWG files and a title block kept as a DWG need AutoCAD.**

## Not covered

Steel connections, composite beams, space trusses, slabs as shells, foundations (reactions are given), nonlinear analysis, search for the cheapest frame. Slab panels
are designed whole: the slab around an opening is detailed by hand. The least wind load of NSCP 207B.4.7 is compared in the
report, not run as a load case.

## Licences

The template is under the MIT licence (`LICENSE`), as is the design code in `core/sdt`.
OpenSeesPy is free for research, education and internal use. A commercial product or service that uses it needs a licence
from its authors: the MIT licence here does not change that. The AISC section properties come from the package steelpy.
