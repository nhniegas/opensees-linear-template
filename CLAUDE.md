# Working in this folder (Claude Code; Antigravity reads AGENTS.md, which points here)

This is either the **master template** (it has `tools/` and `benchmarks/`) or a **job** (it has `job/job.lock`). A job holds only its own files:
`osd.cmd` runs the released version it is fixed to, in `releases/` of the master (`job/job.lock` names both).

## In a job

1. Read `job/brief.md`, then the yaml files in `job/`. Write decisions and HOLD items in the brief.
2. Write the building in `job/model.py`. Every size goes through `sizes`. Coordinates in mm, forces in N, pressures in N/mm2.
   Section names tell the loop their size: `CR_600X600_C04_G60`, `C_700_C04_G60` (round), `G_300X500_...` (girder),
   `B_...` (secondary beam), `FTB_...` (tie beam), `W18X50_A992` (steel: shape_material),
   `2L_100X75X8X10_A36`, `L_90X90X8_A36`, `CH_200X75X9X12_A36` (angles and channels), `LC_150X50X20X2.3_G`, `LZ_200X65X20X2_G` (cold-formed purlins: depth, flange, lip,
   thickness; how they are held: `purlins` in `design.yaml`). Trusses: `b.truss(...)`, their loads
   `b.truss_load(...)`, places for purlins `b.truss_joint(...)`. Brace a roof in its plane; give its wind in `WUP` (up) and
   `WDOWN` (down), each acting one way only, and the wind on the walls of a shed in `WX` and `WY`.
   Steel diagonals: `b.brace(...)`. The rules their frames follow come from `system` in `criteria.yaml`.
3. `osd check`, then `osd analyze`. Settle every FAIL and read every WARN before designing.
4. `osd design`. Read `output/results/irregularity.txt`: the types listed "for the engineer to judge" are the engineer's.
5. `osd loop` proposes sizes. Show the engineer the change log; run `osd accept-sizes` only on their word.
6. `osd review` for the engineer to go through the model. Their marks come back as `job/review_marks.json`: read them with
   `osd review --marks`, answer each question and propose each revision; change sizes only on their word.
7. `osd view`, `osd report`, `osd draw --checkprint`. The submittal is refused while a check
   fails without a HOLD in `job/holds.yaml`; write one only on the engineer's word.

Rules:

- NSCP 2015 governs. Read a clause before citing it. Cite as "NSCP 418.6.2.1 (ACI 18.6.2.1)".
- Site values, system, R, sizes and details are the engineer's decisions: ask, or mark HOLD. Never invent one.
- Report failures and differences as they are. Never tune a value to make something pass or match.
- Change only `job/`. A fix of the template goes to the master and is released there. Never edit `releases/`.
- `osd update` shows what a newer version changes in the results. Run `osd update --apply` only on the engineer's word.
- After a submittal: `osd archive`, and offer `osd freeze`.
- `osd etabs` starts its own ETABS and closes it. Never touch one the user has open.

## In the master

- `core/sdt` is a copy: never edit it. Fix sdt, then `osd sync-sdt --copy`.
- After a change: `pytest`, and `python benchmarks/compare_reference.py t34` (and `wall1`) when it can move results.
- Jobs see only releases. When a change is for them: raise `VERSION`, commit, `osd release`. A released version is never changed, only followed
  by a newer one.
- The repository is public: no client names, models, company templates or personal paths. Client benchmarks stay in
  `benchmarks/private/`, which git ignores.
- OpenSeesPy holds one model per process. Work that builds several models at once uses separate processes.

| Folder (in the master, or in the release a job uses) | Holds |
|---|---|
| `core/osd/model`, `loads`, `analysis` | the building, its loads, the OpenSees run |
| `core/osd/results` | story results, drift, and the tables sdt reads as if from ETABS |
| `core/osd/design`, `irregularity`, `loop` | design with the sdt rules |
| `core/osd/model/truss.py`, `drawings/trusses.py` | the layouts of a truss, its sheets |
| `core/osd/steel` | steel shapes, the strengths of NSCP chapter 5, bracing, member checks; `seismic`, `frames`: Part 2A; `stability`; `cold`, `purlins`: cold-formed C and Z |
| `core/osd/viz`, `report`, `drawings`, `batch` | output |
| `core/osd/review` | the review page: data, page and its arithmetic (`calc.js`), marks |
| `core/osd/etabs` | the verification model and the comparison |
| `core/osd/job.py`, `jobs.py`, `cli.py` | a job; releases, updates and archives; the commands |
