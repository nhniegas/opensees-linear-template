"""``draw``: the check print or the submittal set of an analysed and designed building."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from osd.design.reasons import joint_columns
from osd.drawings import elevations, plans, plot, schedules, trusses
from osd.drawings.office import Office, find_office
from osd.drawings.sheets import CONTENT, Sheet, finish, make_sheet, sheet_problems

DEFAULT_FILE = Path(__file__).with_name("drawings.yaml")
DELIVERED = ".delivered.json"


def load_options(options: dict | None = None) -> dict:
    """The options over the defaults of ``drawings.yaml``. An unknown name is an error, not ignored."""
    import yaml

    base = yaml.safe_load(DEFAULT_FILE.read_text("utf-8"))
    for key, value in (options or {}).items():
        if key not in base:
            raise ValueError(f"drawings.yaml: unknown option {key!r}. Known: {', '.join(base)}")
        base[key] = {**base[key], **(value or {})} if isinstance(base[key], dict) else value
    return base


DEFAULTS = load_options()


@dataclass
class Issue:
    """Something not resolved: a failing check of a member, or of the building when ``member`` is blank."""

    text: str
    member: str = ""
    story: str = ""
    id: str = ""
    at: str = ""             # where it is clouded when it is not a member: "2F S-1" (slab mark), "W1 2F" (wall)

    @property
    def key(self) -> str:
        return self.member or self.at


@dataclass
class DrawingSet:
    kind: str
    folder: Path
    sheets: list[Sheet]
    pdf: Path                                    # the whole set
    files: list[Path] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)      # text clashes, drawings that do not fit


class SubmittalRefused(RuntimeError):
    """A check fails and no HOLD is recorded for it."""

    def __init__(self, issues: list[Issue]):
        self.issues = issues
        first = "\n".join(f"  {(i.member or 'BUILDING')}: {i.text}" for i in issues[:25])
        more = f"\n  and {len(issues) - 25} more" if len(issues) > 25 else ""
        super().__init__(f"No submittal: {len(issues)} item(s) fail or are not resolved. Fix them, or record a HOLD "
                         f"for each with its reason.\n{first}{more}")


def _short(reason: str) -> str:
    """``FAIL: joint shear above its strength (NSCP ...); ...`` -> ``JOINT SHEAR ABOVE ITS STRENGTH``."""
    text, out = str(reason), []
    while (outer := re.sub(r"\([^()]*\)", "", text)) != text:       # clauses can have their own: (ACI 18.6.2.1(c))
        text = outer
    for part in text.split(";"):
        part = re.sub(r"\bFAIL(ED)?\b\s*[:-]?", "", part)
        part = re.sub(r"^\s*NSCP [\d.]+\s*:", "", part)
        part = re.split(r"[,:]", part.strip(" .:-"))[0].strip()
        if part and part.upper() not in out:
            out.append(part.upper())
    return "; ".join(out) or "CHECK FAILS"


def design_issues(design) -> list[Issue]:
    """One issue per member whose design does not pass."""
    out = []
    if design is None:
        return [Issue("THE MEMBERS ARE NOT DESIGNED")]
    if design.beams is not None:
        for name, rows in design.beams.groupby("UniqueName", sort=False):
            bad = [s for s in rows["Design_Status"].astype(str) if s.strip().upper() not in ("OK", "PASS")]
            if bad:
                out.append(Issue("; ".join(dict.fromkeys(_short(s) for s in bad)), str(name), str(rows["Story"].iloc[0])))
    if design.columns is not None:
        bad = design.columns[design.columns["Column_Design_Status"].astype(str) != "PASS"]
        names = design.columns["UniqueName"].astype(str).unique()
        for name, rows in bad.groupby("UniqueName", sort=False):
            reasons = {}
            for end, reason in dict.fromkeys(zip(rows["End"], rows["Design_Status_Reason"].astype(str))):
                other = "above" if end == "J" else "below"
                text = joint_columns(reason, names, lambda n: "" if n == str(name) else other)      # the cloud is on its own
                reasons |= dict.fromkeys(_short(text).split("; "))
            if len(reasons) > 1:
                reasons.pop("CHECK FAILS", None)
            out.append(Issue("; ".join(sorted(reasons)), str(name), str(rows["Story"].iloc[0])))    # one order, so that equal items meet
    steel = getattr(design, "steel", None)
    for name, c in steel.checks.items() if steel is not None else ():
        if not c.passed:
            out.append(Issue("; ".join(dict.fromkeys(_short(p) for p in c.problems)), name, steel.demands[name].story))
    for m in getattr(design, "slab_marks", None) or []:
        if not m.passed:
            out.append(Issue(f"Slab {m.name} at {m.story}: does not pass", "", m.story, at=f"{m.story} {m.name}"))
    return out


def _as_issue(item) -> Issue:
    """An open item as given; a text on a slab mark or a wall story also says where its cloud goes."""
    out = _issue(item)
    if not out.member and not out.at:
        slab, wall = re.match(r"Slab (\S+) at ([^\s:]+)", out.text), re.match(r"Wall (\S+) ([^\s:]+):", out.text)
        out.at = f"{slab.group(2)} {slab.group(1)}" if slab else f"{wall.group(1)} {wall.group(2)}" if wall else ""
    return out


def _ascii(text: str) -> str:
    """What the drawing font has: a character it lacks prints as a question mark."""
    for a, b in (("\u0394", "D"), ("\u2264", "<="), ("\u2265", ">="), ("\u00d7", "x"), ("\u2013", "-"), ("\u2014", "-"),
                 ("\u2019", "'"), ("\u03c1", "rho"), ("\u03a9", "OMEGA"), ("\u03c6", "phi"), ("\u00b2", "2")):
        text = text.replace(a, b)
    return text.encode("ascii", "replace").decode()


def _issue(item) -> Issue:
    if isinstance(item, Issue):
        return item
    if isinstance(item, dict):
        return Issue(str(item.get("text") or item.get("reason") or ""), str(item.get("member") or ""),
                     str(item.get("story") or ""))
    return Issue(str(item))


def _held(issue: Issue, holds: list[Issue], raw: list) -> bool:
    """A hold covers a member by its name, and an item of the building by its text. With ``check`` it
    covers only that failing check: a member that fails two is free when both are held."""
    checks = []
    for hold, item in zip(holds, raw):
        if not hold.text.strip():
            raise ValueError(f"The HOLD on {hold.member or 'the building'} gives no reason")
        if issue.member:
            if hold.member == issue.member:
                checks.append(str(item.get("check") or "").upper() if isinstance(item, dict) else "")
        elif not hold.member:
            covers = str(item.get("covers") or "") if isinstance(item, dict) else ""
            if covers and covers.upper() in issue.text.upper():
                return True
    return bool(checks) and all(any(check in part for check in checks) for part in issue.text.upper().split("; "))


def _numbered(first: str, n: int) -> str:
    match = re.match(r"^(.*?)(\d+)$", first)
    return f"{match.group(1)}{int(match.group(2)) + n:0{len(match.group(2))}d}"


def _run(names: list[str]) -> str:
    """Names in a note: the first and the last of many."""
    from utilities.ordering import natural_key

    names = sorted(names, key=natural_key)
    return ", ".join(names) if len(names) <= 6 else f"{names[0]} TO {names[-1]}"


def _sheets(building, design, o: dict, work: Path, clouded: set) -> list[Sheet]:
    from etabs_api.workflows.framing_plans import extent
    from ezdxf import bbox, readfile

    out: list[Sheet] = []
    order = [s.name for s in building.stories]
    chosen = [s for s in order if s in o["stories"]] if o["stories"] else order
    unknown = set(o["stories"]) - set(order)
    if unknown:
        raise ValueError(f"drawings.yaml: no story named {', '.join(sorted(unknown))}")
    if o["plans"]:
        floors = plans.floor_plans(building, chosen)
        grids = plans.plan_grids(building, o["grids"])
        box = extent(floors)
        scale = plans.fit_scale(box, *CONTENT) if o["plan_scale"] == "auto" else float(o["plan_scale"])
        # the piers are named W1A, W1B, ...: the legs of the wall the schedule calls W1
        named = {str(w["name"]) for w in getattr(design, "walls", None) or []}
        wall_marks = {w.name: w.pier.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for w in building.walls.values()}
        wall_marks = {k: v for k, v in wall_marks.items() if v in named}
        for n, floor in enumerate(floors):
            file = work / f"plan {n + 1}.dxf"
            where = plans.write_plan(building, floor, grids, box, file, scale, o["dimensions"],
                                     getattr(design, "slab_panels", None), clouded, wall_marks)
            size = bbox.extents(readfile(file).modelspace(), fast=True)
            pad = 3.0 * scale
            window = (size.extmin.x - pad, size.extmin.y - 12.0 * scale, size.extmax.x + pad, size.extmax.y + pad)
            notes = [q.replace("{slab}", plans.slab_note(building, floor.story)) for q in o["plan_notes"]]
            if any(f.kind == "brace" and f.story == floor.story and not f.truss for f in building.frames.values()):
                frames = getattr(getattr(design, "steel", None), "frames", None)
                notes.append("A SINGLE HIDDEN LINE: BRACES BELOW THE FLOOR, OR IN THE PLANE OF THE ROOF." + (
                    " SEE THE STEEL FRAME ELEVATIONS." if o["steel_elevations"] and any(frames or ()) else ""))
            own = [t.name for t in building.trusses.values() if t.story == floor.story]
            if own:
                notes.append(f"TRUSS{'ES' if len(own) > 1 else ''} {_run(own)}: SEE THE TRUSS ELEVATIONS.")
            out.append(Sheet(_numbered(o["sheets"]["plans"], n), f"{floor.story} FRAMING PLAN", file, scale, window,
                             where, notes, floor.story, floor.elevation))

    room = (CONTENT[0] - 3.0, CONTENT[1] - 3.0)              # the window is 1 mm wider all round

    def add(pages, series: str, notes=()) -> None:
        for n, page in enumerate(pages):
            box = bbox.extents(readfile(page.path).modelspace(), fast=True)
            window = (box.extmin.x - 1, box.extmin.y - 1, box.extmax.x + 1, box.extmax.y + 1)
            out.append(Sheet(_numbered(o["sheets"][series], n), page.title, page.path, 1.0, window, page.where,
                             list(notes)))

    if design is not None:
        def of(frame):
            return None if frame is None else frame[frame["Story"].astype(str).isin(chosen)]
        beams, columns = of(design.beams), of(design.columns)
        if o["column_schedule"] and columns is not None and len(columns):
            smrf = getattr(getattr(design, "options", None), "smrf", True)
            add(schedules.column_pages(columns, work, room, float(o["column_section_scale"]), o["inner_ties"], smrf,
                                       order), "columns", o["column_notes"])
        if o["slab_schedule"] and getattr(design, "slab_marks", None):
            add(schedules.slab_pages(design.slab_marks, work, room), "slabs")
        if o["wall_schedule"] and getattr(design, "walls", None):
            add(schedules.wall_pages(design.walls, work, room, float(o["wall_section_scale"])), "walls")
        steel = getattr(design, "steel", None)
        if o["steel_schedule"] and steel is not None:
            add(schedules.steel_pages(steel, building, work, room, chosen), "steel", [*o["steel_notes"], *_purlin_notes(steel, building, chosen)])
        if o["steel_elevations"] and steel is not None and any(steel.frames):
            add(elevations.elevation_pages(steel, building, work, room), "elevations", o["elevation_notes"])
        if o["truss_elevations"] and steel is not None and building.trusses:
            add(trusses.truss_pages(steel, building, work, room, chosen), "trusses", o["truss_notes"])
        if o["beam_schedule"] and beams is not None and len(beams):
            add(schedules.beam_pages(beams, work, room, float(o["beam_schedule_size"]), order), "beams",
                o["beam_notes"])
    if not out:
        raise ValueError("Nothing to draw: no story has members, or every drawing is switched off")
    numbers = [s.number for s in out]
    if len(set(numbers)) < len(numbers):
        raise ValueError("Two sheets have the same number: change the first numbers in drawings.yaml `sheets`")
    return out


def _purlin_notes(steel, b, stories) -> list[str]:
    """What the calculation of the cold-formed members rests on, for the sheets."""
    from osd.steel.shapes import COLD

    alike: dict[tuple, list[str]] = {}
    for name, d in steel.demands.items():
        if d.story in stories and b.sections[d.section].shape.kind in COLD:
            own = steel.checks[name].values["purlin"]
            alike.setdefault(tuple(own.items()) if own else (), []).append(name)
    if not alike:
        return []
    out = ["LC, LZ: COLD-FORMED C AND Z WITH LIPS, DEPTH X FLANGE X LIP X THICKNESS IN mm, OUTSIDE DIMENSIONS."]
    for key, names in alike.items():
        if not key:
            continue
        own, n = dict(key), int(dict(key)["sag_rods"])
        parts = ["SHEETS SCREWED THROUGH THE MIDDLE OF THE UPPER FLANGE AT 300 mm MAX. (NSCP 554.6.1.1)" if own["sheathing"] == "through_fastened" else
                 "BRACE BOTH FLANGES AGAINST TWISTING (NSCP 554.3.2)", f"{n} SAG ROD{'S' if n > 1 else ''} IN EACH SPAN" if n else "NO SAG RODS"]
        if own["lap"]:
            parts.append(f"LAP {own['lap']:g} mm EACH SIDE OF THE INNER SUPPORTS")
        parts.append(f"FLANGE BOLTED TO A SUPPORT AT LEAST {own['bearing']:g} mm LONG" if own["bearing"] else "WEB BOLTED TO CLEATS, THE FLANGE CLEAR OF THE SUPPORT")
        out.append(f"{_run(names)}: {'; '.join(parts)}.")
    return out


class _Delivery:
    """Files are never written over one that was changed after we delivered it: it gets a new revision name."""

    def __init__(self, folder: Path):
        self.folder, self.record = folder, folder / DELIVERED
        self.known = json.loads(self.record.read_text("utf-8")) if self.record.is_file() else {}
        self.kept: list[str] = []

    def name(self, stem: str, suffix: str) -> Path:
        for tag in ("", *(f" - rev {c}" for c in "abcdefghijklmnopqrstuvwxyz")):
            path = self.folder / f"{stem}{tag}{suffix}"
            if not path.exists() or self.known.get(path.name) == _stamp(path):
                return path
            self.kept.append(path.name)
        raise RuntimeError(f"Too many revisions of {stem}{suffix} in {self.folder}")

    def done(self, files: list[Path]) -> None:
        self.known.update({p.name: _stamp(p) for p in files})
        self.record.write_text(json.dumps(self.known, indent=1), "utf-8")


def _stamp(path: Path) -> list:
    s = path.stat()
    return [s.st_size, round(s.st_mtime, 2)]


def _title_block(office: Office, work: Path, use_cad: bool) -> Path:
    """The project's title block beside the sheets. AutoCAD attaches only a DWG, so a DXF is saved as one."""
    source, folder = office.title_block, work / "Xref"
    folder.mkdir(exist_ok=True)
    if use_cad and source.suffix.lower() == ".dxf":
        out = folder / f"{source.stem}.dwg"
        plot.to_dwg(source, out, office, "-KeepLinetypeScale")
    else:
        out = folder / source.name
        shutil.copy2(source, out)
    return out


def _file_name(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r'[<>:"/\\|?*]', "-", text)).strip()


def draw(building, design, options: dict | None, out: Path, kind: str = "checkprint", issues=(), holds=(),
         office: Office | None = None, log=lambda text: None) -> DrawingSet:
    """Draw the set into ``out``.

    ``kind`` "checkprint": one PDF stamped FOR CHECKING; members that fail or are not resolved are clouded with
    their fault, and listed on the sheet. "submittal": clean sheets as DWG and PDF; refused
    (``SubmittalRefused``) while a check fails, unless a HOLD is recorded for it.

    ``issues``: open items beside the failures read from the design, each a text or
    ``{member, text, story}`` (no member: the building, such as drift or an irregularity).
    ``holds``: ``{member, reason, check}`` for a member (``check``: only that check), or
    ``{covers: <words of the item>, reason}`` for an item of the building. A hold is printed on the sheets.
    """
    if kind not in ("checkprint", "submittal"):
        raise ValueError("kind is 'checkprint' or 'submittal'")
    o = load_options(options)
    if o["plot"] not in ("auto", "autocad", "python"):
        raise ValueError("drawings.yaml: plot is auto, autocad or python")
    o["date"] = str(o["date"] or time.strftime("%Y-%m-%d"))
    raw_holds, given = list(holds), [_as_issue(i) for i in issues]
    said = {i.at for i in given if i.at}                        # a slab that the caller lists is not listed twice
    open_items = [i for i in design_issues(design) if not (i.at and i.at in said)] + given
    held = [_as_issue(h) for h in raw_holds]
    seen, unique = set(), []
    for i in open_items:
        if (i.key, i.text) not in seen:
            seen.add((i.key, i.text))
            unique.append(i)
    free = [i for i in unique if not _held(i, held, raw_holds)]
    if kind == "submittal" and free:
        raise SubmittalRefused(free)
    office = office if office is not None else find_office(o["title_block"])
    use_cad = o["plot"] != "python" and office.can_plot
    if o["plot"] == "autocad" and not use_cad:
        raise RuntimeError("plot: autocad needs AutoCAD 2022 and the drafting standard (OSD_DRAFTING_STANDARD)")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    delivery, result = _Delivery(folder), DrawingSet(kind, folder, [], folder)
    for n, i in enumerate(unique, 1):
        i.id = f"C{n:02d}"
    result.issues = unique
    say = result.messages.append
    if not office.can_make_sheet:
        say("The drafting standard is not set on this PC: plain sheets were used.")
    elif not office.title_block:
        say("No project title block was given: its place on the sheets is empty.")
    if not use_cad:
        say("Plotted without AutoCAD: PDF only" + (", with DXF files in place of DWG." if kind == "submittal" else "."))

    with tempfile.TemporaryDirectory(prefix="osd_draw_", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        sheets = result.sheets = _sheets(building, design, o, work,
                                        {i.key for i in unique} if kind == "checkprint" else set())
        log(f"{len(sheets)} sheets")
        if office.title_block:
            office = replace(office, title_block=_title_block(office, work, use_cad))
            if not use_cad:
                say("The title block is a reference to another drawing: a plot without AutoCAD does not show it.")
            if kind == "submittal":
                target = folder / "Xref" / office.title_block.name
                target.parent.mkdir(exist_ok=True)
                if target.exists() and target.read_bytes() != office.title_block.read_bytes() \
                        and delivery.known.get(target.name) != _stamp(target):
                    say(f"Xref/{target.name} was changed after it was delivered: it was kept.")
                else:
                    shutil.copy2(office.title_block, target)
                    result.files.append(target)
        shown: set[str] = set()

        def build(job) -> list[str]:
            n, sheet = job
            make_sheet(sheet, work / f"{_file_name(sheet.number)}.dxf", office)
            here = [i for i in unique if i.key in sheet.where]
            shown.update(i.id for i in here)
            if kind == "checkprint":
                general = [i for i in unique if not i.member] if n == 0 else []
                sheet.marks = [(i.id, i.key, _ascii(i.text).upper()) for i in here]
                lines = [f"{i.id} {_ascii(i.text).upper()}" for i in general]
                lines += _grouped([i for i in here if i not in general])
                finish(sheet, office, o, "FOR CHECKING", lines, "TO RESOLVE:" if lines else "")
            else:
                lines = _grouped([Issue(h.text, h.member) for h in held if h.member in sheet.where])
                lines += [f"BUILDING: {_ascii(h.text).upper()}" for h in held if n == 0 and not h.member]
                finish(sheet, office, o, "", lines, "HOLD:" if lines else "")
            return sheet_problems(sheet, office)

        with ThreadPoolExecutor(3) as pool:                    # the tools of the office are programs of their own
            for found in pool.map(build, enumerate(sheets)):
                result.problems += found
        for i in unique:
            if i.member and i.id not in shown:
                result.problems.append(f"{i.id} {i.member} is on no sheet: {i.text}")
        names = {s.number: _file_name(" ".join(q for q in (s.number, o["code"], s.title) if q)) for s in sheets}
        pdfs = [work / f"{_file_name(s.number)}.pdf" for s in sheets]
        if use_cad:
            log("Plotting with the AutoCAD core console")
            plot.autocad([(s.dxf, s.dxf.with_suffix(".dwg"), s.layout, p) for s, p in zip(sheets, pdfs)], office,
                         int(o["at_once"]))
        else:
            plot.python([(s.dxf, s.layout, p) for s, p in zip(sheets, pdfs)])
        if kind == "submittal":
            for s, p in zip(sheets, pdfs):
                for file in (s.dxf.with_suffix(".dwg") if use_cad else s.dxf, p):
                    target = delivery.name(names[s.number], file.suffix)
                    shutil.copy2(file, target)
                    result.files.append(target)
        title = "CHECK PRINT" if kind == "checkprint" else "SUBMITTAL SET"
        merged = work / "set.pdf"
        plot.merge(pdfs, merged)
        result.pdf = delivery.name(_file_name(f"{o['code']} {title}"), ".pdf")
        shutil.copy2(merged, result.pdf)
        result.files.append(result.pdf)
        delivery.done(result.files)
        for name in delivery.kept:
            say(f"{name} was changed after it was delivered: it was kept, and the new one has a revision name.")
    return result


def _grouped(items: list[Issue]) -> list[str]:
    """``COLUMN SHEAR STRENGTH: C01 GF-C1, C02 GF-C1A``: one line per fault."""
    groups: dict[str, list[str]] = {}
    for i in items:
        name = f"{i.id}\u00a0{i.member}".strip("\u00a0")           # not parted at a line end
        groups.setdefault(_ascii(i.text).upper(), []).append(name)
    return [f"{text}: ".lstrip() + ", ".join(members) for text, members in groups.items()]

