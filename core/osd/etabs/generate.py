"""Write the building into a new ETABS model, for verification only: the same coordinates,
sections, modifiers, releases, loads, P-Delta, mass source and lateral cases."""
from __future__ import annotations

from pathlib import Path

from osd.analysis.run import Settings
from osd.loads.lateral import nscp_spectrum
from osd.model.building import G, Building
from osd.model.mesh import build_mesh

FLAGS = ("XDir", "XDirPlusE", "XDirMinusE", "YDir", "YDirPlusE", "YDirMinusE")


class GenerateError(RuntimeError):
    pass


def _ok(result, what: str):
    code = result[-1] if isinstance(result, (list, tuple)) else result
    if code != 0:
        raise GenerateError(f"ETABS refused: {what}")
    return result


def objects(b: Building) -> list[tuple]:
    """The frame objects of ETABS: (name, member, from, to, start distance, length, first, last). A curved
    member is one object for each of its straight pieces: ``name-1``, ``name-2``, ..."""
    out = []
    for f in b.frames.values():
        for k, (p, q, start, long) in enumerate(f.pieces, 1):
            out.append((f"{f.name}-{k}" if f.path else f.name, f, p, q, start, long, k == 1, k == len(f.pieces)))
    return out


def turned(p, q) -> bool:
    """Whether ETABS runs a frame object from ``q`` to ``p``: it starts at the lower end, then at that of the
    smaller X, then of the smaller Y. ``_frames`` checks it on every object."""
    for c in (2, 0, 1):
        if abs(p[c] - q[c]) > 0.01:
            return p[c] > q[c]
    return False


def write_model(model, b: Building, settings: Settings, path) -> dict[str, str]:
    """Build ``b`` in the ETABS ``model`` and save it at ``path``. Returns warnings by topic."""
    from etabs_api.workflows import model_setup as ms

    log = ms.SetupLog()
    _ok(model.InitializeNewModel(9), "a new model in N-mm")
    _ok(model.File.NewBlank(), "a blank model")
    _ok(model.SetPresentUnits(9), "units N-mm")
    names = [s.name for s in b.stories]
    heights = [s.elevation - (b.stories[k - 1].elevation if k else b.base) for k, s in enumerate(b.stories)]
    n = len(names)
    _ok(model.Story.SetStories_2(b.base, n, names, heights, [True] * n, ["None"] * n, [False] * n, [0.0] * n,
                                 [0] * n), "the stories")
    for m in b.materials.values():
        steel = getattr(m, "steel", False)
        _ok(model.PropMaterial.SetMaterial(m.name, 1 if steel else 2), m.name)
        _ok(model.PropMaterial.SetMPIsotropic(m.name, m.E, m.nu, 9.9e-6), m.name)
        _ok(model.PropMaterial.SetWeightAndMass(m.name, 1, m.weight), m.name)
        if steel:
            _ok(model.PropMaterial.SetOSteel_1(m.name, m.fy, m.fu, 1.1 * m.fy, 1.1 * m.fu, 1, 0, 0.015, 0.11, 0.17, -0.1), m.name)
            continue
        _ok(model.PropMaterial.SetOConcrete_1(m.name, m.fc, False, 0.0, 2, 4, 0.0022, 0.005, -0.1, 0.0, 0.0), m.name)
    used = {f.section for f in b.frames.values()}
    for s in b.sections.values():
        if s.name not in used:
            continue
        if s.steel:                       # a general section: the properties used here, whatever catalogue ETABS has
            q = s.shape
            _ok(model.PropFrame.SetGeneral(s.name, s.material, q.d, q.bf, q.A, q.As2, q.As3, q.J, q.Iy, q.Ix, q.Sy, q.Sx, q.Zy, q.Zx,
                                           q.ry, q.rx), s.name)
        elif s.circular:
            _ok(model.PropFrame.SetCircle(s.name, s.material, s.depth), s.name)
        else:
            _ok(model.PropFrame.SetRectangle(s.name, s.material, s.depth, s.width), s.name)
    _patterns(model, b, settings, ms, log)
    for name in dict.fromkeys(b.diaphragms.values()):
        there = {str(v) for v in ms.as_list(model.Diaphragm.GetNameList(0, [])[1])}
        if name not in there:                     # a blank model already has a rigid D1
            _ok(model.Diaphragm.SetDiaphragm(name, False), f"diaphragm {name}")
    frames, mesh = objects(b), build_mesh(b)
    _frames(model, b, frames, mesh.offsets)
    _rigid_factors(model, frames, ms)
    _areas(model, b, mesh, ms, log)
    for n, dofs in mesh.supports.items():
        point = _ok(model.PointObj.AddCartesian(*mesh.xyz[n], "", "", "Global"), "a support")[0]
        flags = [d in dofs for d in ("UX", "UY", "UZ", "RX", "RY", "RZ")]
        _ok(model.PointObj.SetRestraint(point, flags), "a support")
    for load in b.line_loads:
        end = b.frames[load.frame].length if load.b is None else load.b
        way = {"down": 10, "X": 4, "Y": 5, "2": 2, "3": 3}[load.direction]
        for name, f, p, q, start, long, *_ in frames:
            lo, hi = max(load.a, start), min(end, start + long)
            if f.name != load.frame or hi - lo < 1e-3:
                continue
            w = [load.wa + (load.wb - load.wa) * (x - load.a) / (end - load.a) for x in (lo, hi)]
            at = (lo - start, hi - start)
            if turned(p, q):
                at, w = (long - at[1], long - at[0]), [(-1 if way == 3 else 1) * v for v in w[::-1]]
            _ok(model.FrameObj.SetLoadDistributed(name, load.pattern, 1, way, *at, *w,
                                                  "Local" if way < 4 else "Global", False, False), f"load on {name}")
    for load in b.point_loads:
        point = _ok(model.PointObj.AddCartesian(*load.point, "", "", "Global"), "a point load")[0]
        _ok(model.PointObj.SetLoadForce(point, load.pattern, list(load.force), False, "Global"), "a point load")
    cut = [s.name for s in b.slabs.values() if s.holes]
    if cut:
        log.problems.append(f"the holes of these slabs are not in ETABS, which has them whole: {', '.join(cut)}")
    apart = [f.name for f in b.frames.values() if not f.joined and not f.truss]
    if apart:
        log.problems.append(f"joined to what crosses them in ETABS, not in OpenSees: {', '.join(apart)}")
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    _cases(model, b, settings, ms, log, path)
    _ok(model.File.Save(str(path)), f"saving {path}")
    return {str(k): str(v) for k, v in enumerate(log.problems)}


def _patterns(model, b, settings, ms, log) -> None:
    # the Dead and Live of a blank model go out of the way first: ETABS takes LIVE and Live for one name
    spare = {}
    for name in ("Dead", "Live"):
        if name in {str(v) for v in ms.as_list(model.LoadPatterns.GetNameList()[1])}:
            spare[name] = f"BLANK MODEL {name}"
            _ok(model.LoadCases.ChangeName(name, spare[name]), f"the load case {name} of a blank model")
            _ok(model.LoadPatterns.ChangeName(name, spare[name]), f"the load pattern {name} of a blank model")
    lateral = {}
    for name, (_, _, capped) in (settings.seismic_cases if settings.seismic else {}).items():
        lateral[name] = "Seismic" if capped else "Seismic (Drift)"
    for name in (settings.wind_cases if settings.wind else ()):
        lateral[name] = "Wind"
    both = [n for n in lateral if n in b.patterns]
    if both:
        log.problems.append(f"{', '.join(both)}: loads of the model and automatic wind in one pattern. ETABS keeps only the automatic wind: its cases do not compare")
    for name, kind, weight in [*((p.name, p.kind, p.self_weight) for p in b.patterns.values()),
                               *((k, v, 0.0) for k, v in lateral.items() if k not in b.patterns)]:
        _ok(model.LoadPatterns.Add(name, ms._pattern_type(kind), weight, True), f"load pattern {name}")
    for name in spare.values():
        model.LoadCases.Delete(name)
        model.LoadPatterns.Delete(name)
    left = {str(v) for v in ms.as_list(model.LoadPatterns.GetNameList()[1])} & set(spare.values())
    if left:
        raise GenerateError(f"ETABS kept {', '.join(left)} with its self weight")


def _frames(model, b, frames, offsets) -> None:
    api = model.FrameObj
    for wanted, f, p, q, start, long, first, last in frames:
        name = _ok(api.AddByCoord(*p, *q, "", f.section, wanted, "Global"), wanted)[0]
        if name != wanted:
            raise GenerateError(f"{wanted} was named {name!r}: two members in one place?")
        back = turned(p, q)
        first_point = _ok(api.GetPoints(name, "", ""), f"{name} ends")[0]
        there = _ok(model.PointObj.GetCoordCartesian(first_point, 0.0, 0.0, 0.0, "Global"), f"{name} ends")[:3]
        if max(abs(float(a) - c) for a, c in zip(there, q if back else p)) > 1.0:
            raise GenerateError(f"{name}: ETABS starts it at {there}, not at {q if back else p}")
        way = -1 if back else 1                                       # its ends change places
        mods = [f.mods.get(k, 1.0) for k in ("A", "V2", "V3", "J", "I22", "I33")] + [1.0, f.mods.get("W", 1.0)]
        s = b.sections[f.section]
        if s.steel:                       # a tube weighs more than its design wall
            m = b.materials[s.material]
            mods[-1] *= s.line_weight(m) / (s.area * m.weight)
        _ok(api.SetModifiers(name, mods), f"{name} modifiers")
        if f.angle:
            _ok(api.SetLocalAxes(name, way * f.angle), f"{name} local axes")
        released = (f.release_i if first else "", f.release_j if last else "")[::way]
        if any(released):
            ends = [[k in r.split() for k in ("P", "V2", "V3", "T", "M2", "M3")] for r in released]
            _ok(api.SetReleases(name, *ends, [0.0] * 6, [0.0] * 6), f"{name} releases")
        if f.path:                       # the face of the column may lie beyond the first piece: ETABS would stop there
            at_i, at_j = offsets[f.name][0] - start, offsets[f.name][1] - (f.length - start - long)
            faces = [min(max(v, 0.0), long - 2.0) for v in (at_i, at_j)][::way]
            _ok(api.SetEndLengthOffset(name, False, *faces, f.rigid_zone), f"{name} end offsets")
        elif f.kind == "brace" or f.truss:                             # from joint to joint
            _ok(api.SetEndLengthOffset(name, False, 0.0, 0.0, 0.0), f"{name} end offsets")
        else:
            _ok(api.SetEndLengthOffset(name, True, 0.0, 0.0, f.rigid_zone), f"{name} end offsets")
        _ok(api.SetInsertionPoint(name, f.cardinal, False, False, [0.0] * 3, [0.0] * 3), f"{name} insertion point")
        _ok(api.SetOutputStations(name, 1 if f.kind == "beam" else 2, 500.0, 3), f"{name} stations")


def _rigid_factors(model, frames, ms) -> None:
    """The rigid zone factor. SetEndLengthOffset drops it (0) when the offsets are automatic."""
    key = "Frame Assignments - End Length Offsets"
    tables = model.DatabaseTables
    current = tables.GetTableForEditingArray(key, "", 0, [], 0, [])
    fields = [str(v) for v in ms.as_list(current[1])]
    values = ["" if v is None else str(v) for v in ms.as_list(current[3])]
    width = len(fields)
    rows = [values[k:k + width] for k in range(0, len(values), width)]
    name, factor = fields.index("UniqueName"), fields.index("RigidFact")
    zone = {n: f.rigid_zone for n, f, *_ in frames}
    for row in rows:
        row[factor] = f"{zone[row[name]]:g}"
    _ok(tables.SetTableForEditingArray(key, 0, fields, len(rows), [v for row in rows for v in row]), "rigid zones")
    applied = tables.ApplyEditedTables(True, 0, 0, 0, 0, "")
    if int(applied[0]) or int(applied[1]):
        raise GenerateError(f"rigid zone factors: {applied[4]}")
    check = model.FrameObj.GetEndLengthOffset(next(iter(zone)), False, 0.0, 0.0, 0.0)
    if abs(float(check[3]) - next(iter(zone.values()))) > 1e-6:
        raise GenerateError(f"ETABS did not keep the rigid zone factor: {check}")


def _areas(model, b, mesh, ms, log) -> None:
    done = set()
    for w in b.walls.values():
        section = f"W{w.thickness:g}_{w.material}"
        if section not in done:
            _ok(model.PropArea.SetWall(section, 1, 1, w.material, w.thickness), section)
            done.add(section)
        if w.pier:
            model.PierLabel.SetPier(w.pier)
        m = w.mods
        # one object per shell of our mesh: ETABS leaves a wall object as a single element by default,
        # which is much too stiff, and both programs must solve the same mesh to be compared
        for k, shell in enumerate(s for s in mesh.shells if s.wall == w.name):
            xs, ys, zs = zip(*(mesh.xyz[n] for n in shell.nodes))
            out = _ok(model.AreaObj.AddByCoord(4, list(xs), list(ys), list(zs), "", section, f"{w.name}-{k + 1}",
                                               "Global"), w.name)
            name = next(v for v in out if isinstance(v, str))
            _ok(model.AreaObj.SetModifiers(name, [m.get(k, 1.0) for k in ("f11", "f22", "f12", "m11", "m22", "m12")]
                                           + [1.0] * 4), f"{name} modifiers")
            if w.pier:
                _ok(model.AreaObj.SetPier(name, w.pier), f"{name} pier")
    one_way = {}
    for s in b.slabs.values():
        section = f"S{s.thickness:g}_{s.material}" + ("_1W" if s.one_way else "")
        if section not in done:
            _ok(model.PropArea.SetSlab(section, 0, 3, s.material, s.thickness), section)
            one_way[section] = s.one_way
            done.add(section)
        z = b.level(s.story)
        xs, ys = [p[0] for p in s.outline], [p[1] for p in s.outline]
        out = _ok(model.AreaObj.AddByCoord(len(xs), xs, ys, [z] * len(xs), "", section, s.name, "Global"), s.name)
        name = next(v for v in out if isinstance(v, str))
        if s.opening:
            _ok(model.AreaObj.SetOpening(name, True), f"{name} opening")
            continue
        if s.span_angle:
            _ok(model.AreaObj.SetLocalAxes(name, s.span_angle), f"{name} local axes")
        if s.story in b.diaphragms:
            _ok(model.AreaObj.SetDiaphragm(name, b.diaphragms[s.story]), f"{name} diaphragm")
        for pattern, q in s.loads.items():
            if q:
                _ok(model.AreaObj.SetLoadUniform(name, pattern, q, 10, True, "Global"), f"{name} load")
    ms.set_one_way_slabs(model, one_way, log)


def _mass_at_joints(model, ms) -> None:
    """ETABS moves all mass to the levels of the stories, that of a pitched roof to the joints of its bottom chords. Trusses under
    no rigid floor keep it at their joints here."""
    key, tables = "Mass Source Definition", model.DatabaseTables
    current = tables.GetTableForEditingArray(key, "", 0, [], 0, [])
    fields = [str(v) for v in ms.as_list(current[1])]
    values = ["" if v is None else str(v) for v in ms.as_list(current[3])]
    lump = next((k for k, name in enumerate(fields) if "lump" in name.lower()), None)
    if lump is None:
        raise GenerateError(f"ETABS has no lumping in {key}: {', '.join(fields)}")
    for row in range(0, len(values), len(fields)):
        if values[row + lump]:
            values[row + lump] = "No"
    _ok(tables.SetTableForEditingArray(key, 0, fields, len(values) // len(fields), values), key)
    applied = tables.ApplyEditedTables(True, 0, 0, 0, 0, "")
    if int(applied[0]) or int(applied[1]):
        raise GenerateError(f"{key}: {applied[4]}")


def _cases(model, b, settings, ms, log, path) -> None:
    source = {k: v for k, v in b.mass_source.items() if v}
    _ok(model.PropMaterial.SetMassSource_1(False, False, True, len(source), list(source), list(source.values())),
        "the mass source")
    floors = [b.level(s) for s in b.diaphragms]
    rafters = any(f.kind == "beam" and not f.path and abs(f.i[2] - f.j[2]) > 1.0 for f in b.frames.values())
    if rafters or any(all(p is None or abs(p[2] - z) > 1.0 for chord in t.joints.values() for p in chord for z in floors) for t in b.trusses.values()):
        _mass_at_joints(model, ms)
    if settings.pdelta and b.pdelta:
        rows = [{"LoadPattern": k, "ScaleFactor": v, "RelConTol": 0.0001 if not i else "",
                 "AutoMethod": "Iterative Based on Loads" if not i else ""} for i, (k, v) in enumerate(b.pdelta.items())]
        ms._edit_table(model, "P-Delta Option Definition", rows, log, replace_all=True)
    top = b.stories[-1].name
    s = settings.seismic
    if s:
        rows = []
        for name, (direction, sign, _) in settings.seismic_cases.items():
            on = [f"{direction}DirPlusE"] * (sign >= 0) + [f"{direction}DirMinusE"] * (sign <= 0)
            rows.append({"Name": name, "IsAuto": "No", "EccRatio": s.eccentricity, "TopStory": s.top or top,
                         "BotStory": s.bottom or "Base", "PeriodType": "Program Calculated",
                         "Ct": round(s.ct / 0.0731 * 0.03, 6), "CoeffOpt": "User Defined", "Ca": s.ca, "Cv": s.cv,
                         "Na": 1, "Nv": s.nv, "I": s.importance, "R": s.r, **{f: "Yes" if f in on else "No" for f in FLAGS}})
        ms._edit_table(model, ms.SEISMIC_TABLE, rows, log)
        ms._edit_table(model, "Functions - Response Spectrum - UBC 97",
                       [{"Name": ms.SPECTRUM_FUNCTION, "Ca": s.ca, "Cv": s.cv, "DampRatio": 0.05}], log)
        modal = model.LoadCases.ModalEigen
        existing = {str(c) for c in ms.as_list(model.LoadCases.GetNameList()[1])}
        if ms.MODAL_CASE not in existing:
            _ok(modal.SetCase(ms.MODAL_CASE), "the modal case")
        _ok(modal.SetNumberModes(ms.MODAL_CASE, settings.modes, 1), "the number of modes")
        spectrum = model.LoadCases.ResponseSpectrum
        for name, (direction, scale) in settings.spectra.items():
            _ok(spectrum.SetCase(name), name)
            _ok(spectrum.SetLoads(name, 1, ["U1" if direction == "X" else "U2"], [ms.SPECTRUM_FUNCTION],
                                  [scale or G * s.importance / s.r], ["Global"], [0.0]), name)
            _ok(spectrum.SetModalCase(name, ms.MODAL_CASE), name)
            _ok(spectrum.SetEccentricity(name, s.eccentricity), name)
        nscp_spectrum(s.ca, s.cv)
    w = settings.wind
    if w:
        rows = [{"Name": name, "IsAuto": "No", "Exposure": "Diaphragms", "TopStory": w.top or top,
                 "BotStory": w.bottom or "Base", "Parapet": "No", "UserCp": "No", "ASCECase": "Create All",
                 "e1": w.eccentricity, "e2": w.eccentricity, "WindSpeed": w.speed_mph, "ExpType": w.exposure,
                 "kzt": w.kzt, "GustFact": w.gust, "Kd": w.kd, "Angle": 0} for name in settings.wind_cases]
        ms._edit_table(model, ms.WIND_TABLE, rows, log)
    ms.use_preset_pdelta(model, log)
    if w:
        # any later table edit drops the wind patterns ETABS generated: a saved and reopened model has them
        ms.save_and_reopen(model, str(path), log)
