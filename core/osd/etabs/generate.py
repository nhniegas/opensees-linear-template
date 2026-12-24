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
        _ok(model.PropMaterial.SetMaterial(m.name, 2), m.name)
        _ok(model.PropMaterial.SetMPIsotropic(m.name, m.E, m.nu, 9.9e-6), m.name)
        _ok(model.PropMaterial.SetWeightAndMass(m.name, 1, m.weight), m.name)
        _ok(model.PropMaterial.SetOConcrete_1(m.name, m.fc, False, 0.0, 2, 4, 0.0022, 0.005, -0.1, 0.0, 0.0), m.name)
    used = {f.section for f in b.frames.values()}
    for s in b.sections.values():
        if s.name not in used:
            continue
        if s.circular:
            _ok(model.PropFrame.SetCircle(s.name, s.material, s.depth), s.name)
        else:
            _ok(model.PropFrame.SetRectangle(s.name, s.material, s.depth, s.width), s.name)
    _patterns(model, b, settings, ms, log)
    for name in dict.fromkeys(b.diaphragms.values()):
        there = {str(v) for v in ms.as_list(model.Diaphragm.GetNameList(0, [])[1])}
        if name not in there:                     # a blank model already has a rigid D1
            _ok(model.Diaphragm.SetDiaphragm(name, False), f"diaphragm {name}")
    _frames(model, b)
    _rigid_factors(model, b, ms)
    mesh = build_mesh(b)
    _areas(model, b, mesh, ms, log)
    for n, dofs in mesh.supports.items():
        point = _ok(model.PointObj.AddCartesian(*mesh.xyz[n], "", "", "Global"), "a support")[0]
        flags = [d in dofs for d in ("UX", "UY", "UZ", "RX", "RY", "RZ")]
        _ok(model.PointObj.SetRestraint(point, flags), "a support")
    for load in b.line_loads:
        end = b.frames[load.frame].length if load.b is None else load.b
        way = {"down": 10, "X": 4, "Y": 5, "2": 2, "3": 3}[load.direction]
        _ok(model.FrameObj.SetLoadDistributed(load.frame, load.pattern, 1, way, load.a, end, load.wa, load.wb,
                                              "Local" if way < 4 else "Global", False, False), f"load on {load.frame}")
    for load in b.point_loads:
        point = _ok(model.PointObj.AddCartesian(*load.point, "", "", "Global"), "a point load")[0]
        _ok(model.PointObj.SetLoadForce(point, load.pattern, list(load.force), False, "Global"), "a point load")
    cut = [s.name for s in b.slabs.values() if s.holes]
    if cut:
        log.problems.append(f"the holes of these slabs are not in ETABS, which has them whole: {', '.join(cut)}")
    apart = [f.name for f in b.frames.values() if not f.joined]
    if apart:
        log.problems.append(f"joined to what crosses them in ETABS, not in OpenSees: {', '.join(apart)}")
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    _cases(model, b, settings, ms, log, path)
    _ok(model.File.Save(str(path)), f"saving {path}")
    return {str(k): str(v) for k, v in enumerate(log.problems)}


def _patterns(model, b, settings, ms, log) -> None:
    lateral = {}
    for name, (_, _, capped) in (settings.seismic_cases if settings.seismic else {}).items():
        lateral[name] = "Seismic" if capped else "Seismic (Drift)"
    for name in (settings.wind_cases if settings.wind else ()):
        lateral[name] = "Wind"
    for name, kind, weight in [*((p.name, p.kind, p.self_weight) for p in b.patterns.values()),
                               *((k, v, 0.0) for k, v in lateral.items())]:
        _ok(model.LoadPatterns.Add(name, ms._pattern_type(kind), weight, True), f"load pattern {name}")
    ms.remove_blank_model_defaults(model)


def _frames(model, b) -> None:
    api = model.FrameObj
    for f in b.frames.values():
        name = _ok(api.AddByCoord(*f.i, *f.j, "", f.section, f.name, "Global"), f.name)[0]
        if name != f.name:
            raise GenerateError(f"{f.name} was named {name!r}: two members in one place?")
        mods = [f.mods.get(k, 1.0) for k in ("A", "V2", "V3", "J", "I22", "I33")] + [1.0, f.mods.get("W", 1.0)]
        _ok(api.SetModifiers(name, mods), f"{name} modifiers")
        if f.angle:
            _ok(api.SetLocalAxes(name, f.angle), f"{name} local axes")
        if f.release_i or f.release_j:
            ends = [[k in r.split() for k in ("P", "V2", "V3", "T", "M2", "M3")] for r in (f.release_i, f.release_j)]
            _ok(api.SetReleases(name, *ends, [0.0] * 6, [0.0] * 6), f"{name} releases")
        _ok(api.SetEndLengthOffset(name, True, 0.0, 0.0, f.rigid_zone), f"{name} end offsets")
        _ok(api.SetInsertionPoint(name, f.cardinal, False, False, [0.0] * 3, [0.0] * 3), f"{name} insertion point")
        _ok(api.SetOutputStations(name, 1 if f.kind == "beam" else 2, 500.0, 3), f"{name} stations")


def _rigid_factors(model, b, ms) -> None:
    """The rigid zone factor. SetEndLengthOffset drops it (0) when the offsets are automatic."""
    key = "Frame Assignments - End Length Offsets"
    tables = model.DatabaseTables
    current = tables.GetTableForEditingArray(key, "", 0, [], 0, [])
    fields = [str(v) for v in ms.as_list(current[1])]
    values = ["" if v is None else str(v) for v in ms.as_list(current[3])]
    width = len(fields)
    rows = [values[k:k + width] for k in range(0, len(values), width)]
    name, factor = fields.index("UniqueName"), fields.index("RigidFact")
    for row in rows:
        row[factor] = f"{b.frames[row[name]].rigid_zone:g}"
    _ok(tables.SetTableForEditingArray(key, 0, fields, len(rows), [v for row in rows for v in row]), "rigid zones")
    applied = tables.ApplyEditedTables(True, 0, 0, 0, 0, "")
    if int(applied[0]) or int(applied[1]):
        raise GenerateError(f"rigid zone factors: {applied[4]}")
    check = model.FrameObj.GetEndLengthOffset(next(iter(b.frames)), False, 0.0, 0.0, 0.0)
    if abs(float(check[3]) - next(iter(b.frames.values())).rigid_zone) > 1e-6:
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


def _cases(model, b, settings, ms, log, path) -> None:
    source = {k: v for k, v in b.mass_source.items() if v}
    _ok(model.PropMaterial.SetMassSource_1(False, False, True, len(source), list(source), list(source.values())),
        "the mass source")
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
