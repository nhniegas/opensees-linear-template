"""Benchmark steel1: a two-level concrete frame with a steel bay. Wide-flange columns and girders, pinned infill beams,
a girder curved in plan, a tube on the roof and a tube cantilever. mm."""
from osd.analysis.run import Settings
from osd.loads.lateral import Seismic, Wind
from osd.model.building import Building


def build(sizes: dict[str, str] | None = None) -> Building:
    sizes = sizes or {}
    b = Building("steel1")
    b.grid("x", A=0, B=7000, C=14000, D=22000)
    b.grid("y", **{"1": 0, "2": 7000})
    b.set_stories(0, [("2F", 4000), ("RD", 3500)])
    b.concrete("C04", 27.6)
    b.steel("A992", 345, 450)
    b.steel("A500", 317, 400)
    b.section("CR_600X600_C04_G60", "C04", 600, 600)
    b.section("G_300X600_C04_G60", "C04", 300, 600)
    b.section("G_400X600_C04_G60", "C04", 400, 600)
    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("LIVE", "Reducible Live")
    b.pattern("LIVEROOF", "Roof Live")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1, "SIDL": 1, "LIVE": 0.5}

    def beam(name, start, end, story, section, **more):
        b.beam(name, start, end, story, sizes.get(name, section), **more)

    for s in ("2F", "RD"):
        for n, x in enumerate("ABCD", 1):
            for y in "12":
                name = f"{s}-C{n}{'AB'[int(y) - 1]}"
                b.column(name, (x, y), s, sizes.get(name, "W14X90_A992" if x == "D" else "CR_600X600_C04_G60"))
        for y in "12":
            beam(f"{s}GX-{y}A", ("A", y), ("B", y), s, "G_300X600_C04_G60")
            beam(f"{s}GX-{y}B", ("B", y), ("C", y), s, "G_300X600_C04_G60")
            beam(f"{s}GX-{y}C", ("C", y), ("D", y), s, "W21X68_A992")
        for n, x in enumerate("ABCD", 1):
            beam(f"{s}GY-{n}", (x, "1"), (x, "2"), s, "W21X48_A992" if x == "D" else "G_400X600_C04_G60")
        for n, x in enumerate((16667, 19333), 1):
            beam(f"{s}BY-{n}", (x, "1"), (x, "2"), s, "W18X50_A992" if s == "2F" else "HSS14X6X1/2_A500", pinned=True)
        loads = {"SIDL": 2.5e-3, "LIVE": 2.4e-3} if s == "2F" else {"SIDL": 2.0e-3, "LIVEROOF": 1.0e-3}
        for n, (x, end) in enumerate(((0, 7000), (7000, 14000), (14000, 16667), (16667, 19333), (19333, 22000)), 1):
            b.slab(f"{s}-S{n}", [(x, 0), (end, 0), (end, 7000), (x, 7000)], s, 125, "C04", loads=loads)

    # a canopy edge of the 2nd floor: a wide flange curved in plan, and a tube standing out from the corner
    b.curved_beam("2FGX-3", ("C", "2"), ("D", "2"), "2F", sizes.get("2FGX-3", "W24X146_A992"), through=(18000, 8000))
    b.line_load("2FGX-3", "SIDL", 2.0)
    beam("2FBX-1", ("D", "1"), (23500, 0), "2F", "HSS10X6X3/8_A500")
    b.line_load("2FBX-1", "SIDL", 3.0)
    b.line_load("2FBX-1", "LIVE", 3.0)

    b.loose_joints = True
    b.rigid_diaphragm("2F", "RD")
    for x in "ABCD":
        for y in "12":
            b.support((x, y), fixed="UX UY UZ RX RY RZ")
    return b


def settings() -> Settings:
    return Settings(seismic=Seismic(ca=0.44, cv=0.768, r=8.5), wind=Wind(speed_mph=150))
