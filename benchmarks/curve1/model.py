"""Benchmark curve1: a two-level frame with a round lobby edge. A girder curved in plan between two columns,
a secondary beam that lands on it, a slab that follows it, a curved cantilever and an arch on the roof. mm."""
from osd.analysis.run import Settings
from osd.loads.lateral import Seismic, Wind
from osd.model.building import Building


def build(sizes: dict[str, str] | None = None) -> Building:
    sizes = sizes or {}
    b = Building("curve1")
    b.grid("x", A=0, B=6000, C=12000)
    b.grid("y", **{"1": 0, "2": 6000})
    b.set_stories(0, [("2F", 4000), ("RD", 3500)])
    b.concrete("C04", 27.6)
    for name, width, depth in (("CR_600X600", 600, 600), ("G_400X600", 400, 600), ("G_500X700", 500, 700),
                               ("B_300X500", 300, 500)):
        b.section(name + "_C04_G60", "C04", width, depth)
    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("LIVE", "Reducible Live")
    b.pattern("LIVEROOF", "Roof Live")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1, "SIDL": 1, "LIVE": 0.5}

    def section(name, default):
        return sizes.get(name, default + "_C04_G60")

    for story, prefix in (("2F", "2F"), ("RD", "RD")):
        for n, x in enumerate("ABC", 1):
            for y in "12":
                b.column(f"{prefix}-C{n}{'AB'[int(y) - 1]}", (x, y), story, section(f"{prefix}-C{n}{'AB'[int(y) - 1]}", "CR_600X600"))
        for y in "12":
            for n, x in enumerate("AB"):
                name = f"{prefix}GX-{y}{'AB'[n]}"
                b.beam(name, (x, y), ("ABC"[n + 1], y), story, section(name, "G_400X600"))
        for n, x in enumerate("ABC", 1):
            name = f"{prefix}GY-{n}"
            b.beam(name, (x, "1"), (x, "2"), story, section(name, "G_400X600"))
        loads = {"SIDL": 2.5e-3, "LIVE": 2.4e-3} if story == "2F" else {"SIDL": 2.0e-3, "LIVEROOF": 1.0e-3}
        for n, (x, x2) in enumerate(("AB", "BC"), 1):
            b.slab(f"{prefix}-S{n}", [(x, "1"), (x2, "1"), (x2, "2"), (x, "2")], story, 125, "C04", loads=loads)

    # the round edge of the 2nd floor: from B2 to C2, 2.5 m out, with a beam to its middle
    b.curved_beam("2FGX-3", ("B", "2"), ("C", "2"), "2F", section("2FGX-3", "G_500X700"), through=(9000, 8500), joints=[0.5])
    b.beam("2FBY-1", (9000, "2"), b.on_curve("2FGX-3", 0.5), "2F", section("2FBY-1", "B_300X500"), pinned=True)
    b.slab("2F-S3", [(9000, 6000), (6000, 6000), *b.along("2FGX-3", 0.0, 0.5)[1:]], "2F", 125, "C04",
           loads={"SIDL": 2.5e-3, "LIVE": 2.4e-3})
    b.slab("2F-S4", [(9000, 6000), *b.along("2FGX-3", 0.5, 1.0)], "2F", 125, "C04", loads={"SIDL": 2.5e-3, "LIVE": 2.4e-3})
    b.line_load("2FGX-3", "SIDL", 6.0)

    # a curved cantilever at A1 and an arch over the roof
    b.curved_beam("2FBX-9", ("A", "1"), (-1500, -1500), "2F", section("2FBX-9", "B_300X500"), radius=1500, side="right")
    b.line_load("2FBX-9", "SIDL", 3.0)
    b.curved_beam("RDBX-9", ("A", "1"), ("B", "1"), "RD", section("RDBX-9", "B_300X500"), rise=1500)
    b.line_load("RDBX-9", "LIVEROOF", 2.0)

    b.loose_joints = True                    # the free beam ends outside the slab are not on the diaphragm, as in ETABS
    b.rigid_diaphragm("2F", "RD")
    for x in "ABC":
        for y in "12":
            b.support((x, y), fixed="UX UY UZ RX RY RZ")
    return b


def settings() -> Settings:
    return Settings(seismic=Seismic(ca=0.44, cv=0.768, r=8.5), wind=Wind(speed_mph=150))
