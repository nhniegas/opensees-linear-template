"""Benchmark truss1: a hall with trusses on concrete columns. Warren trusses of double angles under the slab of the 2nd floor, a pitched
Pratt roof with purlins, single-angle webs and channel posts in its outer trusses, bracing in its plane, and no rigid floor there. mm."""
from osd.analysis.run import Settings
from osd.loads.lateral import Seismic
from osd.model.building import Building

BAY, SPAN = 6000.0, 15000.0


def build(sizes: dict[str, str] | None = None) -> Building:
    sizes = sizes or {}
    b = Building("truss1")
    b.grid("x", A=0, B=SPAN)
    b.grid("y", **{"1": 0, "2": BAY, "3": 2 * BAY})
    b.set_stories(0, [("2F", 4500), ("RD", 4500)])
    b.concrete("C04", 27.6)
    b.steel("A36", 248, 400)
    b.steel("A992", 345, 450)
    b.section("CR_500X500_C04_G60", "C04", 500, 500)
    b.section("G_300X500_C04_G60", "C04", 300, 500)
    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("LIVE", "Reducible Live")
    b.pattern("LIVEROOF", "Roof Live")
    b.pattern("WUP", "Wind")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1, "SIDL": 1, "LIVE": 0.5}

    def size(name: str, default: str) -> str:
        return sizes.get(name, default)

    for s in ("2F", "RD"):
        for n, x in enumerate("AB", 1):
            for k, y in enumerate("123"):
                name = f"{s}-C{n}{'ABC'[k]}"
                b.column(name, (x, y), s, size(name, "CR_500X500_C04_G60"))
            for y1, y2 in ("12", "23"):
                name = f"{s}GY-{n}{y1}"
                b.beam(name, (x, y1), (x, y2), s, size(name, "G_300X500_C04_G60"))

    # the floor: trusses on their top chords at 3 m, those between the columns on the girders
    for n in range(5):
        b.truss(f"FT{n + 1}", (0, 3000.0 * n), (SPAN, 3000.0 * n), "2F", "2L_100X100X10X10_A36", "2L_100X100X10X10_A36", "2L_75X75X6X10_A36",
                depth=1000, panels=10, kind="warren", bearing="top", size=size)
    for k in range(4):
        b.slab(f"2F-S{k + 1}", [(0, 3000 * k), (SPAN, 3000 * k), (SPAN, 3000 * k + 3000), (0, 3000 * k + 3000)], "2F", 100, "C04", one_way=True,
               span_angle=90.0, loads={"SIDL": 1.5e-3, "LIVE": 2.4e-3})
    for x in (3000, 7500, 12000):                        # bridging of the bottom chords
        for k in range(4):
            b.beam(f"2FBR-{x}{k}", (x, 3000 * k), (x, 3000 * k + 3000), "2F", size(f"2FBR-{x}{k}", "HSS3X3X1/4_A36"), pinned=True, elevation=3500)

    # the roof
    for n, y in enumerate("123", 1):
        outer = y != "2"
        b.truss(f"RT{n}", ("A", y), ("B", y), "RD", "2L_100X75X8X10_A36", "2L_90X90X8X10_A36", "L_90X90X8_A36" if outer else "2L_65X65X6X10_A36",
                depth=800, panels=8, rise=1500, post="CH_100X50X5X7.5_A36" if outer else "", size=size)
        wide = BAY / 2 if outer else BAY
        b.truss_load(f"RT{n}", "SIDL", 0.4e-3 * wide)
        b.truss_load(f"RT{n}", "LIVEROOF", 0.8e-3 * wide)
        b.truss_load(f"RT{n}", "WUP", -1.2e-3 * wide)
    for k in range(9):
        x, _, z = b.truss_joint("RT1", k)
        for q, (y1, y2) in enumerate(("12", "23"), 1):
            name = f"RDP-{k}{q}"
            b.beam(name, (x, y1), (x, y2), "RD", size(name, "W6X15_A992"), pinned=True, elevation=z)
    for k in (2, 4, 6):
        x, _, z = b.truss_joint("RT1", k, "bottom")
        for q, (y1, y2) in enumerate(("12", "23"), 1):
            name = f"RDS-{k}{q}"
            b.beam(name, (x, y1), (x, y2), "RD", size(name, "HSS3X3X1/4_A36"), pinned=True, elevation=z)
    # without bracing in the plane of the roof its top chords buckle sideways together, all three, at 0.95 of the dead load
    for q in (1, 2):
        for k, (first, last) in enumerate(((0, 2), (4, 2), (4, 6), (8, 6))):
            (x1, y1, z1), (x2, y2, z2) = b.truss_joint(f"RT{q}", first), b.truss_joint(f"RT{q + 1}", last)
            low, high = ((x1, y1, z1), (x2, y2, z2)) if z1 < z2 else ((x2, y2, z2), (x1, y1, z1))
            name = f"RDX-{q}{k + 1}"
            b.brace(name, low[:2], high[:2], "RD", size(name, "HSS2-1/2X2-1/2X1/4_A36"), bottom=low[2], top=high[2])

    b.rigid_diaphragm("2F")
    for x in "AB":
        for y in "123":
            b.support((x, y), fixed="UX UY UZ RX RY RZ")
    return b


def settings() -> Settings:
    return Settings(seismic=Seismic(ca=0.44, cv=0.768, r=8.5))
