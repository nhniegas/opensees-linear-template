"""The building of this job. Replace the example; keep ``build(sizes)``.

Coordinates in mm, forces in N, pressures in N/mm2 (1 kPa = 1e-3). A story name is the level at the
top of its columns. Take every size through ``size(name, default)``: ``osd loop`` proposes sizes and
``osd accept-sizes`` writes them to sizes.yaml, which is what arrives here.
"""
from osd.model.building import Building


def build(sizes: dict[str, str]) -> Building:
    b = Building("Example: two-bay frame")

    def size(name: str, default: str) -> str:
        return sizes.get(name, default)

    b.grid("x", A=0, B=6000, C=12000)
    b.grid("y", **{"1": 0, "2": 6000, "3": 12000})
    b.set_stories(0, [("2F", 4000), ("3F", 3200), ("RD", 3200)])

    # C04 is 4 ksi (27.6 MPa) concrete, G60 is grade 60 (414 MPa): the loop reads sizes from these names
    b.concrete("C04", 27.586206)
    bars = {"fy": 413.68542, "fys": 413.68542}
    b.section("CR_600X600_C04_G60", "C04", 600, 600, **bars)
    b.section("G_300X500_C04_G60", "C04", 300, 500, **bars)
    b.section("B_250X400_C04_G60", "C04", 250, 400, **bars)

    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("LIVERED", "Reducible Live")
    b.pattern("LIVEROOF", "Roof Live")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1.2, "SIDL": 1.2, "LIVERED": 0.5}

    for story, tag in (("2F", "2"), ("3F", "3"), ("RD", "R")):
        for x in "ABC":
            for y in "123":
                name = f"{tag}-C{y}{x}"        # 2-C1A: sdt reads the column line from the end, digits first
                b.column(name, (x, y), story, size(name, "CR_600X600_C04_G60"))
        for y in "123":
            for x1, x2 in ("AB", "BC"):
                name = f"{tag}GX-{y}{x1}"
                b.beam(name, (x1, y), (x2, y), story, size(name, "G_300X500_C04_G60"))
        for x in "ABC":
            for y1, y2 in ("12", "23"):
                name = f"{tag}GY-{x}{y1}"
                b.beam(name, (x, y1), (x, y2), story, size(name, "G_300X500_C04_G60"))
        for n, x in enumerate((3000, 9000), 1):
            for y1, y2 in ("12", "23"):
                name = f"{tag}BY-{n}{y1}"
                b.beam(name, (x, y1), (x, y2), story, size(name, "B_250X400_C04_G60"), pinned=True)
        live = {"LIVEROOF": 1.0e-3} if story == "RD" else {"LIVERED": 2.4e-3}
        b.slab(f"S-{story}", [(0, 0), (12000, 0), (12000, 12000), (0, 12000)], story, 125, "C04",
               loads={"SIDL": 1.5e-3, **live})
    b.rigid_diaphragm("2F", "3F", "RD")
    for x in "ABC":
        for y in "123":
            b.support((x, y))
    return b
