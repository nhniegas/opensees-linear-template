"""Benchmark t34: a four-level concrete frame with a skewed roof edge, a rotated column, a round
column, rectangular columns both ways and pinned secondary beams. Coordinates in mm."""
from osd.analysis.run import Settings
from osd.loads.lateral import Seismic, Wind
from osd.model.building import Building

E = 24685.61
W_CONCRETE = 2.3563121e-5


def build(sizes: dict[str, str] | None = None) -> Building:
    sizes = sizes or {}
    b = Building("t34")
    b.grid("x", A=0, B=6000, C=12000, D=18000)
    b.grid("y", **{"3": 0, "2": 5000, "1": 10000})
    b.set_stories(-1000, [("GF", 1000), ("2F", 4500), ("3F", 3500), ("RD", 3500)])
    b.concrete("C04", 27.586206, E=E, weight=W_CONCRETE)
    steel = {"fy": 413.68542, "fys": 413.68542}
    for name, width, depth in (("G_500X500", 500, 500), ("B_300X500", 300, 500), ("FTB_300X500", 300, 500),
                               ("CR_500X500", 500, 500), ("CR_600X600", 600, 600), ("CR_600X800", 600, 800),
                               ("CR_800X600", 800, 600)):
        b.section(name + "_C04_G60", "C04", width, depth, **steel)
    for d in (600, 700):
        b.section(f"C_{d}_C04_G60", "C04", d, d, circular=True, **steel)

    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("EXTERIOR WALLS", "Super Dead")
    b.pattern("LIVERED", "Reducible Live")
    b.pattern("LIVENRED", "Live")
    b.pattern("LIVEROOF", "Roof Live")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1, "EXTERIOR WALLS": 1, "LIVENRED": 1}
    b.pdelta = {"SELFWEIGHT": 1, "SIDL": 1, "EXTERIOR WALLS": 1, "LIVERED": 0.5, "LIVENRED": 1}

    def section(name, default):
        return sizes.get(name, default + "_C04_G60")

    # columns: C{row}{bay letter} - row 3 at y = 0, row 1 at y = 10 m
    for prefix, story in (("GF", "GF"), ("2", "2F"), ("3", "3F"), ("RD", "RD")):
        for x, bay in zip("ABCD", ("", "A", "B", "C")):
            for row in "321":
                if story == "RD" and (x, row) == ("D", "3"):
                    continue
                size = "CR_500X500" if story == "RD" else "CR_600X600"
                if story != "RD":
                    size = {("B", "2"): "CR_600X800", ("C", "2"): "CR_800X600"}.get((x, row), size)
                if (x, row) == ("D", "1"):
                    size = "C_600" if story == "RD" else "C_700"
                name = f"{prefix}-C{row}{bay}"
                turned = {"angle": 30.0} if (x, row) == ("A", "1") and story != "RD" else {}
                b.column(name, (x, row), story, section(name, size), **turned)

    for prefix, story in (("GF", "GF"), ("2", "2F"), ("3", "3F"), ("RD", "RD")):
        girder = "FTB_300X500" if story == "GF" else "G_500X500"
        for row in "123":
            for n, bay in enumerate(("", "A", "B")):
                name = f"{prefix}GX-{row}{bay}"
                end = ("D", "2") if name == "RDGX-3B" else ("ABCD"[n + 1], row)     # the skewed roof edge
                b.beam(name, ("ABCD"[n], row), end, story, section(name, girder))
        for n, x in enumerate("ABCD", 1):
            for suffix, y1, y2 in (("", "3", "2"), ("A", "2", "1")):
                name = f"{prefix}GY-{n}{suffix}"
                if story == "RD" and n == 4:
                    if suffix == "":
                        continue
                    name = "RDGY-4"
                b.beam(name, (x, y1), (x, y2), story, section(name, girder))
        if story == "GF":
            continue
        for n, x in enumerate((2000, 4000, 8000, 10000, 14000, 16000), 1):
            for suffix, y1, y2 in (("", 0, 5000), ("A", 5000, 10000)):
                name, more = f"{prefix}BY-{n}{suffix}", {"pinned": True}
                if story == "RD" and x == 14000:
                    if suffix:
                        more = {"release_j": "M2 M3"}
                    else:
                        y1, more = 5000 / 3, {"release_i": "T M2 M3"}      # continuous over the girder
                if story == "RD" and x == 16000:
                    if suffix:
                        continue
                    y1, y2 = 10000 / 3, 10000
                b.beam(name, (x, y1), (x, y2), story, section(name, "B_300X500"), **more)

    loads = {"SIDL": 1.5e-3, "LIVERED": 2.4e-3}
    whole = [(0, 0), (18000, 0), (18000, 10000), (0, 10000)]
    b.slab("F-2F", whole, "2F", 125, "C04", loads=loads)
    b.slab("F-3F", whole, "3F", 125, "C04", loads=loads)
    b.slab("F-RD", [(0, 0), (12000, 0), (18000, 5000), (18000, 10000), (0, 10000)], "RD", 125, "C04", loads=loads)
    b.rigid_diaphragm("2F", "3F", "RD")
    for x in "ABCD":
        for row in "321":
            b.support((x, row), fixed="UX UY UZ")
    return b


def settings() -> Settings:
    return Settings(seismic=Seismic(ca=0.44, cv=0.768, r=8.5, bottom="GF", top="RD"),
                    wind=Wind(speed_mph=150, exposure="B", bottom="GF", top="RD"), wind_cases=("WX", "WY"))
