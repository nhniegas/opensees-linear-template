"""Benchmark wall1: a four-storey frame with one planar wall and an L-shaped core."""
from osd.analysis.run import Settings
from osd.loads.lateral import Seismic, Wind
from osd.model.building import Building


def build(sizes=None) -> Building:
    b = Building("wall1")
    b.grid("x", A=0, B=6000, C=12000, D=18000)
    b.grid("y", **{"1": 0, "2": 6000, "3": 12000})
    stories = [("2F", 4000), ("3F", 3500), ("4F", 3500), ("RD", 3500)]
    b.set_stories(0, stories)
    b.concrete("C28", 28.0)
    b.section("C500", "C28", 500, 500)
    b.section("G300X600", "C28", 300, 600)
    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("LIVERED", "Reducible Live")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1, "SIDL": 1, "LIVERED": 0.5}
    walls = {"P1": (("B", "1"), ("C", "1")), "P2": (("A", "2"), ("A", "3")), "P3": (("A", "3"), ("B", "3"))}
    on_wall = {("B", "1"), ("C", "1"), ("A", "2"), ("A", "3"), ("B", "3")}
    for story, _ in stories:
        for x in "ABCD":
            for y in "123":
                if (x, y) not in on_wall:
                    b.column(f"{story}-C{x}{y}", (x, y), story, "C500")
        for y in "123":
            for p, q in ("AB", "BC", "CD"):
                if ((p, y), (q, y)) not in walls.values():
                    b.beam(f"{story}-G{y}{p}", (p, y), (q, y), story, "G300X600")
        for x in "ABCD":
            for p, q in ("12", "23"):
                if ((x, p), (x, q)) not in walls.values():
                    b.beam(f"{story}-G{x}{p}", (x, p), (x, q), story, "G300X600")
        for pier, (p, q) in walls.items():
            b.wall(f"{story}-{pier}", p, q, story, 250, "C28", pier=pier)
        b.slab(f"{story}-S", [("A", "1"), ("D", "1"), ("D", "3"), ("A", "3")], story, 150, "C28",
               loads={"SIDL": 1.5e-3, "LIVERED": 2.4e-3})
    b.rigid_diaphragm(*(s for s, _ in stories))
    for x in "ABCD":
        for y in "123":
            b.support((x, y), fixed="UX UY UZ RX RY RZ" if (x, y) not in on_wall else "UX UY UZ")
    return b


def settings() -> Settings:
    return Settings(seismic=Seismic(ca=0.44, cv=0.768, r=5.5, ct=0.0488), wind=Wind(speed_mph=150))
