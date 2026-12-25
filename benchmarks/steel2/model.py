"""Benchmark steel2: a four-level steel building. Special moment frames along X on grids 1 and 3, braced bays along Y on
grids A and D: an inverted V under a V (a two-story X), a crossed pair, and a single diagonal. Gravity beams are pinned. mm."""
from osd.analysis.run import Settings
from osd.loads.lateral import Seismic, Wind
from osd.model.building import Building

LEVELS = ("2F", "3F", "4F", "RD")


def build(sizes: dict[str, str] | None = None) -> Building:
    sizes = sizes or {}
    b = Building("steel2")
    b.grid("x", A=0, B=8000, C=16000, D=24000)
    b.grid("y", **{"1": 0, "2": 7000, "3": 14000})
    b.set_stories(0, [("2F", 4200), ("3F", 3600), ("4F", 3600), ("RD", 3600)])
    b.concrete("C04", 27.6)
    b.steel("A992", 345, 450)
    b.steel("A500", 317, 400)
    b.pattern("SELFWEIGHT", "Dead", 1.0)
    b.pattern("SIDL", "Super Dead")
    b.pattern("LIVE", "Reducible Live")
    b.pattern("LIVEROOF", "Roof Live")
    b.mass_source = {"SELFWEIGHT": 1, "SIDL": 1}
    b.pdelta = {"SELFWEIGHT": 1.2, "SIDL": 1.2, "LIVE": 0.5}

    def size(name, section):
        return sizes.get(name, section)

    for k, s in enumerate(LEVELS):
        for m, x in enumerate("ABCD"):
            for y in "123":
                name = f"{s}-C{m + 1}{'ABC'[int(y) - 1]}"
                outside = y in "13"
                b.column(name, (x, y), s, size(name, "W14X211_A992" if outside and k < 2 else "W14X145_A992" if outside else "W14X90_A992"),
                         angle=0.0 if outside else 90.0)
        for y in "123":
            for m, (p, q) in enumerate(zip("ABC", "BCD")):
                name = f"{s}GX-{y}{p}"
                b.beam(name, (p, y), (q, y), s, size(name, "W21X73_A992" if y in "13" else "W18X50_A992"), pinned=y == "2")
        for m, x in enumerate("ABCD"):
            for y, z in (("1", "2"), ("2", "3")):
                name = f"{s}GY-{x}{y}"
                b.beam(name, (x, y), (x, z), s, size(name, "W24X146_A992" if x in "AD" else "W18X50_A992"), pinned=True)
        for m in range(3):
            for y, z in ((0, 7000), (7000, 14000)):
                name = f"{s}BX-{'ABC'[m]}{1 if y == 0 else 2}"           # onto the middle of the girders along Y
                b.beam(name, (8000 * m, y + 3500), (8000 * (m + 1), y + 3500), s, size(name, "W16X36_A992"), pinned=True)
        loads = {"SIDL": 2.0e-3, "LIVEROOF": 1.0e-3} if s == "RD" else {"SIDL": 2.5e-3, "LIVE": 2.4e-3}
        for m in range(3):
            for n in range(4):
                x, y = 8000 * m, 3500 * n
                b.slab(f"{s}-S{m + 1}{n + 1}", [(x, y), (x + 8000, y), (x + 8000, y + 3500), (x, y + 3500)], s, 110, "C04", loads=loads)

    def brace(name, low, high, story, section):
        b.brace(name, low, high, story, size(name, section))

    for x in "AD":
        lo, mid, hi = (x, "1"), (x, 3500), (x, "2")
        brace(f"2F-BR{x}1", lo, mid, "2F", "HSS8X8X5/8_A500")
        brace(f"2F-BR{x}2", hi, mid, "2F", "HSS8X8X5/8_A500")
        brace(f"3F-BR{x}1", mid, lo, "3F", "HSS7X7X5/8_A500")
        brace(f"3F-BR{x}2", mid, hi, "3F", "HSS7X7X5/8_A500")
        brace(f"4F-BR{x}1", lo, hi, "4F", "HSS6X6X1/2_A500")
        brace(f"4F-BR{x}2", hi, lo, "4F", "HSS6X6X1/2_A500")
        brace(f"RD-BR{x}1", *((lo, hi) if x == "A" else (hi, lo)), "RD", "HSS6X6X1/2_A500")
    b.rigid_diaphragm(*LEVELS)
    for x in "ABCD":
        for y in "123":
            b.support((x, y), fixed="UX UY UZ RX RY RZ" if y in "13" else "UX UY UZ RZ")
    return b


def settings() -> Settings:
    return Settings(seismic=Seismic(ca=0.44, cv=0.768, r=6.0), wind=Wind(speed_mph=150))
