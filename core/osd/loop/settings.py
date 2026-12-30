"""``loop.yaml`` as the ``LoopSettings`` of the sdt design loop."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from osd import paths  # noqa: F401 - puts the sdt copy on the path
from osd.design.members import DesignOptions
from osd.results.drift import DriftOptions
from osd.steel import shapes

TEMPLATE = Path(__file__).with_name("loop.yaml")
DEFAULT_YAML = TEMPLATE.read_text("utf-8")
LIMITS = ("increment", "beam_max_width", "beam_max_depth", "column_max", "column_max_ratio", "beam_min_ratio")
PLAIN = ("downsize_ratio", "share_line_sizes", "span_similarity", "line_max_bend", "line_demand_share", "max_rounds",
         "max_inner", "max_inner_columns", "resize_for_drift", "design_walls", "wall_max_thickness")
WHOLE = ("max_rounds", "max_inner", "max_inner_columns", "irregularity_rounds", "increment", "beam_max_width",
         "beam_max_depth", "column_max")
WALL_VALUES = ("fc", "fy", "bar_v", "bar_h", "cover", "module")
FAMILIES = {"G": ("width", "depth"), "B": ("width", "depth"), "FTB": ("width", "depth"), "CR": ("size",),
            "C": ("diameter",)}


@dataclass
class LoopOptions:
    """The values of ``loop.yaml``; those left out keep the defaults of the template."""

    values: dict = field(default_factory=dict)

    @property
    def irregularity_rounds(self) -> int:
        return int(self.values["irregularity_rounds"])

    @property
    def system(self) -> str:
        return str(self.values["redundancy_system"])


def read_options(source=None) -> LoopOptions:
    """From a dict, a ``loop.yaml`` path, or nothing (the defaults). Unknown keys are refused."""
    given = source if isinstance(source, dict) else (
        yaml.safe_load(Path(source).read_text("utf-8")) or {} if source else {})
    values = yaml.safe_load(DEFAULT_YAML)
    unknown = sorted(set(given) - set(values)) + [f"{part}.{k}" for part in ("walls", "steel") for k in (given.get(part) or {})
                                                  if k not in values[part]]
    if unknown:
        raise ValueError("loop.yaml: unknown keys " + ", ".join(unknown))
    for key, value in given.items():
        if key in ("walls", "steel"):
            values[key].update({k: v for k, v in (value or {}).items() if v is not None})
        elif value is not None:
            values[key] = value            # ranges are taken as a whole: a family left out has none
    for family, spans in values["ranges"].items():
        if family not in FAMILIES or set(spans) != set(FAMILIES[family]):
            raise ValueError(f"loop.yaml: ranges.{family} needs {' and '.join(FAMILIES.get(family, ('a known family',)))}")
        for name, span in spans.items():
            if len(span) != 3 or span[2] <= 0 or span[1] < span[0]:
                raise ValueError(f"loop.yaml: ranges.{family}.{name} must be [from, to, step]")
    for key in WHOLE:
        if int(values[key]) != values[key] or values[key] < (0 if key == "irregularity_rounds" else 1):
            raise ValueError(f"loop.yaml: {key} must be a whole number")
    if values["column_max_ratio"] < 1 or not 0.3 <= values["beam_min_ratio"] <= 1:
        raise ValueError("loop.yaml: column_max_ratio is at least 1; beam_min_ratio is 0.3 (NSCP 418.6.2.1) to 1")
    if values["walls"]["decides"] not in ("displacement", "stress"):
        raise ValueError("loop.yaml: walls.decides is displacement or stress")
    for kind in ("columns", "girders", "beams", "braces", "chords", "webs"):
        for name in values["steel"][kind]:
            try:
                shapes.shape(str(name))
            except (KeyError, ValueError) as error:
                raise ValueError(f"loop.yaml: steel.{kind}: {name}: {error}") from error
    return LoopOptions(values)


def loop_settings(options: LoopOptions, design: DesignOptions, drift: DriftOptions, combos: list[str]):
    """sdt's ``LoopSettings``: the sizes from ``loop.yaml``, the design rules from ``design.yaml``."""
    from etabs_api.workflows.analysis_forces import ForceOptions
    from etabs_api.workflows.design_loop import LoopSettings
    from etabs_api.workflows.sections import Limits

    v = options.values
    walls = v["walls"]
    return LoopSettings(
        combos=list(combos), force_options=ForceOptions(reduce_live=design.reduce_live,
                                                        pattern_factor=design.pattern_factor),
        gravity_combo=design.gravity_combo, smrf=design.smrf, beam_bars=dict(design.beam_bars),
        column_bars=dict(design.column_bars), continuous_bars=design.continuous_bars,
        bottom_cover=design.bottom_cover, long_limit=design.long_limit, carrier_depth=design.carrier_depth,
        compatibility_torsion=design.compatibility_torsion, office_bar_spacing=design.office_bar_spacing,
        check_top_level=design.check_top_level, check_foundation_level=design.check_foundation_level, base_moment=design.base_moment,
        beam_earth_cover_stories=tuple(design.earth_cover_stories), exempt_short_spans=design.exempt_short_spans,
        girder_continuity=design.girder_continuity, deflection_flanges=design.deflection_flanges,
        deflection_stages=design.stages(),
        limits=Limits(**{k: v[k] for k in LIMITS}), ranges=v["ranges"], drift_options=drift,
        wall_values={**{k: float(walls[k]) for k in WALL_VALUES}, "decides": walls["decides"]},
        **{k: v[k] for k in PLAIN})
