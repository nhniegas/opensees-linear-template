"""Colours and type of every picture: one set, so the views of a report read as one.

The hues and their order were chosen for colour-blind readers; do not add a hue or change the order.
"""
from __future__ import annotations

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
FRAME = "#9a9a9a"                  # the undeformed structure behind a result
SERIES = ["#257de0", "#f47230", "#00b894"]                      # identity: at most three in one picture
KIND = {"column": SERIES[0], "beam": SERIES[1], "wall": SERIES[2], "slab": "#b9b9b9", "brace": "#3d3d3d"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
LINES = BLUES[1:]                  # thin lines: the lightest step would not show on white
ORANGES = ["#fcd9c4", "#f9b590", "#f47230", "#d95a18", "#b1430c", "#863106", "#5a2003"]
AQUAS = ["#bdeee4", "#7fdcc9", "#00b894", "#009a7b", "#007a62", "#005b49", "#003e32"]
GREYS = ["#cfcfcf", "#b0b0b0", "#919191", "#737373", "#575757", "#3d3d3d", "#242424"]        # no fourth hue: see above
RAMP = {"column": BLUES, "beam": ORANGES, "wall": AQUAS, "brace": GREYS}
POSITIVE, NEGATIVE, NEUTRAL = "#257de0", "#ec4647", "#efefef"
CRITICAL = "#dc3c3d"
# demand over capacity: (upper bound, colour, label); a failed check is red whatever its ratio
BANDS = [(0.5, "#b6d5f8", "up to 0.50"), (0.7, "#6aabf1", "0.50 to 0.70"), (0.9, "#2370cd", "0.70 to 0.90"),
         (1.0, "#0e3d7e", "0.90 to 1.00"), (float("inf"), CRITICAL, "over 1.00, or a check fails")]
NOT_DESIGNED = "#d9d9d9"


def shades(ramp: list[str], n: int) -> list[str]:
    """``n`` steps of a ramp, light to dark, as far apart as they go."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex

    if n == 1:
        return [ramp[2]]
    scale = LinearSegmentedColormap.from_list("ramp", ramp)
    return [to_hex(scale(0.08 + 0.92 * k / (n - 1))) for k in range(n)]


def figure(width: float, height: float, title: str = "", subtitle: str = ""):
    """An off-screen matplotlib figure with the house type; ``top`` is where its plots may start."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), dpi=150, facecolor=SURFACE)
    FigureCanvasAgg(fig)
    y = height - 0.14
    if title:
        fig.text(0.2 / width, y / height, title, size=13, weight="bold", color=INK, va="top")
        y -= 0.27
    if subtitle:
        fig.text(0.2 / width, y / height, subtitle, size=9, color=MUTED, va="top", linespacing=1.35)
        y -= 0.19 * (subtitle.count("\n") + 1) + 0.04
    fig.top = y / height
    return fig


def plain(ax, grid: str | None = None) -> None:
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=8.5)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.8)


def key(fig_or_ax, entries, title: str | None = None, **where):
    """A legend from (label, colour, "area" | "line" | "limit") entries."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=c, label=t) if kind == "area" else
               Line2D([], [], color=c, lw=1.5 if kind == "limit" else 2, ls=(0, (4, 2.7)) if kind == "limit" else "-",
                      label=t) for t, c, kind in entries]
    legend = fig_or_ax.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=MUTED, handlelength=1.4,
                              title=title, title_fontsize=8.5, alignment="left", **where)
    legend.get_title().set_color(INK)
    return legend


def save(fig, path):
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    return Path(path)
