"""``review.html``: the page, its script and its data in one file. Nothing is loaded from anywhere."""
from __future__ import annotations

import base64
import datetime as dt
import html
import json
import re
import zlib
from pathlib import Path

import numpy as np

from osd import paths
from osd.review.data import payload

HERE = Path(__file__).resolve().parent
KINDS = {"<f4": "f4", "<u4": "u4", "<i2": "i2"}


def _packed(data: bytes) -> str:
    return base64.b64encode(zlib.compress(data, 6)).decode("ascii")


def _no_number(value):
    raise TypeError(f"{type(value).__name__} in the review data")


def write_review(path, analysis, design=None, options=None, irregularity=None, drift=None, title: str = "", holds=(),
                 marks=(), notes=(), log=lambda text: None, inner_ties: str = "hoops") -> Path:
    """Write the page. ``marks``: the engineer's marks of an earlier review (``osd.review.marks``). ``inner_ties``: as in drawings.yaml."""
    made = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    path = write_page(path, *payload(analysis, design, options, irregularity, drift, title, holds, marks, notes, paths.VERSION, made, inner_ties))
    log(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, opens by itself in a browser")
    return path


def write_page(path, data: dict, blobs: dict) -> Path:
    """The page of what ``payload`` gives."""
    parts = []
    for name, array in blobs.items():
        a = np.ascontiguousarray(array)
        parts.append(f'<script type="text/plain" id="b-{name}" data-type="{KINDS[a.dtype.str]}">{_packed(a.tobytes())}</script>')
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_no_number)
    parts.append(f'<script type="text/plain" id="b-json">{_packed(text.encode("utf-8"))}</script>')
    fill = {"title": html.escape(data["title"] or "Model"), "style": (HERE / "page.css").read_text("utf-8"), "data": "\n".join(parts),
            "script": (HERE / "calc.js").read_text("utf-8") + "\n" + (HERE / "page.js").read_text("utf-8")}
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m[1]], (HERE / "page.html").read_text("utf-8"))      # in one pass: a title may hold braces
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, "utf-8", newline="\n")
    return path
