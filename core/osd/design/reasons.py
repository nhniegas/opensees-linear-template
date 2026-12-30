"""The reasons of a joint, worded so that the report and the sheets can list the same fault of many joints once."""
from __future__ import annotations

import re


def joint_columns(text: str, names, place) -> str:
    """sdt names the column whose size counts at a joint: ``joint shear above its strength with the size of column RD-C1``.
    A list that says where the joint is needs only the place of that column.

    ``names``: the columns that can be named. ``place``: from a name to "above", "below", or "" for the column of the list."""
    any_name = "|".join(re.escape(n) for n in sorted(map(str, names), key=len, reverse=True))

    def said(m):
        where = place(m[2])
        if where:
            return f"{m[1]} the column {where}"
        return " than the column" if m[1] == " than" else ""

    return re.sub(rf"( with the size of| of| than) column ({any_name})(?![\w-])", said, text)
