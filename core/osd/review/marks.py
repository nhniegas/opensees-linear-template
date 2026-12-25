"""The marks the engineer makes in the review page: ``job/review_marks.json``.

The page cannot write into the job by itself: its Save button makes the file, the engineer puts it in
``job/``, and the next ``osd review`` shows the marks again. A mark never changes the model or the design.
"""
from __future__ import annotations

import json
from pathlib import Path

FILE = "review_marks.json"
STATUS = {"checked": "Checked", "revise": "For revision", "question": "Question"}


def read_marks(path) -> list[dict]:
    """[{member, status, note, date, section, ratio}], or [] when there is no file."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text("utf-8-sig"))
        marks = data["marks"]
        out = [{"member": str(m["member"]), "status": str(m["status"]), "note": str(m.get("note") or ""), "date": str(m.get("date") or ""),
                "section": str(m.get("section") or ""), "ratio": m.get("ratio")} for m in marks]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{path} is not a file of review marks: {error}") from error
    wrong = sorted({m["status"] for m in out} - set(STATUS))
    if wrong:
        raise ValueError(f"{path}: unknown status {', '.join(wrong)}. Known: {', '.join(STATUS)}")
    return out


def marks_text(marks: list[dict]) -> str:
    """The marks as a list, what is to be revised first."""
    order = ["revise", "question", "checked"]
    lines = []
    for m in sorted(marks, key=lambda m: (order.index(m["status"]), m["member"])):
        lines.append(f"{STATUS[m['status']]:<13} {m['member']:<14} {m['section']}" + (f"  ratio {m['ratio']}" if m["ratio"] is not None else "")
                     + (f"  - {m['note']}" if m["note"] else "") + (f"  ({m['date']})" if m["date"] else ""))
    return "\n".join(lines) or "No marks"
