"""Word paragraphs, tables, captions and figures in the company's report format.

With a template its styles, header, footer and logo are used and its body is replaced. Without
one a plain style of the same layout is set up, so nothing of a company has to be in the repository.
In text ``**bold**`` is bold and ``[[...]]`` is red: project data still to confirm.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

RED, GREY, GREEN = "FF0000", "595959", "1E7A34"
WIDTH = 9638                                   # twips between the margins, as in the template
MARK = re.compile(r"(\*\*.+?\*\*|\[\[.+?\]\])", re.DOTALL)


def element(tag: str, **attributes):
    e = OxmlElement(tag)
    for name, value in attributes.items():
        e.set(qn("w:" + name), str(value))
    return e


def plain(text: str) -> str:
    return str(text).replace("**", "").replace("[[", "").replace("]]", "")


class Report:
    def __init__(self, template: Path | None = None):
        self.templated = template is not None
        self.doc = Document(str(template)) if template else Document()
        self.count = {"Table": 0, "Figure": 0}
        self.headings: list[tuple[int, str]] = []
        self.toc = None
        self.logo = self.cover_end = self.bullet_number = None
        if template:
            self._empty()
        else:
            self._plain_styles()

    # ---- set-up ----
    def _empty(self) -> None:
        """Take the template's text out; keep its logo, its bullets and the end of the cover section."""
        body = self.doc.element.body
        for p in body.iterchildren(qn("w:p")):
            inner = p.find(qn("w:pPr"))
            if self.logo is None and p.find(".//" + qn("w:drawing")) is not None:
                self.logo = copy.deepcopy(p)
            if inner is not None and inner.find(qn("w:sectPr")) is not None and self.cover_end is None:
                self.cover_end = copy.deepcopy(inner.find(qn("w:sectPr")))
            if inner is not None and inner.find(qn("w:numPr")) is not None and self.bullet_number is None:
                self.bullet_number = copy.deepcopy(inner)
        for child in list(body):
            if child.tag != qn("w:sectPr"):
                body.remove(child)

    def _plain_styles(self) -> None:
        s = self.doc.styles
        s["Normal"].font.name, s["Normal"].font.size = "Calibri", Pt(10)
        s["Normal"].paragraph_format.space_after = Pt(6)
        for name, size, before, after in (("Heading 1", 15, 0, 11), ("Heading 2", 11, 13, 5), ("Heading 3", 10, 9, 4)):
            style = s[name]
            style.font.name, style.font.size, style.font.bold = "Calibri", Pt(size), True
            style.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
            style.element.rPr.rFonts.attrib.clear()
            style.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
            style.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
            style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(before), Pt(after)
            style.paragraph_format.keep_with_next = True
        for section in self.doc.sections:
            section.page_width, section.page_height = Mm(210), Mm(297)
            section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Mm(20)

    def header(self, title: str, number: str, revision: str, footer: str) -> None:
        """The template's header with this report's names, or a plain one."""
        if self.templated:
            for section in self.doc.sections:
                for p in section.header.paragraphs:
                    self._fill(p, title, number, revision)
            return
        section = self.doc.sections[-1]
        section.header.is_linked_to_previous = section.footer.is_linked_to_previous = False
        for p, text, edge in ((section.header.paragraphs[0], f"{title}\tStructural Calculation Report  ·  {number} {revision}", "bottom"),
                              (section.footer.paragraphs[0], f"{footer}\tPage ", "top")):
            p.style = self.doc.styles["Normal"]
            box = element("w:pBdr")
            box.append(element("w:" + edge, val="single", sz=4, space=4, color="000000"))
            p._p.get_or_add_pPr().append(box)
            tabs = element("w:tabs")
            tabs.append(element("w:tab", val="right", pos=WIDTH))
            p._p.get_or_add_pPr().append(tabs)
            self._runs(p, text, size=7.5, colour=GREY)
        self._field(p, "PAGE", "1", size=7.5, colour=GREY)
        self._runs(p, " of ", size=7.5, colour=GREY)
        self._field(p, "NUMPAGES", "1", size=7.5, colour=GREY)

    @staticmethod
    def _fill(p, title: str, number: str, revision: str) -> None:
        """The red words of the template's header, in their order: project, document number, revision."""
        red = [r for r in p.runs if r.font.color is not None and r.font.color.rgb == RGBColor.from_string(RED)
               and r.text.strip()]
        for run in red:
            if "XXXX" in run.text:
                run.text = number if "R0" not in run.text else f"{number} {revision}"
            elif re.fullmatch(r"\s*R\d+\s*", run.text):
                run.text = run.text.replace(run.text.strip(), revision)
            else:
                run.text = title
            run.font.color.rgb = RGBColor.from_string(GREY)

    # ---- text ----
    def _runs(self, p, text: str, size: float | None = None, colour: str | None = None, bold: bool = False):
        for part in MARK.split(str(text)):
            if not part:
                continue
            red, strong = part.startswith("[["), part.startswith("**")
            run = p.add_run(part[2:-2] if red or strong else part)
            if red or colour:
                run.font.color.rgb = RGBColor.from_string(RED if red else colour)
            if strong or bold:
                run.bold = True
            if size:
                run.font.size = Pt(size)
        return p

    def _field(self, p, code: str, shown: str, **look) -> None:
        for kind in ("begin", None, "separate", "text", "end"):
            if kind == "text":
                self._runs(p, shown, **look)
                continue
            run = self._runs(p, " ", **look).runs[-1]
            run.text = ""
            if kind:
                run._r.append(element("w:fldChar", fldCharType=kind))
            else:
                e = element("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = f" {code} "
                run._r.append(e)

    def text(self, text: str, size: float | None = None, colour: str | None = None, bold: bool = False,
             before: float = 0, after: float = 6, keep: bool = False):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        p.paragraph_format.keep_with_next = keep
        return self._runs(p, text, size, colour, bold)

    def bullet(self, text: str, where=None):
        p = (where or self.doc).add_paragraph()
        if self.bullet_number is not None:
            old = p._p.pPr
            if old is not None:
                p._p.remove(old)
            p._p.insert(0, copy.deepcopy(self.bullet_number))
        else:
            p.style = self.doc.styles["List Bullet"]
            p.paragraph_format.space_after = Pt(3)
        return self._runs(p, text)

    def heading(self, level: int, text: str, new_page: bool = False) -> None:
        p = self.doc.add_paragraph(style=self.doc.styles[f"Heading {level}"])
        p.paragraph_format.page_break_before = new_page
        p.paragraph_format.keep_with_next = True
        p.add_run(text)
        self.headings.append((level, text))

    def page_break(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def end_cover(self) -> None:
        """The cover has no header: its own section."""
        if self.cover_end is not None:
            p = self.doc.add_paragraph()
            p._p.get_or_add_pPr().append(self.cover_end)
        elif not self.templated:
            from docx.enum.section import WD_SECTION

            self.doc.add_section(WD_SECTION.NEW_PAGE)

    def contents(self) -> None:
        """The place of the table of contents; ``finish`` fills it."""
        self.toc = self.doc.add_paragraph()

    def finish(self) -> None:
        if self.toc is None:
            return
        shown = [(level, text) for level, text in self.headings if level < 3 and text != "Contents"]
        names = {s.name for s in self.doc.styles}
        last, first = self.toc._p, True
        for level, text in shown:
            p = self.toc if first else copy.deepcopy(self.toc._p)
            if first:
                run = p.add_run()
                run._r.append(element("w:fldChar", fldCharType="begin"))
                code = p.add_run()
                e = element("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = r' TOC \o "1-2" \h \z \u '
                code._r.append(e)
                p.add_run()._r.append(element("w:fldChar", fldCharType="separate"))
                entry = p
            else:
                from docx.text.paragraph import Paragraph

                for child in list(p):
                    p.remove(child)
                last.addnext(p)
                last, entry = p, Paragraph(p, self.toc._parent)
            if f"toc {level}" in names:
                entry.style = self.doc.styles[f"toc {level}"]
            else:
                entry.paragraph_format.left_indent = Mm(6 * (level - 1))
                entry.paragraph_format.space_after = Pt(2)
            entry.add_run(text)
            first = False
        end = Report._last_paragraph(last, self.toc._parent)
        end.add_run()._r.append(element("w:fldChar", fldCharType="end"))

    @staticmethod
    def _last_paragraph(p, parent):
        from docx.text.paragraph import Paragraph

        return Paragraph(p, parent)

    # ---- tables and figures ----
    def caption(self, kind: str, text: str) -> None:
        self.count[kind] += 1
        table = kind == "Table"
        p = self.doc.add_paragraph()
        f = p.paragraph_format
        f.space_before, f.space_after, f.keep_with_next = Pt(8 if table else 2), Pt(3 if table else 10), table
        colour = None if table else GREY
        self._runs(p, f"{kind} ", 8.5, colour, True)
        self._field(p, rf"SEQ {kind} \* ARABIC", str(self.count[kind]), size=8.5, colour=colour, bold=True)
        self._runs(p, "  " + text, 8.5, colour, table)

    def table(self, header: list | None, rows: list[list], widths: list[float], caption: str = "", right: tuple = (),
              note: str = "", most: int = 45, first_bold: bool = False, header_rule: bool = True):
        """``widths``: shares of the page width. Cells that start with PASS, OK or FAIL are coloured."""
        if caption:
            self.caption("Table", caption)
        left_out = max(len(rows) - most, 0)
        rows = rows[:most]
        total = sum(widths)
        twips = [int(WIDTH * w / total) for w in widths]
        t = self.doc.add_table(rows=0, cols=len(widths))
        t.autofit = False
        properties = t._tbl.tblPr
        for old in properties.findall(qn("w:tblW")) + properties.findall(qn("w:tblLayout")):
            properties.remove(old)
        properties.append(element("w:tblW", w=sum(twips), type="dxa"))
        properties.append(element("w:tblLayout", type="fixed"))
        for col, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), twips):
            col.set(qn("w:w"), str(w))
        lines = ([header] if header else []) + rows
        for k, values in enumerate(lines):
            is_head = bool(header) and k == 0
            row = t.add_row()
            marks = row._tr.get_or_add_trPr()
            marks.append(element("w:cantSplit"))
            if is_head:
                marks.append(element("w:tblHeader"))
            for c, (cell, value) in enumerate(zip(row.cells, values)):
                self._cell(cell, value, twips[c], top=k == 0, head=is_head and header_rule, last=k == len(lines) - 1, header=is_head,
                           right=c in right, bold=is_head or (first_bold and c == 0))
                if k < min(3, len(lines) - 1):                 # the caption, the head and the first rows stay together
                    cell.paragraphs[0].paragraph_format.keep_with_next = True
        words = " ".join(x for x in (note, f"{left_out} more rows are in the results workbook." if left_out else "") if x)
        self.text(words, 8, GREY, before=3, after=8) if words else self.text("", 4, after=4)
        return t

    def _cell(self, cell, value, width: int, top: bool, head: bool, last: bool, right: bool, bold: bool, header: bool = False) -> None:
        tc = cell._tc.get_or_add_tcPr()
        for old in tc.findall(qn("w:tcW")):
            tc.remove(old)
        tc.append(element("w:tcW", w=width, type="dxa"))
        borders = element("w:tcBorders")
        borders.append(element("w:top", val="single", sz=8 if top else 3, space=0, color="000000" if top else "BFBFBF"))
        borders.append(element("w:left", val="nil"))
        borders.append(element("w:bottom", val="single", sz=8 if last else 3, space=0,
                               color="000000" if last or head else "BFBFBF"))
        borders.append(element("w:right", val="nil"))
        tc.append(borders)
        margins = element("w:tcMar")
        for side, w in (("top", 40), ("left", 70), ("bottom", 40), ("right", 70)):
            margins.append(element("w:" + side, w=w, type="dxa"))
        tc.append(margins)
        tc.append(element("w:vAlign", val="center"))
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
        if right:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        text = "" if value is None else str(value)
        word = plain(text).split(":")[0].strip().upper()
        colour = {"FAIL": "B3261E", "FAILS": "B3261E", "NOT OK": "B3261E", "HOLD": "B3261E", "IRREGULAR": "9A5B00",
                  "PASS": GREEN, "OK": GREEN}.get(word)
        if header:
            colour = None
        self._runs(p, text, 7.5, colour, bold or colour is not None)

    def box(self, title: str, lines: list[str]) -> None:
        """The grey box of the key results."""
        t = self.doc.add_table(rows=1, cols=1)
        t.autofit = False
        cell = t.rows[0].cells[0]
        tc = cell._tc.get_or_add_tcPr()
        for old in tc.findall(qn("w:tcW")):
            tc.remove(old)
        tc.append(element("w:tcW", w=WIDTH, type="dxa"))
        borders = element("w:tcBorders")
        for side in ("top", "bottom"):
            borders.append(element("w:" + side, val="single", sz=8, space=0, color="000000"))
        tc.append(borders)
        tc.append(element("w:shd", val="clear", color="auto", fill="F4F4F4"))
        margins = element("w:tcMar")
        for side, w in (("top", 100), ("left", 120), ("bottom", 100), ("right", 120)):
            margins.append(element("w:" + side, w=w, type="dxa"))
        tc.append(margins)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(4)
        self._runs(p, title, 9, None, True)
        for line in lines:
            self.bullet(line, cell)
        self.text("", 4, after=4)

    def figure(self, path: Path, caption: str, widest: float = 165.0, tallest: float = 110.0) -> None:
        from docx.image.image import Image

        image = Image.from_file(str(path))
        ratio = image.px_height / image.px_width
        width = min(widest, tallest / ratio)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=Mm(width))
        self.caption("Figure", caption)

    def save(self, path: Path) -> Path:
        self.finish()
        path = Path(path).with_suffix(".docx")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))
        return path
