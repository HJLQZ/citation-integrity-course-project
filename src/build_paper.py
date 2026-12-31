"""Build an editable Chinese academic paper and render that DOCX with Word.

The supported Markdown subset is documented in sources/document_rendering_notes.md.
This module deliberately has no network dependency.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image


BODY_PT = 11
TEXT_WIDTH_CM = 16.6
AUTHOR = "作者姓名"
STUDENT_ID = "学号"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def set_fonts(font, east_asia="宋体", size=BODY_PT, bold=None):
    font.name = "Times New Roman"
    font.size = Pt(size)
    font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        font.bold = bold
    rpr = font._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for key in list(rfonts.attrib):
        if key.endswith("Theme") or key.endswith("theme"):
            del rfonts.attrib[key]
    for key in ("ascii", "hAnsi", "cs"):
        rfonts.set(qn("w:" + key), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), east_asia)


def configure_style(style, *, size=BODY_PT, east_asia="宋体", bold=False,
                    before=0, after=6, indent=True, line=1.3):
    set_fonts(style.font, east_asia, size, bold)
    pf = style.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = line
    pf.first_line_indent = Pt(22) if indent else Pt(0)
    pf.widow_control = True
    pf.keep_together = False
    for border in style.element.xpath("./w:pPr/w:pBdr"):
        border.getparent().remove(border)


def add_page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(XML_SPACE, "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    result = OxmlElement("w:t")
    result.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for part in (begin, instruction, separate, result, end):
        run._r.append(part)
    set_fonts(run.font, size=9)


def create_document():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(2.1), Cm(2.0)
    section.left_margin = section.right_margin = Cm(2.2)
    section.header_distance, section.footer_distance = Cm(0.8), Cm(0.9)
    configure_style(doc.styles["Normal"])
    doc.styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    configure_style(doc.styles["Title"], size=20, east_asia="黑体", bold=True,
                    after=12, indent=False, line=1.2)
    doc.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.styles["Title"].paragraph_format.keep_with_next = True
    for level, size in ((1, 14), (2, 12), (3, 11)):
        style = doc.styles[f"Heading {level}"]
        configure_style(style, size=size, east_asia="黑体", bold=True,
                        before=12, after=6, indent=False)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True
    for name in ("Caption", "Bibliography", "Paper Metadata", "Equation", "Table Text"):
        if name not in doc.styles:
            doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    configure_style(doc.styles["Caption"], size=10, after=6, indent=False, line=1.15)
    doc.styles["Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.styles["Caption"].paragraph_format.keep_together = True
    doc.styles["Caption"].paragraph_format.keep_with_next = True
    configure_style(doc.styles["Bibliography"], size=10, after=4, indent=False, line=1.2)
    doc.styles["Bibliography"].paragraph_format.left_indent = Cm(0.72)
    doc.styles["Bibliography"].paragraph_format.first_line_indent = Cm(-0.72)
    configure_style(doc.styles["Paper Metadata"], size=11, after=12, indent=False)
    doc.styles["Paper Metadata"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.styles["Paper Metadata"].paragraph_format.keep_with_next = True
    configure_style(doc.styles["Equation"], size=11, before=4, after=8, indent=False)
    doc.styles["Equation"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    configure_style(doc.styles["Table Text"], size=9.5, after=2, indent=False, line=1.15)
    for name in ("List Bullet", "List Number"):
        configure_style(doc.styles[name], indent=False, after=4)
        doc.styles[name].paragraph_format.left_indent = Cm(0.65)
        doc.styles[name].paragraph_format.first_line_indent = Cm(-0.3)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.first_line_indent = Pt(0)
    add_page_field(footer)
    settings = doc.settings.element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    update.set(qn("w:val"), "true")
    doc.core_properties.author = AUTHOR
    doc.core_properties.subject = "数据挖掘课程论文"
    doc.core_properties.keywords = "课程论文, 数据挖掘, 实验复现"
    return doc


GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
         "theta": "θ", "lambda": "λ", "mu": "μ", "sigma": "σ", "tau": "τ", "phi": "φ",
         "omega": "ω", "Delta": "Δ", "Sigma": "Σ", "Pi": "Π", "Gamma": "Γ"}
SYMBOLS = {"cdot": "·", "times": "×", "leq": "≤", "geq": "≥", "neq": "≠",
           "approx": "≈", "infty": "∞", "in": "∈", "notin": "∉", "subseteq": "⊆",
           "rightarrow": "→", "Rightarrow": "⇒", "sum": "∑", "prod": "∏", "mid": "|",
           "vert": "|", "Vert": "‖", "ell": "ℓ", "log": "log", "ln": "ln", "exp": "exp",
           "max": "max", "min": "min", "argmax": "arg max", "argmin": "arg min"}
SUB = str.maketrans("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")
SUP = str.maketrans("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ")


def _group(text, start):
    if start >= len(text):
        raise ValueError("Incomplete mathematical expression")
    if text[start] != "{":
        return text[start], start + 1
    depth = 1
    for i in range(start + 1, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start + 1:i], i + 1
    raise ValueError("Unbalanced braces in mathematical expression")


def math_to_text(source):
    """Translate the documented small LaTeX subset into readable native text."""
    text = source.strip().replace("\\left", "").replace("\\right", "")
    text = re.sub(r"\\(?:,|;|!|quad|qquad)\s*", " ", text)
    output, i = [], 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)", text[i:])
            if not m:
                if i + 1 < len(text) and text[i + 1] in "{}_%#&":
                    output.append(text[i + 1]); i += 2; continue
                raise ValueError(f"Unsupported mathematical escape near {text[i:i+20]!r}")
            command = m.group(1)
            i += len(m.group(0))
            space_start = i
            while i < len(text) and text[i].isspace():
                i += 1
            trailing_space = text[space_start:i]
            if command in ("frac", "dfrac", "tfrac"):
                a, i = _group(text, i)
                while i < len(text) and text[i].isspace():
                    i += 1
                b, i = _group(text, i)
                output.append(f"({math_to_text(a)}) / ({math_to_text(b)})")
            elif command in ("text", "mathrm", "mathbf", "mathit", "operatorname", "mathcal"):
                value, i = _group(text, i)
                output.append(math_to_text(value))
            elif command == "sqrt":
                value, i = _group(text, i)
                output.append(f"√({math_to_text(value)})")
            elif command in ("hat", "bar", "overline", "tilde"):
                value, i = _group(text, i)
                accent = {"hat": "̂", "bar": "̄", "overline": "̄", "tilde": "̃"}[command]
                value = math_to_text(value)
                output.append(value + accent if len(value) == 1 else f"{command}({value})")
            elif command in GREEK or command in SYMBOLS:
                output.append((GREEK | SYMBOLS)[command] + trailing_space)
            else:
                raise ValueError(f"Unsupported LaTeX command \\{command}. Use readable Unicode text.")
        elif c in "_^":
            value, i = _group(text, i + 1)
            value = math_to_text(value)
            translation = SUB if c == "_" else SUP
            converted = value.translate(translation)
            if all(ord(ch) in translation or ch.isspace() for ch in value):
                output.append(converted)
            else:
                output.append(("_(" if c == "_" else "^(") + value + ")")
        elif c in "{}":
            i += 1
        else:
            output.append(c); i += 1
    return re.sub(r"\s+", " ", "".join(output)).strip()


INLINE = re.compile(r"(\$[^$\n]+\$|\*\*.+?\*\*|(?<!\*)\*[^*\n]+\*(?!\*)|`[^`\n]+`|\[[^\]\n]+\]\([^\)\n]+\))")


def add_math(paragraph, source):
    """Use editable native runs for any script lacking a Unicode counterpart."""
    value = math_to_text(source)
    position = 0
    for match in re.finditer(r"([_^])\(([^()]*)\)", value):
        paragraph.add_run(value[position:match.start()])
        run = paragraph.add_run(match.group(2))
        if match.group(1) == "_":
            run.font.subscript = True
        else:
            run.font.superscript = True
        position = match.end()
    paragraph.add_run(value[position:])


def add_hyperlink(paragraph, label, url):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    rel_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for key in ("ascii", "hAnsi"):
        fonts.set(qn("w:" + key), "Times New Roman")
    fonts.set(qn("w:eastAsia"), "宋体")
    props.append(fonts)
    color = OxmlElement("w:color"); color.set(qn("w:val"), "000000"); props.append(color)
    underline = OxmlElement("w:u"); underline.set(qn("w:val"), "single"); props.append(underline)
    run.append(props)
    node = OxmlElement("w:t"); node.text = label; run.append(node)
    link.append(run); paragraph._p.append(link)


def add_inline(paragraph, text):
    for token in INLINE.split(text):
        if not token:
            continue
        if token.startswith("$") and token.endswith("$"):
            add_math(paragraph, token[1:-1])
        elif token.startswith("**") and token.endswith("**"):
            start = len(paragraph.runs)
            add_inline(paragraph, token[2:-2])
            for run in paragraph.runs[start:]:
                run.bold = True
        elif token.startswith("*") and token.endswith("*"):
            start = len(paragraph.runs)
            add_inline(paragraph, token[1:-1])
            for run in paragraph.runs[start:]:
                run.italic = True
        elif token.startswith("`"):
            paragraph.add_run(token[1:-1])
        elif re.fullmatch(r"\[[^\]]+\]\([^)]+\)", token):
            match = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", token)
            add_hyperlink(paragraph, match.group(1), match.group(2))
        else:
            paragraph.add_run(token.replace("\\|", "|"))


def cell_text(cell, text, *, header=False):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.style = "Table Text"
    add_inline(p, text)
    if header:
        for run in p.runs:
            run.bold = True
        p.paragraph_format.keep_with_next = True
    elif re.fullmatch(r"[-+−]?\d+(?:[.,]\d+)*(?:\s*[%±]\s*\d*(?:\.\d+)?)?", text.strip()):
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    tcpr = cell._tc.get_or_add_tcPr()
    margins = OxmlElement("w:tcMar")
    for edge in ("top", "left", "bottom", "right"):
        node = OxmlElement("w:" + edge)
        node.set(qn("w:w"), "70")
        node.set(qn("w:type"), "dxa")
        margins.append(node)
    tcpr.append(margins)
    if header:
        shade = OxmlElement("w:shd")
        shade.set(qn("w:fill"), "F2F2F2")
        tcpr.append(shade)


def split_row(line):
    return [x.strip().replace("\\|", "|") for x in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def add_table(doc, lines):
    rows = [split_row(line) for line in lines]
    del rows[1]
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise ValueError("Markdown table has inconsistent column counts")
    table = doc.add_table(rows=len(rows), cols=columns)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row in table.rows:
        cannot_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cannot_split)
    widths = []
    for j in range(columns):
        measures = sorted((sum(1.0 if ord(char) >= 0x2E80 else
                               0.58 if char.isalnum() else 0.38 for char in row[j])
                           for row in rows), reverse=True)
        average = sum(measures[:3]) / min(3, len(measures))
        widths.append(max(2.5, min(40, average ** 0.85)))
    proportions = [x / sum(widths) for x in widths]
    for j, proportion in enumerate(proportions):
        width = Cm(TEXT_WIDTH_CM * proportion)
        table.columns[j].width = width
        for cell in table.columns[j].cells:
            cell.width = width
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell_text(table.cell(i, j), text, header=i == 0)
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(header)
    props = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement("w:" + side)
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:color"), "BFBFBF")
        borders.append(border)
    props.append(borders)
    return table


def add_image(doc, alt, source, base, number):
    path = Path(source)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Figure does not exist: {path}")
    with Image.open(path) as image:
        pixels_w, pixels_h = image.size
    width_cm = min(TEXT_WIDTH_CM, 18.0 * pixels_w / pixels_h)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.keep_with_next = True
    picture = paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    picture._inline.docPr.set("descr", alt.strip())
    caption = alt.strip() or f"图 {number}"
    if not re.match(r"^图\s*\d+", caption):
        caption = f"图 {number}  {caption}"
    doc.add_paragraph(caption, "Caption")
    return path


def _block_start(lines, i):
    line = lines[i].strip()
    return (not line or bool(re.match(r"^(#{1,6})\s|^!\[|^```|^\$\$|^[-*]\s|^\d+[.)]\s|^\[\d+\]\s", line))
            or ("|" in line and i + 1 < len(lines) and is_table_rule(lines[i + 1]))
            or bool(re.match(r"^[图表]\s*\d+\s", line)))


def is_table_rule(line):
    return bool(re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", line))


def build_docx(markdown_path, docx_path, *, title=None, author=AUTHOR, student_id=STUDENT_ID):
    source = Path(markdown_path).resolve()
    content = source.read_text(encoding="utf-8-sig")
    lines = content.splitlines()
    doc = create_document()
    doc.core_properties.author = author
    manifest = {"source": str(source), "docx": str(Path(docx_path).resolve()), "figures": [],
                "tables": 0, "equations": 0, "author": author, "student_id": student_id,
                "style_reference": "文献真实性校验与证据对齐文献调研报告_重写版.docx"}
    first_content = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first_content is not None and re.match(r"^#\s+", lines[first_content]):
        if title is None:
            title = re.sub(r"^#\s+", "", lines[first_content]).strip()
        lines[first_content] = ""
    if title:
        doc.add_paragraph(title, "Title")
        doc.core_properties.title = title
        metadata = author + (f"    学号 {student_id}" if student_id else "")
        doc.add_paragraph(metadata, "Paper Metadata")
    manifest["title"] = title
    i, in_references = 0, False
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "<!-- pagebreak -->":
            if line == "<!-- pagebreak -->":
                doc.add_page_break()
            i += 1
            continue
        if line.startswith("<!--"):
            while i < len(lines) and "-->" not in lines[i]:
                i += 1
            i += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            level = min(3, max(1, len(heading.group(1)) - 1))
            text = heading.group(2).rstrip("# ")
            add_inline(doc.add_paragraph(style=f"Heading {level}"), text)
            in_references = bool(re.search(r"参考文献|References", text, re.I))
            i += 1
            continue
        if line.startswith("$$"):
            parts = [line[2:]]
            if parts[0].endswith("$$"):
                parts[0] = parts[0][:-2]
            else:
                i += 1
                while i < len(lines) and not lines[i].strip().endswith("$$"):
                    parts.append(lines[i].strip()); i += 1
                if i == len(lines):
                    raise ValueError("Unclosed display math block")
                parts.append(lines[i].strip()[:-2])
            add_math(doc.add_paragraph(style="Equation"), " ".join(parts))
            manifest["equations"] += 1
            i += 1
            continue
        if line.startswith("```"):
            language, code = line[3:].strip(), []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            if i == len(lines):
                raise ValueError("Unclosed fenced block")
            if language in ("math", "latex"):
                add_math(doc.add_paragraph(style="Equation"), " ".join(code))
                manifest["equations"] += 1
            else:
                for value in code:
                    p = doc.add_paragraph()
                    p.paragraph_format.first_line_indent = Pt(0)
                    p.paragraph_format.line_spacing = 1.05
                    p.paragraph_format.space_after = Pt(0)
                    p.add_run(value)
            i += 1
            continue
        match = re.fullmatch(r"!\[([^\]]*)\]\((.+)\)", line)
        if match:
            figure = add_image(doc, match.group(1), match.group(2).strip().strip('"'),
                               source.parent, len(manifest["figures"]) + 1)
            manifest["figures"].append(str(figure))
            i += 1
            continue
        if "|" in line and i + 1 < len(lines) and is_table_rule(lines[i + 1]):
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                table_lines.append(lines[i]); i += 1
            add_table(doc, table_lines)
            manifest["tables"] += 1
            continue
        if re.match(r"^[图表]\s*\d+\s", line):
            p = doc.add_paragraph(line, "Caption")
            p.paragraph_format.keep_with_next = True
            i += 1
            continue
        reference = re.match(r"^\[(\d+)\]\s+", line)
        bullet = re.match(r"^[-*]\s+(.+)", line)
        numbered = re.match(r"^\d+[.)]\s+(.+)", line)
        if reference and in_references:
            parts = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not _block_start(lines, i):
                parts.append(lines[i].strip()); i += 1
            add_inline(doc.add_paragraph(style="Bibliography"), " ".join(parts))
            continue
        if bullet or numbered:
            add_inline(doc.add_paragraph(style="List Bullet" if bullet else "List Number"),
                       (bullet or numbered).group(1))
            i += 1
            continue
        parts = [line]
        i += 1
        while i < len(lines) and not _block_start(lines, i):
            parts.append(lines[i].strip()); i += 1
        text = " ".join(parts)
        if re.search(r"\\[A-Za-z]+", re.sub(r"\$[^$\n]+\$", "", text)):
            raise ValueError("Raw LaTeX command outside a math block. Use $...$ or readable text.")
        add_inline(doc.add_paragraph(), text)
    output = Path(docx_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    return manifest


def render_with_word(docx_path, pdf_path, *, timeout=180):
    """Export the precise DOCX using an isolated hidden Word COM instance."""
    docx_path, pdf_path = Path(docx_path).resolve(), Path(pdf_path).resolve()
    # Single quotes are escaped before paths are inserted into PowerShell.
    quote = lambda path: "'" + str(path).replace("'", "''") + "'"
    script = r"""
$ErrorActionPreference = 'Stop'
$word = $null
$document = $null
try {
  $word = New-Object -ComObject Word.Application
  $word.Visible = $false
  $word.DisplayAlerts = 0
  $word.AutomationSecurity = 3
  $document = $word.Documents.Open(DOCX_PATH, $false, $false)
  $document.Fields.Update() | Out-Null
  $document.Repaginate()
  $document.Save()
  $document.ExportAsFixedFormat(PDF_PATH, 17)
  $pages = $document.ComputeStatistics(2)
  @{ renderer = 'Microsoft Word COM'; version = [string]$word.Version; pages = $pages } | ConvertTo-Json -Compress
} finally {
  if ($null -ne $document) {
    $document.Close(0)
    [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($document) | Out-Null
  }
  if ($null -ne $word) {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($word) | Out-Null
  }
  [GC]::Collect()
  [GC]::WaitForPendingFinalizers()
}
""".replace("DOCX_PATH", quote(docx_path)).replace("PDF_PATH", quote(pdf_path))
    command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand",
               base64.b64encode(script.encode("utf-16le")).decode("ascii")]
    completed = subprocess.run(command, capture_output=True, timeout=timeout,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    stdout = completed.stdout.decode("utf-8-sig", errors="replace").strip()
    stderr = completed.stderr.decode("utf-8-sig", errors="replace").strip()
    if completed.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(f"Word PDF export failed ({completed.returncode})\n{stdout}\n{stderr}")
    for line in reversed(stdout.splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {"renderer": "Microsoft Word COM", "output": stdout}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--basename")
    parser.add_argument("--title")
    parser.add_argument("--author", default=AUTHOR)
    parser.add_argument("--student-id", default=STUDENT_ID)
    parser.add_argument("--no-render", action="store_true", help="Generate DOCX only")
    args = parser.parse_args(argv)
    directory = args.output_dir or args.input.resolve().parent
    directory.mkdir(parents=True, exist_ok=True)
    stem = args.basename or args.input.stem
    docx, pdf = directory / f"{stem}.docx", directory / f"{stem}.pdf"
    manifest = build_docx(args.input, docx, title=args.title,
                          author=args.author, student_id=args.student_id)
    if not args.no_render:
        manifest["pdf"] = str(pdf.resolve())
        manifest["render"] = render_with_word(docx, pdf)
    manifest["sha256"] = {"source": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                          "docx": hashlib.sha256(docx.read_bytes()).hexdigest()}
    if not args.no_render:
        manifest["sha256"]["pdf"] = hashlib.sha256(pdf.read_bytes()).hexdigest()
    manifest_path = directory / f"{stem}.build.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
