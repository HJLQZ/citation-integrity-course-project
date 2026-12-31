"""Unit tests and structural validation for the Markdown-to-DOCX builder."""
from __future__ import annotations

import argparse
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from docx import Document
from PIL import Image
from pypdf import PdfReader

from build_paper import build_docx, math_to_text


NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"}
W = "{" + NS["w"] + "}"


def validate_document(docx, pdf=None, *, expected_text=(), require_figures=False,
                      require_tables=False, require_references=False):
    docx = Path(docx)
    errors, notes = [], []
    with zipfile.ZipFile(docx) as package:
        document = ET.fromstring(package.read("word/document.xml"))
        styles = ET.fromstring(package.read("word/styles.xml"))
        texts = "".join(document.itertext())
        body_text = "\n".join("".join(p.itertext()) for p in document.findall(".//w:p", NS))
        section = document.find(".//w:sectPr", NS)
        size = section.find("w:pgSz", NS)
        if abs(int(size.get(W + "w")) - 11906) > 2 or abs(int(size.get(W + "h")) - 16838) > 2:
            errors.append("Page size is not A4")
        all_styles = styles.findall("w:style", NS)
        style_ids = {node.get(W + "styleId"): node for node in all_styles}
        style_names = {node.find("w:name", NS).get(W + "val").casefold(): node
                       for node in all_styles if node.find("w:name", NS) is not None}

        def effective_fonts(style, seen=None):
            if style is None:
                return {}
            seen = seen or set()
            identifier = style.get(W + "styleId")
            if identifier in seen:
                return {}
            seen.add(identifier)
            parent = style.find("w:basedOn", NS)
            inherited = effective_fonts(style_ids.get(parent.get(W + "val")), seen) if parent is not None else {}
            local = style.find("w:rPr/w:rFonts", NS)
            if local is not None:
                inherited.update(local.attrib)
            return inherited

        for name, east_asia in (("Normal", "宋体"), ("Title", "黑体"), ("heading 1", "黑体")):
            fonts = effective_fonts(style_names.get(name.casefold()))
            if fonts.get(W + "eastAsia") != east_asia:
                errors.append(f"Incorrect East Asian font in {name}")
            if fonts.get(W + "ascii") != "Times New Roman":
                errors.append(f"Incorrect Latin font in {name}")
            if any(key.endswith("Theme") for key in fonts):
                errors.append(f"Conflicting theme font in {name}")
        footers = [ET.fromstring(package.read(name)) for name in package.namelist()
                   if re.fullmatch(r"word/footer\d+\.xml", name)]
        if not any("PAGE" in "".join(node.itertext()) for node in footers):
            errors.append("Missing PAGE field in footer")
        if document.findall(".//wp:anchor", NS):
            errors.append("Floating image found")
        inline_count = len(document.findall(".//wp:inline", NS))
        if require_figures and inline_count == 0:
            errors.append("No inline figure found")
        tables = document.findall(".//w:tbl", NS)
        if require_tables and not tables:
            errors.append("No native table found")
        for index, table in enumerate(tables, 1):
            if table.find("w:tr/w:trPr/w:tblHeader", NS) is None:
                errors.append(f"Table {index} has no repeating header")
            for row_index, row in enumerate(table.findall("w:tr", NS), 1):
                if row.find("w:trPr/w:cantSplit", NS) is None:
                    errors.append(f"Table {index} row {row_index} can split across pages")
        caption_style_id = next((identifier for identifier, node in style_ids.items()
                                 if node.find("w:name", NS) is not None
                                 and node.find("w:name", NS).get(W + "val").casefold() == "caption"), None)
        for paragraph in document.findall(".//w:p", NS):
            pstyle = paragraph.find("w:pPr/w:pStyle", NS)
            if pstyle is None or pstyle.get(W + "val") != caption_style_id:
                continue
            paragraph_text = "".join(paragraph.itertext()).strip()
            if paragraph_text.startswith("表"):
                ppr = paragraph.find("w:pPr", NS)
                if ppr is None or ppr.find("w:keepNext", NS) is None:
                    errors.append(f"Table caption is not kept with its table: {paragraph_text}")
        if re.search(r"\\(?:frac|sum|mathrm|text|theta|begin|end)\b|\$\$", body_text):
            errors.append("Raw LaTeX remains in document")
        refs = re.findall(r"^\[(\d+)\]\s", body_text, re.M)
        if require_references and not refs:
            errors.append("No numbered references found")
        if refs:
            sequence = [int(ref) for ref in refs]
            if sequence != list(range(1, len(sequence) + 1)):
                errors.append("Reference numbering is not contiguous from 1")
            reference_set = set(sequence)
            cited = {int(value) for value in re.findall(r"(?<!^)\[(\d+)\]", body_text, re.M)}
            missing = cited - reference_set
            if missing:
                errors.append(f"Citations have no bibliography entries: {sorted(missing)}")
        for text in expected_text:
            if text not in body_text:
                errors.append(f"Expected DOCX text missing: {text}")
        notes.append(f"Native tables {len(tables)}, inline figures {inline_count}, reference entries {len(refs)}")
    pages = None
    if pdf is not None:
        pdf = Path(pdf)
        if not pdf.is_file():
            errors.append("PDF does not exist")
        else:
            reader = PdfReader(pdf)
            pages = len(reader.pages)
            if not pages:
                errors.append("PDF has no pages")
            pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
            for text in expected_text:
                if re.sub(r"\s", "", text) not in re.sub(r"\s", "", pdf_text):
                    errors.append(f"Expected PDF text missing: {text}")
            for index, page in enumerate(reader.pages, 1):
                box = page.mediabox
                if abs(float(box.width) - 595.276) > 2 or abs(float(box.height) - 841.89) > 2:
                    errors.append(f"PDF page {index} is not A4")
                if not (page.extract_text() or "").strip():
                    errors.append(f"PDF page {index} has no extractable text")
            notes.append(f"Word-exported PDF has {pages} pages")
    return {"valid": not errors, "docx": str(docx.resolve()),
            "pdf": str(Path(pdf).resolve()) if pdf else None,
            "pages": pages, "errors": errors, "notes": notes}


class BuilderTests(unittest.TestCase):
    def test_math_translation(self):
        self.assertEqual(math_to_text(r"F_1 = \frac{2PR}{P+R}"), "F₁ = (2PR) / (P+R)")
        self.assertEqual(math_to_text(r"\theta_{i} \geq 0"), "θᵢ ≥ 0")
        self.assertEqual(math_to_text(r"\mathrm{MRR}=\frac{1}{N}\sum_{i=1}^{N}\frac{1}{r_i}"),
                         "MRR=(1) / (N)∑ᵢ₌₁^(N)(1) / (rᵢ)")
        with self.assertRaises(ValueError):
            math_to_text(r"\unknown{x}")

    def test_native_script_runs(self):
        from build_paper import add_math, create_document
        document = create_document()
        paragraph = document.add_paragraph()
        add_math(paragraph, r"F_{micro}=x^{N}")
        self.assertEqual(paragraph.text, "Fmicro=xN")
        self.assertTrue(any(run.text == "micro" and run.font.subscript for run in paragraph.runs))
        self.assertTrue(any(run.text == "N" and run.font.superscript for run in paragraph.runs))

    def test_title_override_has_one_title(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "in.md").write_text("# Original title\n\n## 摘要\n\n中文正文。", encoding="utf-8")
            build_docx(root / "in.md", root / "out.docx", title="替换题名")
            document = Document(root / "out.docx")
            texts = [paragraph.text for paragraph in document.paragraphs]
            self.assertEqual(texts[0], "替换题名")
            self.assertNotIn("Original title", texts)

    def test_bad_table_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "in.md").write_text("# 题名\n\n| A | B |\n| --- | --- |\n| One |\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "column counts"):
                build_docx(root / "in.md", root / "out.docx")

    def test_missing_figure_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "in.md").write_text("# 题名\n\n![图题](missing.png)", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                build_docx(root / "in.md", root / "out.docx")

    def test_unknown_math_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "in.md").write_text("# 题名\n\n正文 $\\unknown{x}$。", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported LaTeX"):
                build_docx(root / "in.md", root / "out.docx")

    def test_native_structures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (600, 250), "white").save(root / "figure.png")
            manuscript = root / "paper.md"
            manuscript.write_text("""# 中文论文测试

## 摘要
这是含有 **粗体**、*英文斜体* 和引用[1]的测试。公式 $F_1=\\frac{2PR}{P+R}$。

## 1 方法
表 1  指标测试

| 指标 | 数值 |
| --- | --- |
| Micro-F1 | 0.6370 |

![测试图像](figure.png)

$$
\\mathrm{MRR}=\\frac{1}{N}\\sum_{i=1}^{N}\\frac{1}{r_i}
$$

## 参考文献
[1] Example A. 中文参考文献测试. 2026.
""", encoding="utf-8")
            output = root / "paper.docx"
            manifest = build_docx(manuscript, output)
            result = validate_document(output, expected_text=("中文论文测试", "作者姓名", "学号"),
                                       require_figures=True, require_tables=True, require_references=True)
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(manifest["tables"], 1)
            self.assertEqual(manifest["equations"], 1)
            document = Document(output)
            self.assertEqual(document.paragraphs[0].style.name, "Title")
            self.assertEqual(len(document.inline_shapes), 1)
            self.assertNotIn("^(N)", " ".join(p.text for p in document.paragraphs))
            with zipfile.ZipFile(output) as package:
                xml = ET.fromstring(package.read("word/document.xml"))
                table = xml.find(".//w:tbl", NS)
                self.assertTrue(all(row.find("w:trPr/w:cantSplit", NS) is not None
                                    for row in table.findall("w:tr", NS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--expect", action="append", default=[])
    parser.add_argument("--require-figures", action="store_true")
    parser.add_argument("--require-tables", action="store_true")
    parser.add_argument("--require-references", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.docx:
        result = validate_document(args.docx, args.pdf, expected_text=args.expect,
                                   require_figures=args.require_figures, require_tables=args.require_tables,
                                   require_references=args.require_references)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        print(text)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(text + "\n", encoding="utf-8")
        raise SystemExit(0 if result["valid"] else 1)
    unittest.main(argv=["test_document.py"])


if __name__ == "__main__":
    main()
