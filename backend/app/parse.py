"""Parse untrusted uploads in a short-lived process."""

import json
import sys
from pathlib import Path
from zipfile import ZipFile


def extract(path, ext, warnings):
    if ext == ".pdf":
        import pymupdf

        with pymupdf.open(path, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise ValueError("INVALID_PDF")
            for number, page in enumerate(pdf, 1):
                text = page.get_text(sort=True)
                if not text.strip():
                    warnings.append(f"NO_TEXT_PAGE_{number}")
                yield "page", number, text
    elif ext == ".docx":
        from docx import Document
        from docx.text.paragraph import Paragraph

        with ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 100 * 1024**2:
                raise ValueError("ARCHIVE_TOO_LARGE")
        paragraph = row = 0
        for block in Document(path).iter_inner_content():
            if isinstance(block, Paragraph):
                paragraph += 1
                yield "paragraph", paragraph, block.text
            else:
                for cells in block.rows:
                    row += 1
                    yield "table_row", row, " | ".join(c.text for c in cells.cells)
    else:
        with path.open(encoding="utf-8-sig") as lines:
            for number, text in enumerate(lines, 1):
                if "\x00" in text or text.startswith("%PDF-"):
                    raise ValueError("INVALID_TEXT")
                yield "line", number, text


def parse(path, ext):
    warnings, blocks = [], []
    total = 0
    for kind, number, text in extract(path, ext, warnings):
        total += len(text)
        if total > 2_000_000 or len(blocks) >= 50000:
            raise ValueError("TEXT_TOO_LARGE")
        if text.strip():
            blocks.append((kind, number, text.strip()))
    return blocks, warnings


if __name__ == "__main__":
    if sys.platform.startswith("linux"):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    print(json.dumps(parse(Path(sys.argv[1]), sys.argv[2])))
