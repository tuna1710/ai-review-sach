import os
import re
from datetime import datetime
from typing import List

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from book_loader import ensure_data_dirs


def _extract_title(markdown_text: str, fallback_title: str = "Review Sách") -> str:
    for line in markdown_text.strip().splitlines():
        s = line.strip()
        if s.startswith("#"):
            title = s.lstrip("#").strip()
            if title:
                return title
    return fallback_title


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE)
    cleaned = re.sub(r"[\s]+", "_", cleaned).strip("_")
    return cleaned[:60] if cleaned else "Review_Sach"


def save_autosave_review(content: str) -> str:
    """Lưu tạm bản nháp vào ./data/outputs/_autosave_last_review.md để chống mất bài."""
    dirs = ensure_data_dirs()
    path = os.path.join(dirs["outputs"], "_autosave_last_review.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write((content or "").strip() + "\n")
    return path


def export_review(review_markdown: str, book_title: str = "") -> List[str]:
    """Xuất bài review hoàn chỉnh ra .md và .docx vào ./data/outputs/."""
    dirs = ensure_data_dirs()
    outputs_dir = dirs["outputs"]

    clean_md = (review_markdown or "").strip()
    title_for_name = book_title.strip() or _extract_title(clean_md, "Review_Sach")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{timestamp}_{_sanitize_filename(title_for_name)}"

    md_path = os.path.join(outputs_dir, f"{base_name}.md")
    docx_path = os.path.join(outputs_dir, f"{base_name}.docx")

    # 1. Xuất Markdown (.md)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(clean_md + "\n")

    # 2. Xuất Word (.docx) trình bày sạch sẽ
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    for raw_line in clean_md.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "---":
            p = doc.add_paragraph("─" * 30)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue
        if line.startswith("# "):
            h = doc.add_heading(line[2:].strip(), level=1)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in h.runs:
                run.font.name = "Times New Roman"
                run.bold = True
            continue
        if line.startswith("## "):
            h = doc.add_heading(line[3:].strip(), level=2)
            for run in h.runs:
                run.font.name = "Times New Roman"
            continue
        if line.startswith("### "):
            h = doc.add_heading(line[4:].strip(), level=3)
            for run in h.runs:
                run.font.name = "Times New Roman"
            continue

        # Xử lý markdown bold/italic đơn giản để văn bản Word gọn đẹp
        plain_line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        plain_line = re.sub(r"\*(.*?)\*", r"\1", plain_line)
        p = doc.add_paragraph(plain_line)
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(6)
        for run in p.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)

    doc.save(docx_path)
    return [md_path, docx_path]
