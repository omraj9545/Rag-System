import os
from typing import Optional
import fitz


def extract_metadata(pdf_path: str, original_filename: Optional[str] = None) -> dict:
    doc = fitz.open(pdf_path)
    try:
        meta = doc.metadata or {}
        first_page_text = doc[0].get_text("text") if doc.page_count > 0 else ""
        lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]

        fallback_title = (
            os.path.splitext(os.path.basename(original_filename))[0]
            if original_filename
            else "Untitled Document"
        )
        raw_title = (meta.get("title") or "").strip()
        title = raw_title or (lines[0][:200] if lines else fallback_title)
        author = (meta.get("author") or "").strip() or None

        return {
            "title": title,
            "author": author,
            "num_pages": doc.page_count,
        }
    finally:
        doc.close()
