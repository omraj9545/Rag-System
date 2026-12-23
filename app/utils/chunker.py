import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class TextChunk:
    text: str
    page_start: int
    page_end: int
    chunk_index: int


def split_into_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def _split_long_sentence(sentence: str, chunk_size: int) -> List[str]:
    words = sentence.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]


def chunk_pages(
    pages: List[Tuple[str, int]],
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[TextChunk]:
    """
    Build sentence-aware overlapping word chunks continuously across page boundaries,
    recording (page_start, page_end) for every chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    # Flatten pages into sentence units while keeping per-word page numbers.
    sentences_with_pages: List[List[Tuple[str, int]]] = []

    for page_text, page_num in pages:
        normalized = " ".join((page_text or "").split())
        if not normalized:
            continue
        for sentence in split_into_sentences(normalized):
            words = sentence.split()
            if len(words) > chunk_size:
                for piece in _split_long_sentence(sentence, chunk_size):
                    piece_words = piece.split()
                    sentences_with_pages.append([(w, page_num) for w in piece_words])
            else:
                sentences_with_pages.append([(w, page_num) for w in words])

    if not sentences_with_pages:
        return []

    chunks: List[TextChunk] = []
    current: List[Tuple[str, int]] = []

    for sent_tokens in sentences_with_pages:
        if len(current) + len(sent_tokens) > chunk_size and current:
            chunks.append(
                TextChunk(
                    text=" ".join(w for w, _ in current),
                    page_start=min(p for _, p in current),
                    page_end=max(p for _, p in current),
                    chunk_index=len(chunks),
                )
            )
            overlap_tokens = current[-overlap:] if overlap > 0 else []
            # Ensure overlap + next sentence stays bounded when a sentence nearly fills chunk_size.
            if len(overlap_tokens) + len(sent_tokens) > chunk_size:
                max_overlap = max(0, chunk_size - len(sent_tokens))
                overlap_tokens = overlap_tokens[-max_overlap:] if max_overlap > 0 else []
            current = overlap_tokens + sent_tokens
        else:
            current.extend(sent_tokens)

    if current:
        chunks.append(
            TextChunk(
                text=" ".join(w for w, _ in current),
                page_start=min(p for _, p in current),
                page_end=max(p for _, p in current),
                chunk_index=len(chunks),
            )
        )

    return chunks


def extract_text_by_page(pdf_path: str) -> List[Tuple[str, int]]:
    import fitz

    doc = fitz.open(pdf_path)
    try:
        pages: List[Tuple[str, int]] = []
        for i, page in enumerate(doc):
            text = " ".join(page.get_text("text").split())
            pages.append((text, i + 1))
        return pages
    finally:
        doc.close()
