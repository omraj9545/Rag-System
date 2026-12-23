import pytest
from app.utils.chunker import chunk_pages


def test_chunk_pages_tracks_cross_page_boundaries():
    pages = [
        ("Alpha sentence one. Beta sentence two. Gamma sentence three.", 1),
        ("Delta sentence four. Epsilon sentence five. Zeta sentence six.", 2),
    ]
    chunks = chunk_pages(pages, chunk_size=10, overlap=2)
    assert len(chunks) >= 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_start == 1
    assert any(c.page_start == 1 and c.page_end == 2 for c in chunks)
    assert chunks[-1].page_end == 2


def test_chunk_pages_splits_oversized_sentence():
    long_sentence = " ".join(f"word{i}" for i in range(25)) + "."
    chunks = chunk_pages([(long_sentence, 3)], chunk_size=8, overlap=2)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert len(chunk.text.split()) <= 8
        assert chunk.page_start == 3
        assert chunk.page_end == 3


def test_chunk_pages_empty_returns_empty_list():
    assert chunk_pages([("", 1), ("   ", 2)], chunk_size=10, overlap=2) == []


def test_chunk_pages_validates_overlap():
    with pytest.raises(ValueError):
        chunk_pages([("Hello world.", 1)], chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_pages([("Hello world.", 1)], chunk_size=0, overlap=0)
