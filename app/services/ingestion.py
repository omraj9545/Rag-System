import asyncio
import logging
import uuid
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from app.models import Chunk, Document
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.utils.chunker import chunk_pages, extract_text_by_page
from app.utils.metadata import extract_metadata

logger = logging.getLogger(__name__)


def _parse_and_chunk(file_path: str, filename: str):
    meta = extract_metadata(file_path, original_filename=filename)
    pages = extract_text_by_page(file_path)
    chunks = chunk_pages(
        pages,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    return meta, chunks


async def ingest_document(
    file_path: str,
    filename: str,
    db: AsyncSession,
) -> Document:
    # 1. Extract metadata and build cross-page chunks off the event loop
    meta, text_chunks = await asyncio.to_thread(_parse_and_chunk, file_path, filename)
    if not text_chunks:
        raise ValueError("No extractable text found in PDF (it may be empty or scanned).")

    # 2. Generate embeddings asynchronously
    texts = [c.text for c in text_chunks]
    embeddings = await EmbeddingService().embed_batch(texts)
    if len(embeddings) != len(texts):
        raise RuntimeError("Embedding API returned an unexpected number of vectors.")

    # 3. Stage SQLite rows
    doc = Document(
        id=str(uuid.uuid4()),
        title=meta["title"],
        author=meta["author"],
        filename=filename,
        file_path=file_path,
        num_pages=meta["num_pages"],
        num_chunks=len(text_chunks),
    )
    db.add(doc)
    await db.flush()

    chunk_rows = [
        Chunk(
            id=str(uuid.uuid4()),
            document_id=doc.id,
            text=c.text,
            chunk_index=c.chunk_index,
            page_start=c.page_start,
            page_end=c.page_end,
        )
        for c in text_chunks
    ]
    db.add_all(chunk_rows)

    # 4. Write vectors to ChromaDB and commit SQLite with rollback cleanup
    vs = VectorStore()
    chunk_ids = [row.id for row in chunk_rows]
    metadatas = [
        {
            "document_id": doc.id,
            "chunk_index": row.chunk_index,
            "page_start": row.page_start,
            "page_end": row.page_end,
        }
        for row in chunk_rows
    ]

    vectors_added = False
    try:
        await asyncio.to_thread(vs.add_chunks, chunk_ids, texts, embeddings, metadatas)
        vectors_added = True
        await db.commit()
    except Exception:
        await db.rollback()
        if vectors_added:
            try:
                await asyncio.to_thread(vs.delete_document, doc.id)
            except Exception as cleanup_exc:
                logger.warning("Failed to roll back ChromaDB vectors for %s: %s", doc.id, cleanup_exc)
        raise

    await db.refresh(doc)
    return doc
