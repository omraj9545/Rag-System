import asyncio
import logging
import os
import uuid
from typing import List, Optional, Tuple
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from app.models import Chunk, Document
from app.services.contextualizer import ContextualizerService, build_indexed_text
from app.services.embeddings import EmbeddingService
from app.services.lexical_store import LexicalStore
from app.services.vector_store import VectorStore
from app.utils.chunker import TextChunk, chunk_pages, extract_text_by_page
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


async def _prepare_chunks(
    title: str,
    filename: str,
    text_chunks: List[TextChunk],
) -> Tuple[List[Optional[str]], List[str], List[List[float]], bool]:
    prefixes: List[Optional[str]] = [None] * len(text_chunks)
    contextualized = False

    if settings.contextual_retrieval_enabled:
        raw_prefixes = await ContextualizerService().contextualize_chunks(
            title=title,
            filename=filename,
            chunks=text_chunks,
        )
        prefixes = [p or None for p in raw_prefixes]
        contextualized = any(prefixes)

    indexed_texts = [
        build_indexed_text(chunk.text, prefix)
        for chunk, prefix in zip(text_chunks, prefixes)
    ]
    embeddings = await EmbeddingService().embed_batch(indexed_texts)
    if len(embeddings) != len(indexed_texts):
        raise RuntimeError("Embedding API returned an unexpected number of vectors.")

    return prefixes, indexed_texts, embeddings, contextualized


async def ingest_document(
    file_path: str,
    filename: str,
    db: AsyncSession,
) -> Tuple[Document, bool]:
    # 1. Extract metadata and build cross-page chunks off the event loop
    meta, text_chunks = await asyncio.to_thread(_parse_and_chunk, file_path, filename)
    if not text_chunks:
        raise ValueError("No extractable text found in PDF (it may be empty or scanned).")

    # 2. Contextualize chunks and embed asynchronously
    prefixes, indexed_texts, embeddings, contextualized = await _prepare_chunks(
        meta["title"],
        filename,
        text_chunks,
    )

    # 3. Stage SQLite rows + FTS5 lexical rows inside one transaction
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
            context_prefix=prefix,
            chunk_index=c.chunk_index,
            page_start=c.page_start,
            page_end=c.page_end,
        )
        for c, prefix in zip(text_chunks, prefixes)
    ]
    db.add_all(chunk_rows)
    await db.flush()

    lexical = LexicalStore()
    await lexical.add_chunks(
        db,
        [
            (row.id, doc.id, indexed_text)
            for row, indexed_text in zip(chunk_rows, indexed_texts)
        ],
    )

    # 4. Write vectors to ChromaDB and commit SQLite with rollback cleanup
    vs = VectorStore()
    chunk_ids = [row.id for row in chunk_rows]
    metadatas = [
        {
            "document_id": doc.id,
            "chunk_index": row.chunk_index,
            "page_start": row.page_start,
            "page_end": row.page_end,
            "has_context": bool(row.context_prefix),
        }
        for row in chunk_rows
    ]

    vectors_added = False
    try:
        await asyncio.to_thread(vs.add_chunks, chunk_ids, indexed_texts, embeddings, metadatas)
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
    return doc, contextualized


async def reindex_document(
    document_id: str,
    db: AsyncSession,
) -> Tuple[Document, bool]:
    doc = await db.get(Document, document_id)
    if not doc:
        raise FileNotFoundError(f"Document {document_id} not found.")
    if not doc.file_path or not os.path.exists(doc.file_path):
        raise FileNotFoundError(f"Source PDF for '{doc.filename}' is missing on disk.")

    meta, text_chunks = await asyncio.to_thread(_parse_and_chunk, doc.file_path, doc.filename)
    if not text_chunks:
        raise ValueError("No extractable text found in PDF (it may be empty or scanned).")

    prefixes, indexed_texts, embeddings, contextualized = await _prepare_chunks(
        meta["title"],
        doc.filename,
        text_chunks,
    )

    # Stage SQLite replacement (old chunks + FTS5 deleted in same transaction)
    lexical = LexicalStore()
    await lexical.delete_document(db, doc.id)
    await db.execute(delete(Chunk).where(Chunk.document_id == doc.id))

    doc.title = meta["title"]
    doc.author = meta["author"]
    doc.num_pages = meta["num_pages"]
    doc.num_chunks = len(text_chunks)

    chunk_rows = [
        Chunk(
            id=str(uuid.uuid4()),
            document_id=doc.id,
            text=c.text,
            context_prefix=prefix,
            chunk_index=c.chunk_index,
            page_start=c.page_start,
            page_end=c.page_end,
        )
        for c, prefix in zip(text_chunks, prefixes)
    ]
    db.add_all(chunk_rows)
    await db.flush()
    await lexical.add_chunks(
        db,
        [
            (row.id, doc.id, indexed_text)
            for row, indexed_text in zip(chunk_rows, indexed_texts)
        ],
    )

    vs = VectorStore()
    chunk_ids = [row.id for row in chunk_rows]
    metadatas = [
        {
            "document_id": doc.id,
            "chunk_index": row.chunk_index,
            "page_start": row.page_start,
            "page_end": row.page_end,
            "has_context": bool(row.context_prefix),
        }
        for row in chunk_rows
    ]

    try:
        await asyncio.to_thread(vs.delete_document, doc.id)
        await asyncio.to_thread(vs.add_chunks, chunk_ids, indexed_texts, embeddings, metadatas)
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    await db.refresh(doc)
    return doc, contextualized
