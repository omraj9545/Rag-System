import asyncio
import logging
import os
import uuid
from typing import List, Set
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from app.database import get_db
from app.models import Chunk, Document
from app.schemas import DeleteResponse, DocumentResponse, UploadResponse
from app.services.embeddings import UpstreamServiceError
from app.services.ingestion import ingest_document, reindex_document
from app.services.lexical_store import LexicalStore
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter()

UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB


async def _contextualized_doc_ids(db: AsyncSession) -> Set[str]:
    result = await db.execute(
        select(Chunk.document_id)
        .where(Chunk.context_prefix.is_not(None), func.trim(Chunk.context_prefix) != "")
        .group_by(Chunk.document_id)
    )
    return set(result.scalars().all())


def _to_document_response(doc: Document, ctx_ids: Set[str]) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        title=doc.title,
        author=doc.author,
        filename=doc.filename,
        num_pages=doc.num_pages,
        num_chunks=doc.num_chunks,
        contextualized=doc.id in ctx_ids,
        created_at=doc.created_at,
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    original_filename = os.path.basename(file.filename or "").strip()
    if not original_filename or not original_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    os.makedirs(settings.upload_dir, exist_ok=True)
    stored_name = f"{uuid.uuid4()}.pdf"
    save_path = os.path.join(settings.upload_dir, stored_name)

    total_bytes = 0
    first_chunk = True
    try:
        with open(save_path, "wb") as out:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                if first_chunk:
                    if not chunk.startswith(b"%PDF-"):
                        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")
                    first_chunk = False
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum size of {settings.max_upload_mb} MB.",
                    )
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

        doc, contextualized = await ingest_document(save_path, original_filename, db)
        return UploadResponse(
            document_id=doc.id,
            filename=doc.filename,
            title=doc.title,
            num_pages=doc.num_pages,
            num_chunks=doc.num_chunks,
            contextualized=contextualized,
        )
    except HTTPException:
        _safe_remove(save_path)
        raise
    except ValueError as exc:
        _safe_remove(save_path)
        msg = str(exc)
        status = 503 if "API_KEY" in msg else 422
        raise HTTPException(status_code=status, detail=msg) from None
    except UpstreamServiceError:
        _safe_remove(save_path)
        raise
    except Exception:
        _safe_remove(save_path)
        logger.exception("Document ingestion failed for %s", original_filename)
        raise HTTPException(status_code=500, detail="Document ingestion failed.") from None


@router.get("/", response_model=List[DocumentResponse])
async def list_documents(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).order_by(Document.created_at.desc()))
    docs = list(result.scalars().all())
    ctx_ids = await _contextualized_doc_ids(db) if docs else set()
    return [_to_document_response(d, ctx_ids) for d in docs]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str, db: AsyncSession = Depends(get_db)):
    doc = await db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    ctx_ids = await _contextualized_doc_ids(db)
    return _to_document_response(doc, ctx_ids)


@router.post("/{document_id}/reindex", response_model=UploadResponse)
async def reindex_existing_document(document_id: str, db: AsyncSession = Depends(get_db)):
    try:
        doc, contextualized = await reindex_document(document_id, db)
        return UploadResponse(
            document_id=doc.id,
            filename=doc.filename,
            title=doc.title,
            num_pages=doc.num_pages,
            num_chunks=doc.num_chunks,
            contextualized=contextualized,
            status="reindexed",
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValueError as exc:
        msg = str(exc)
        status = 503 if "API_KEY" in msg else 422
        raise HTTPException(status_code=status, detail=msg) from None
    except UpstreamServiceError:
        raise
    except Exception:
        logger.exception("Document re-indexing failed for %s", document_id)
        raise HTTPException(status_code=500, detail="Document re-indexing failed.") from None


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str, db: AsyncSession = Depends(get_db)):
    doc = await db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    if doc.file_path:
        _safe_remove(doc.file_path)

    vs = VectorStore()
    try:
        await asyncio.to_thread(vs.delete_document, document_id)
    except Exception as exc:
        logger.warning("Failed to delete vectors for document %s: %s", document_id, exc)

    await LexicalStore().delete_document(db, document_id)
    await db.delete(doc)
    await db.commit()
    return DeleteResponse(deleted=document_id)


def _safe_remove(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError as exc:
        logger.warning("Failed to remove file %s: %s", path, exc)
