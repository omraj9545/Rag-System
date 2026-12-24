from typing import Optional
from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.database import get_db
from app.models import Document
from app.schemas import RAGQueryRequest, RAGQueryResponse
from app.services.rag import RAGService

router = APIRouter()


@router.post("/query", response_model=RAGQueryResponse)
async def query_rag(
    body: RAGQueryRequest,
    db: AsyncSession = Depends(get_db),
    x_llm_provider: Optional[str] = Header(None),
    x_llm_model: Optional[str] = Header(None),
):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    doc_filter = None
    if body.document_ids:
        unique_ids = list(dict.fromkeys(body.document_ids))
        result = await db.execute(
            select(Document.id).where(Document.id.in_(unique_ids))
        )
        found_ids = set(result.scalars().all())
        missing = [doc_id for doc_id in unique_ids if doc_id not in found_ids]
        if missing:
            raise HTTPException(
                status_code=404,
                detail=f"Document(s) not found: {', '.join(missing)}",
            )
        doc_filter = unique_ids

    try:
        rag_service = RAGService(provider=x_llm_provider, model=x_llm_model)
        return await rag_service.query(
            question=question,
            db=db,
            document_ids=doc_filter,
            top_k=body.top_k,
            min_score=body.min_score,
            use_hybrid=body.use_hybrid,
            use_query_expansion=body.use_query_expansion,
            use_rerank=body.use_rerank,
            candidate_k=body.candidate_k,
            history=body.history,
        )
    except ValueError as exc:
        msg = str(exc)
        status = 503 if "API_KEY" in msg else 400
        raise HTTPException(status_code=status, detail=msg) from None
