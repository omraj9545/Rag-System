import time
from typing import Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from app.models import Document
from app.schemas import (
    ChatMessage,
    PipelineTrace,
    RAGQueryResponse,
    SourceChunk,
)
from app.services.llm import LLMService
from app.services.retriever import RetrieverService

RAG_SYSTEM_PROMPT = """You are a grounded Retrieval-Augmented Generation (RAG) assistant.
Answer the user's question using ONLY the retrieved context sources provided below.
Cite supporting sources inline using bracketed numbers like [1] or [2].
If the retrieved context does not contain enough information to answer the question, state that clearly and do not speculate or use outside knowledge.
Be concise, accurate, and clear."""

NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in your indexed documents "
    "to answer that question. Try uploading relevant documents, adjusting "
    "the similarity threshold, or rephrasing your question."
)


def _format_pages(page_start: int, page_end: int) -> str:
    return f"p. {page_start}" if page_start == page_end else f"pp. {page_start}-{page_end}"


class RAGService:
    def __init__(
        self,
        retriever: Optional[RetrieverService] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.retriever = retriever or RetrieverService()
        self.provider = provider
        self.model = model

    async def query(
        self,
        question: str,
        db: AsyncSession,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5,
        min_score: float = 0.0,
        use_rerank: Optional[bool] = None,
        candidate_k: Optional[int] = None,
        history: Optional[List[ChatMessage]] = None,
    ) -> RAGQueryResponse:
        total_start = time.perf_counter()

        # 1. Retrieve (and optionally rerank) relevant chunks
        retrieval = await self.retriever.retrieve(
            query=question,
            top_k=top_k,
            min_score=min_score,
            document_ids=document_ids,
            use_rerank=use_rerank,
            candidate_k=candidate_k,
        )

        # 2. Enrich chunks with document metadata in a single query (no N+1)
        doc_ids = list({c.document_id for c in retrieval.chunks if c.document_id})
        doc_map: Dict[str, Document] = {}
        if doc_ids:
            result = await db.execute(
                select(Document).where(Document.id.in_(doc_ids))
            )
            doc_map = {d.id: d for d in result.scalars().all()}

        # 3. Assemble sources within context character budget
        sources: List[SourceChunk] = []
        context_blocks: List[str] = []
        context_chars = 0

        for chunk in retrieval.chunks:
            doc = doc_map.get(chunk.document_id)
            if not doc:
                continue

            citation_id = len(sources) + 1
            page_label = _format_pages(chunk.page_start, chunk.page_end)
            block = (
                f"[{citation_id}] Document: {doc.title} ({doc.filename}) | "
                f"{page_label} | Chunk {chunk.chunk_index} | Score: {chunk.score:.3f}\n"
                f"{chunk.text}"
            )
            if context_blocks and context_chars + len(block) > settings.max_context_chars:
                break

            context_blocks.append(block)
            context_chars += len(block)
            sources.append(
                SourceChunk(
                    citation_id=citation_id,
                    chunk_id=chunk.chunk_id,
                    document_id=doc.id,
                    document_title=doc.title,
                    filename=doc.filename,
                    chunk_index=chunk.chunk_index,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    score=round(chunk.score, 4),
                    vector_score=round(chunk.vector_score, 4),
                    rerank_score=round(chunk.rerank_score, 4) if chunk.rerank_score is not None else None,
                    text=chunk.text,
                )
            )

        # 4. Short-circuit cleanly when no grounded context passed filtering
        if not sources:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            trace = PipelineTrace(
                query=question,
                document_filter=document_ids,
                top_k=top_k,
                min_score=min_score,
                retrieved_count=retrieval.retrieved_count,
                kept_count=0,
                context_chars=0,
                embed_ms=retrieval.embed_ms,
                retrieve_ms=retrieval.retrieve_ms,
                rerank_ms=retrieval.rerank_ms,
                generate_ms=0.0,
                total_ms=round(total_ms, 1),
                reranked=retrieval.reranked,
                rerank_model=retrieval.rerank_model,
                rerank_candidates=retrieval.rerank_candidates,
                rerank_fallback=retrieval.rerank_fallback,
                provider=None,
                model=None,
            )
            return RAGQueryResponse(
                question=question,
                answer=NO_CONTEXT_MESSAGE,
                grounded=False,
                sources=[],
                trace=trace,
            )

        # 5. Build augmented prompt (including bounded conversation history)
        context_text = "\n\n".join(context_blocks)
        history_block = ""
        if history:
            recent = history[-settings.max_history_messages:]
            lines = [f"{m.role.capitalize()}: {m.content}" for m in recent]
            history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

        user_prompt = (
            f"{history_block}"
            f"Retrieved context sources:\n{context_text}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the retrieved sources above and cite them as [1], [2], etc.:"
        )

        # 6. Generate answer via configured LLM
        llm = LLMService(provider=self.provider, model=self.model)
        gen_start = time.perf_counter()
        answer = await llm.complete(RAG_SYSTEM_PROMPT, user_prompt)
        generate_ms = (time.perf_counter() - gen_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        trace = PipelineTrace(
            query=question,
            document_filter=document_ids,
            top_k=top_k,
            min_score=min_score,
            retrieved_count=retrieval.retrieved_count,
            kept_count=len(sources),
            context_chars=context_chars,
            embed_ms=retrieval.embed_ms,
            retrieve_ms=retrieval.retrieve_ms,
            rerank_ms=retrieval.rerank_ms,
            generate_ms=round(generate_ms, 1),
            total_ms=round(total_ms, 1),
            reranked=retrieval.reranked,
            rerank_model=retrieval.rerank_model,
            rerank_candidates=retrieval.rerank_candidates,
            rerank_fallback=retrieval.rerank_fallback,
            provider=llm.provider,
            model=llm.model,
        )

        return RAGQueryResponse(
            question=question,
            answer=answer,
            grounded=True,
            sources=sources,
            trace=trace,
        )
