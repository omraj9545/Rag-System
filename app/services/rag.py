import time
from typing import Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from app.models import Chunk, Document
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
        use_hybrid: Optional[bool] = None,
        use_query_expansion: Optional[bool] = None,
        use_rerank: Optional[bool] = None,
        candidate_k: Optional[int] = None,
        history: Optional[List[ChatMessage]] = None,
    ) -> RAGQueryResponse:
        total_start = time.perf_counter()

        # 1. Expand query, run hybrid dense+BM25 RRF retrieval, and optionally rerank
        retrieval = await self.retriever.retrieve(
            query=question,
            db=db,
            top_k=top_k,
            min_score=min_score,
            document_ids=document_ids,
            history=history,
            use_hybrid=use_hybrid,
            use_query_expansion=use_query_expansion,
            use_rerank=use_rerank,
            candidate_k=candidate_k,
        )

        # 2. Enrich chunks with Document metadata AND clean raw text/prefix from SQLite
        doc_ids = list({c.document_id for c in retrieval.chunks if c.document_id})
        chunk_ids = [c.chunk_id for c in retrieval.chunks]
        doc_map: Dict[str, Document] = {}
        chunk_map: Dict[str, Chunk] = {}

        if doc_ids:
            doc_res = await db.execute(select(Document).where(Document.id.in_(doc_ids)))
            doc_map = {d.id: d for d in doc_res.scalars().all()}
        if chunk_ids:
            chunk_res = await db.execute(select(Chunk).where(Chunk.id.in_(chunk_ids)))
            chunk_map = {c.id: c for c in chunk_res.scalars().all()}

        # 3. Assemble sources within context character budget
        sources: List[SourceChunk] = []
        context_blocks: List[str] = []
        context_chars = 0

        for hit in retrieval.chunks:
            doc = doc_map.get(hit.document_id)
            if not doc:
                continue

            db_chunk = chunk_map.get(hit.chunk_id)
            raw_text = db_chunk.text if db_chunk else hit.text
            context_prefix = db_chunk.context_prefix if db_chunk else hit.context_prefix

            citation_id = len(sources) + 1
            page_label = _format_pages(hit.page_start, hit.page_end)
            ctx_line = f"Context: {context_prefix}\n" if context_prefix else ""
            block = (
                f"[{citation_id}] Document: {doc.title} ({doc.filename}) | "
                f"{page_label} | Chunk {hit.chunk_index} | Score: {hit.score:.3f}\n"
                f"{ctx_line}{raw_text}"
            )
            if context_blocks and context_chars + len(block) > settings.max_context_chars:
                break

            context_blocks.append(block)
            context_chars += len(block)
            sources.append(
                SourceChunk(
                    citation_id=citation_id,
                    chunk_id=hit.chunk_id,
                    document_id=doc.id,
                    document_title=doc.title,
                    filename=doc.filename,
                    chunk_index=hit.chunk_index,
                    page_start=hit.page_start,
                    page_end=hit.page_end,
                    score=round(hit.score, 4),
                    vector_score=round(hit.vector_score, 4) if hit.vector_score is not None else None,
                    bm25_score=round(hit.bm25_score, 4) if hit.bm25_score is not None else None,
                    rrf_score=round(hit.rrf_score, 6) if hit.rrf_score is not None else None,
                    rerank_score=round(hit.rerank_score, 4) if hit.rerank_score is not None else None,
                    context_prefix=context_prefix,
                    text=raw_text,
                )
            )

        # 4. Short-circuit cleanly when no grounded context passed filtering
        if not sources:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            trace = PipelineTrace(
                query=question,
                standalone_query=retrieval.standalone_query,
                expanded_queries=retrieval.expanded_queries,
                expansion_ms=retrieval.expansion_ms,
                expansion_fallback=retrieval.expansion_fallback,
                hybrid_used=retrieval.hybrid_used,
                dense_hits=retrieval.dense_hits,
                bm25_hits=retrieval.bm25_hits,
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
            standalone_query=retrieval.standalone_query,
            expanded_queries=retrieval.expanded_queries,
            expansion_ms=retrieval.expansion_ms,
            expansion_fallback=retrieval.expansion_fallback,
            hybrid_used=retrieval.hybrid_used,
            dense_hits=retrieval.dense_hits,
            bm25_hits=retrieval.bm25_hits,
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
