import asyncio
import logging
import time
from dataclasses import dataclass
from typing import List, Optional
from app.config import settings
from app.services.embeddings import EmbeddingService, UpstreamServiceError
from app.services.reranker import RerankerService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    chunk_index: int
    page_start: int
    page_end: int
    score: float
    text: str
    vector_score: float
    rerank_score: Optional[float] = None


@dataclass
class RetrievalResult:
    chunks: List[RetrievedChunk]
    retrieved_count: int
    kept_count: int
    embed_ms: float
    retrieve_ms: float
    rerank_ms: float = 0.0
    reranked: bool = False
    rerank_model: Optional[str] = None
    rerank_candidates: int = 0
    rerank_fallback: bool = False


class RetrieverService:
    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
        reranker_service: Optional[RerankerService] = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()
        self.reranker_service = reranker_service or RerankerService()

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
        document_ids: Optional[List[str]] = None,
        use_rerank: Optional[bool] = None,
        candidate_k: Optional[int] = None,
    ) -> RetrievalResult:
        rerank_active = settings.rerank_enabled if use_rerank is None else use_rerank
        recall_k = max(top_k, candidate_k or settings.rerank_candidates) if rerank_active else top_k

        t0 = time.perf_counter()
        query_embedding = await self.embedding_service.embed(query)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        raw_hits = await asyncio.to_thread(
            self.vector_store.query,
            query_embedding,
            recall_k,
            document_ids,
        )
        retrieve_ms = (time.perf_counter() - t1) * 1000.0

        candidates: List[RetrievedChunk] = []
        for hit in raw_hits:
            vec_score = float(hit["score"])
            meta = hit["metadata"] or {}
            candidates.append(
                RetrievedChunk(
                    chunk_id=hit["id"],
                    document_id=str(meta.get("document_id", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    page_start=int(meta.get("page_start", 1)),
                    page_end=int(meta.get("page_end", meta.get("page_start", 1))),
                    score=vec_score,
                    vector_score=vec_score,
                    rerank_score=None,
                    text=hit["text"],
                )
            )

        rerank_ms = 0.0
        reranked = False
        rerank_model: Optional[str] = None
        rerank_candidates_sent = 0
        rerank_fallback = False

        if rerank_active and len(candidates) > 1:
            rerank_candidates_sent = len(candidates)
            rerank_model = self.reranker_service.model
            t2 = time.perf_counter()
            try:
                ranked = await self.reranker_service.rerank(
                    query=query,
                    documents=[c.text for c in candidates],
                    top_n=top_k,
                )
                rerank_ms = (time.perf_counter() - t2) * 1000.0
                reordered: List[RetrievedChunk] = []
                for item in ranked:
                    if 0 <= item.index < len(candidates):
                        chunk = candidates[item.index]
                        chunk.rerank_score = item.relevance_score
                        chunk.score = item.relevance_score
                        reordered.append(chunk)
                candidates = reordered
                reranked = True
            except (UpstreamServiceError, ValueError) as exc:
                rerank_ms = (time.perf_counter() - t2) * 1000.0
                if not settings.rerank_fallback_on_error:
                    raise
                logger.warning("Rerank failed (%s); falling back to vector order.", exc)
                rerank_fallback = True
                candidates = candidates[:top_k]
        else:
            candidates = candidates[:top_k]

        kept = [c for c in candidates if c.score >= min_score]

        return RetrievalResult(
            chunks=kept,
            retrieved_count=len(raw_hits),
            kept_count=len(kept),
            embed_ms=round(embed_ms, 1),
            retrieve_ms=round(retrieve_ms, 1),
            rerank_ms=round(rerank_ms, 1),
            reranked=reranked,
            rerank_model=rerank_model if (reranked or rerank_fallback) else None,
            rerank_candidates=rerank_candidates_sent,
            rerank_fallback=rerank_fallback,
        )
