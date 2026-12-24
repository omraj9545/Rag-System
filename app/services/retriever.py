import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from app.schemas import ChatMessage
from app.services.embeddings import EmbeddingService, UpstreamServiceError
from app.services.lexical_store import LexicalStore
from app.services.query_expander import QueryExpanderService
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
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    context_prefix: Optional[str] = None


@dataclass
class RetrievalResult:
    chunks: List[RetrievedChunk]
    retrieved_count: int
    kept_count: int
    embed_ms: float
    retrieve_ms: float
    standalone_query: str = ""
    expanded_queries: List[str] = field(default_factory=list)
    expansion_ms: float = 0.0
    expansion_fallback: bool = False
    hybrid_used: bool = False
    dense_hits: int = 0
    bm25_hits: int = 0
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
        lexical_store: Optional[LexicalStore] = None,
        query_expander: Optional[QueryExpanderService] = None,
        reranker_service: Optional[RerankerService] = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()
        self.lexical_store = lexical_store or LexicalStore()
        self.query_expander = query_expander or QueryExpanderService()
        self.reranker_service = reranker_service or RerankerService()

    async def retrieve(
        self,
        query: str,
        db: Optional[AsyncSession] = None,
        top_k: int = 5,
        min_score: float = 0.0,
        document_ids: Optional[List[str]] = None,
        history: Optional[List[ChatMessage]] = None,
        use_hybrid: Optional[bool] = None,
        use_query_expansion: Optional[bool] = None,
        use_rerank: Optional[bool] = None,
        candidate_k: Optional[int] = None,
    ) -> RetrievalResult:
        hybrid_active = (
            (settings.hybrid_search_enabled if use_hybrid is None else use_hybrid)
            and db is not None
        )
        expand_active = (
            settings.query_expansion_enabled
            if use_query_expansion is None
            else use_query_expansion
        )
        rerank_active = settings.rerank_enabled if use_rerank is None else use_rerank
        recall_k = (
            max(top_k, candidate_k or settings.rerank_candidates)
            if (rerank_active or hybrid_active or expand_active)
            else top_k
        )

        # 1. Query expansion (follow-up rewrite + search variants)
        if expand_active:
            expanded = await self.query_expander.expand(query, history=history)
            standalone_query = expanded.standalone_query
            query_list = expanded.queries or [query]
            expansion_ms = expanded.expansion_ms
            expansion_fallback = expanded.fallback
        else:
            standalone_query = query
            query_list = [query]
            expansion_ms = 0.0
            expansion_fallback = False

        # 2. Batch-embed all query variants in ONE API call
        t0 = time.perf_counter()
        if len(query_list) == 1:
            query_embeddings = [await self.embedding_service.embed(query_list[0])]
        else:
            query_embeddings = await self.embedding_service.embed_batch(query_list)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Dense + BM25 retrieval across all variants, fused via RRF
        t1 = time.perf_counter()
        rrf_k = max(1, settings.rrf_k)
        dense_weight = settings.dense_weight if hybrid_active else 1.0
        bm25_weight = settings.bm25_weight if hybrid_active else 0.0

        pool: Dict[str, RetrievedChunk] = {}
        dense_hit_ids = set()
        bm25_hit_ids = set()

        for q_text, q_emb in zip(query_list, query_embeddings):
            dense_hits = await asyncio.to_thread(
                self.vector_store.query,
                q_emb,
                recall_k,
                document_ids,
            )
            for rank, hit in enumerate(dense_hits, start=1):
                cid = hit["id"]
                dense_hit_ids.add(cid)
                vec_score = float(hit["score"])
                meta = hit["metadata"] or {}
                existing = pool.get(cid)
                if existing is None:
                    existing = RetrievedChunk(
                        chunk_id=cid,
                        document_id=str(meta.get("document_id", "")),
                        chunk_index=int(meta.get("chunk_index", 0)),
                        page_start=int(meta.get("page_start", 1)),
                        page_end=int(meta.get("page_end", meta.get("page_start", 1))),
                        score=vec_score,
                        vector_score=vec_score,
                        rrf_score=0.0,
                        text=hit["text"],
                    )
                    pool[cid] = existing
                else:
                    if existing.vector_score is None or vec_score > existing.vector_score:
                        existing.vector_score = vec_score
                existing.rrf_score = (existing.rrf_score or 0.0) + (dense_weight / (rrf_k + rank))

            if hybrid_active:
                bm25_hits = await self.lexical_store.search(
                    db=db,
                    query=q_text,
                    top_k=recall_k,
                    document_ids=document_ids,
                )
                for rank, hit in enumerate(bm25_hits, start=1):
                    cid = hit["id"]
                    bm25_hit_ids.add(cid)
                    b_score = float(hit["bm25_score"])
                    meta = hit["metadata"] or {}
                    existing = pool.get(cid)
                    if existing is None:
                        existing = RetrievedChunk(
                            chunk_id=cid,
                            document_id=str(meta.get("document_id", "")),
                            chunk_index=int(meta.get("chunk_index", 0)),
                            page_start=int(meta.get("page_start", 1)),
                            page_end=int(meta.get("page_end", meta.get("page_start", 1))),
                            score=0.0,
                            bm25_score=b_score,
                            rrf_score=0.0,
                            context_prefix=hit.get("context_prefix"),
                            text=hit["text"],
                        )
                        pool[cid] = existing
                    else:
                        if existing.bm25_score is None or b_score > existing.bm25_score:
                            existing.bm25_score = b_score
                        if hit.get("context_prefix") and not existing.context_prefix:
                            existing.context_prefix = hit["context_prefix"]
                    existing.rrf_score = (existing.rrf_score or 0.0) + (bm25_weight / (rrf_k + rank))

        retrieve_ms = (time.perf_counter() - t1) * 1000.0

        # Sort candidates by RRF (or raw cosine for single-query dense-only)
        use_rrf_score = hybrid_active or len(query_list) > 1
        max_possible_rrf = ((dense_weight + bm25_weight) / (rrf_k + 1)) * len(query_list)
        candidates = list(pool.values())
        if use_rrf_score:
            candidates.sort(key=lambda c: c.rrf_score or 0.0, reverse=True)
            for c in candidates:
                c.score = min(1.0, (c.rrf_score or 0.0) / max_possible_rrf) if max_possible_rrf > 0 else 0.0
        else:
            candidates.sort(key=lambda c: c.vector_score or 0.0, reverse=True)
            for c in candidates:
                c.score = c.vector_score or 0.0

        candidates = candidates[:recall_k]
        total_retrieved = len(pool)

        # 4. Optional cross-encoder reranking against standalone_query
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
                    query=standalone_query,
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
                logger.warning("Rerank failed (%s); falling back to fused/vector order.", exc)
                rerank_fallback = True
                candidates = candidates[:top_k]
        else:
            candidates = candidates[:top_k]

        if reranked:
            kept = [c for c in candidates if c.score >= min_score]
        elif not hybrid_active:
            kept = [c for c in candidates if (c.vector_score or 0.0) >= min_score]
        else:
            # Hybrid without rerank: avoid letting pure rank-based RRF lift an
            # orthogonal dense-only hit past min_score when BM25 found no match.
            kept = [
                c for c in candidates
                if (c.vector_score or 0.0) >= min_score
                or (c.bm25_score is not None and c.bm25_score > 0.0)
            ]

        return RetrievalResult(
            chunks=kept,
            retrieved_count=total_retrieved,
            kept_count=len(kept),
            embed_ms=round(embed_ms, 1),
            retrieve_ms=round(retrieve_ms, 1),
            standalone_query=standalone_query,
            expanded_queries=query_list,
            expansion_ms=expansion_ms,
            expansion_fallback=expansion_fallback,
            hybrid_used=hybrid_active,
            dense_hits=len(dense_hit_ids),
            bm25_hits=len(bm25_hit_ids),
            rerank_ms=round(rerank_ms, 1),
            reranked=reranked,
            rerank_model=rerank_model if (reranked or rerank_fallback) else None,
            rerank_candidates=rerank_candidates_sent,
            rerank_fallback=rerank_fallback,
        )
