import asyncio
import time
from dataclasses import dataclass
from typing import List, Optional
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    chunk_index: int
    page_start: int
    page_end: int
    score: float
    text: str


@dataclass
class RetrievalResult:
    chunks: List[RetrievedChunk]
    retrieved_count: int
    kept_count: int
    embed_ms: float
    retrieve_ms: float


class RetrieverService:
    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
        document_ids: Optional[List[str]] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        query_embedding = await self.embedding_service.embed(query)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        raw_hits = await asyncio.to_thread(
            self.vector_store.query,
            query_embedding,
            top_k,
            document_ids,
        )
        retrieve_ms = (time.perf_counter() - t1) * 1000.0

        chunks: List[RetrievedChunk] = []
        for hit in raw_hits:
            score = float(hit["score"])
            if score < min_score:
                continue
            meta = hit["metadata"] or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=hit["id"],
                    document_id=str(meta.get("document_id", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    page_start=int(meta.get("page_start", 1)),
                    page_end=int(meta.get("page_end", meta.get("page_start", 1))),
                    score=score,
                    text=hit["text"],
                )
            )

        return RetrievalResult(
            chunks=chunks,
            retrieved_count=len(raw_hits),
            kept_count=len(chunks),
            embed_ms=round(embed_ms, 1),
            retrieve_ms=round(retrieve_ms, 1),
        )
