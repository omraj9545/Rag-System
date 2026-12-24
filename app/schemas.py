from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    author: Optional[str] = None
    filename: str
    num_pages: int
    num_chunks: int
    contextualized: bool = False
    created_at: datetime


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    title: str
    num_pages: int
    num_chunks: int
    contextualized: bool = False
    status: str = "indexed"


class DeleteResponse(BaseModel):
    deleted: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    document_ids: Optional[List[str]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    use_hybrid: Optional[bool] = None
    use_query_expansion: Optional[bool] = None
    use_rerank: Optional[bool] = None
    candidate_k: Optional[int] = Field(default=None, ge=1, le=50)
    history: List[ChatMessage] = Field(default_factory=list)


class SourceChunk(BaseModel):
    citation_id: int
    chunk_id: str
    document_id: str
    document_title: str
    filename: str
    chunk_index: int
    page_start: int
    page_end: int
    score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    context_prefix: Optional[str] = None
    text: str


class PipelineTrace(BaseModel):
    query: str
    standalone_query: Optional[str] = None
    expanded_queries: List[str] = Field(default_factory=list)
    expansion_ms: float = 0.0
    expansion_fallback: bool = False
    hybrid_used: bool = False
    dense_hits: int = 0
    bm25_hits: int = 0
    document_filter: Optional[List[str]] = None
    top_k: int
    min_score: float
    retrieved_count: int
    kept_count: int
    context_chars: int
    embed_ms: float
    retrieve_ms: float
    rerank_ms: float = 0.0
    generate_ms: float
    total_ms: float
    reranked: bool = False
    rerank_model: Optional[str] = None
    rerank_candidates: int = 0
    rerank_fallback: bool = False
    provider: Optional[str] = None
    model: Optional[str] = None


class RAGQueryResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    sources: List[SourceChunk]
    trace: PipelineTrace
