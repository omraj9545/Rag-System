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
    created_at: datetime


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    title: str
    num_pages: int
    num_chunks: int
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
    text: str


class PipelineTrace(BaseModel):
    query: str
    document_filter: Optional[List[str]] = None
    top_k: int
    min_score: float
    retrieved_count: int
    kept_count: int
    context_chars: int
    embed_ms: float
    retrieve_ms: float
    generate_ms: float
    total_ms: float
    provider: Optional[str] = None
    model: Optional[str] = None


class RAGQueryResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    sources: List[SourceChunk]
    trace: PipelineTrace
