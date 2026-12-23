from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "openrouter"
    llm_model: str = "qwen/qwen-2.5-72b-instruct"
    ollama_host: str = "http://localhost:11434"
    openrouter_referer: str = "http://localhost:8501"
    openrouter_app_title: str = "RAG AI Assistant"

    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str = "document_chunks"
    upload_dir: str = "./uploads"
    database_url: str = "sqlite+aiosqlite:///./papers.db"

    chunk_size: int = 512
    chunk_overlap: int = 64
    max_upload_mb: int = 25
    default_top_k: int = 5
    min_similarity_score: float = 0.0
    rerank_enabled: bool = True
    rerank_model: str = "cohere/rerank-5-fast"
    rerank_candidates: int = 20
    rerank_fallback_on_error: bool = True
    max_context_chars: int = 12000
    max_history_messages: int = 6
    allowed_origins: str = "http://127.0.0.1:8501,http://localhost:8501"

    groq_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    qwen_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None

    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


settings = Settings()
