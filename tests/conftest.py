import math
from typing import List
from unittest.mock import AsyncMock, patch
import fitz
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings
from app.database import ensure_schema_sync, get_db
from app.main import app
from app.services.vector_store import VectorStore


def make_vector(axis: int = 0, dim: int = 384) -> List[float]:
    vec = [0.0] * dim
    vec[axis % dim] = 1.0
    return vec


def make_text_vector(text: str, dim: int = 384) -> List[float]:
    """Deterministic keyword-aware unit vector for offline retrieval tests."""
    lower = text.lower()
    vec = [0.0] * dim
    if "transformer" in lower or "attention" in lower:
        vec[0] += 1.0
    if "neural" in lower or "vision" in lower or "cnn" in lower:
        vec[1] += 1.0
    if "quantum" in lower or "qubit" in lower:
        vec[2] += 1.0
    if not any(vec):
        vec[3] = 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def create_pdf(path, pages: List[str], title: str = "", author: str = "") -> str:
    doc = fitz.open()
    if title or author:
        doc.set_metadata({"title": title, "author": author})
    for page_text in pages:
        page = doc.new_page()
        if page_text:
            page.insert_text((50, 50), page_text)
    doc.save(str(path))
    doc.close()
    return str(path)


@pytest_asyncio.fixture
async def isolated_env(tmp_path):
    """Redirect SQLite, ChromaDB, and uploads to tmp_path so live data is untouched."""
    db_file = tmp_path / "test.db"
    chroma_dir = tmp_path / "chroma_db"
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    test_db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    test_engine = create_async_engine(test_db_url, echo=False)

    @event.listens_for(test_engine.sync_engine, "connect")
    def _enable_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    test_session_maker = async_sessionmaker(test_engine, expire_on_commit=False)

    async with test_engine.begin() as conn:
        await conn.run_sync(ensure_schema_sync)

    async def _override_get_db():
        async with test_session_maker() as session:
            yield session

    orig_upload_dir = settings.upload_dir
    orig_chroma_dir = settings.chroma_persist_dir
    orig_collection = settings.chroma_collection
    orig_db_url = settings.database_url

    settings.upload_dir = str(uploads_dir)
    settings.chroma_persist_dir = str(chroma_dir)
    settings.chroma_collection = "test_document_chunks"
    settings.database_url = test_db_url
    VectorStore.reset()
    app.dependency_overrides[get_db] = _override_get_db

    try:
        yield {
            "tmp_path": tmp_path,
            "uploads_dir": uploads_dir,
            "chroma_dir": chroma_dir,
            "db_file": db_file,
            "session_maker": test_session_maker,
        }
    finally:
        app.dependency_overrides.clear()
        VectorStore.reset()
        settings.upload_dir = orig_upload_dir
        settings.chroma_persist_dir = orig_chroma_dir
        settings.chroma_collection = orig_collection
        settings.database_url = orig_db_url
        await test_engine.dispose()


@pytest_asyncio.fixture
async def client(isolated_env):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.fixture
def mock_embeddings():
    async def _embed(text: str):
        return make_text_vector(text)

    async def _embed_batch(texts: List[str], batch_size: int = 100):
        return [make_text_vector(t) for t in texts]

    with patch("app.services.embeddings.EmbeddingService.embed", new_callable=AsyncMock, side_effect=_embed) as m_emb, \
         patch("app.services.embeddings.EmbeddingService.embed_batch", new_callable=AsyncMock, side_effect=_embed_batch) as m_batch, \
         patch("app.services.contextualizer.ContextualizerService.contextualize_chunks", new_callable=AsyncMock, side_effect=lambda title, filename, chunks: [f"From {title}." for _ in chunks]), \
         patch("app.services.query_expander.QueryExpanderService.expand", new_callable=AsyncMock, side_effect=lambda q, history=None, max_variants=None: __import__("app.services.query_expander", fromlist=["ExpandedQueries"]).ExpandedQueries(standalone_query=q, queries=[q], expanded=False, expansion_ms=0.0, fallback=False)):
        yield m_emb, m_batch
