from typing import AsyncGenerator
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from app.config import settings
from app.models import Base

engine = create_async_engine(settings.database_url, echo=False)


@event.listens_for(engine.sync_engine, "connect")
def _enable_sqlite_fks(dbapi_connection, _connection_record):
    if settings.database_url.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


def ensure_schema_sync(sync_conn) -> None:
    """Create ORM tables, migrate context_prefix column, and ensure/backfill FTS5 index."""
    Base.metadata.create_all(sync_conn)

    if not sync_conn.dialect.name.startswith("sqlite"):
        return

    # 1. Safe additive migration for context_prefix column on existing DBs
    cols = {
        row[1]
        for row in sync_conn.execute(text("PRAGMA table_info(document_chunks)")).fetchall()
    }
    if "context_prefix" not in cols:
        sync_conn.execute(text("ALTER TABLE document_chunks ADD COLUMN context_prefix TEXT"))

    # 2. Ensure SQLite FTS5 virtual table for BM25 lexical search
    sync_conn.execute(
        text(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
                chunk_id UNINDEXED,
                document_id UNINDEXED,
                content,
                tokenize = 'porter unicode61'
            )
            """
        )
    )

    # 3. Backfill any existing chunks missing from the FTS5 index
    sync_conn.execute(
        text(
            """
            INSERT INTO document_chunks_fts (chunk_id, document_id, content)
            SELECT c.id, c.document_id,
                   CASE
                       WHEN c.context_prefix IS NOT NULL AND TRIM(c.context_prefix) != ''
                       THEN c.context_prefix || char(10) || char(10) || c.text
                       ELSE c.text
                   END
            FROM document_chunks c
            WHERE NOT EXISTS (
                SELECT 1 FROM document_chunks_fts f WHERE f.chunk_id = c.id
            )
            """
        )
    )


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(ensure_schema_sync)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
