import re
from typing import Dict, List, Optional, Tuple
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
MAX_QUERY_TERMS = 24


def build_fts_query(raw_query: str) -> str:
    """Escape arbitrary user text into a safe SQLite FTS5 OR query."""
    tokens = TOKEN_PATTERN.findall(raw_query or "")
    seen = set()
    cleaned: List[str] = []
    for tok in tokens:
        tok = tok.strip("._+-")
        if not tok:
            continue
        key = tok.lower()
        if key in seen:
            continue
        seen.add(key)
        escaped = tok.replace('"', '""')
        cleaned.append(f'"{escaped}"')
        if len(cleaned) >= MAX_QUERY_TERMS:
            break
    return " OR ".join(cleaned)


class LexicalStore:
    """SQLite FTS5 BM25 lexical store sharing the app's SQLite database."""

    async def add_chunks(
        self,
        db: AsyncSession,
        rows: List[Tuple[str, str, str]],
    ) -> None:
        """Insert (chunk_id, document_id, indexed_content) entries inside current transaction."""
        if not rows:
            return
        await db.execute(
            text(
                "INSERT INTO document_chunks_fts (chunk_id, document_id, content) "
                "VALUES (:chunk_id, :document_id, :content)"
            ),
            [
                {"chunk_id": cid, "document_id": did, "content": content}
                for cid, did, content in rows
            ],
        )

    async def delete_document(self, db: AsyncSession, document_id: str) -> None:
        await db.execute(
            text("DELETE FROM document_chunks_fts WHERE document_id = :doc_id"),
            {"doc_id": document_id},
        )

    async def search(
        self,
        db: AsyncSession,
        query: str,
        top_k: int = 20,
        document_ids: Optional[List[str]] = None,
    ) -> List[Dict]:
        fts_query = build_fts_query(query)
        if not fts_query:
            return []

        params: Dict = {"fts_query": fts_query, "limit": max(1, top_k)}
        doc_clause = ""
        if document_ids:
            unique_ids = list(dict.fromkeys(document_ids))
            placeholders = ", ".join(f":doc_{i}" for i in range(len(unique_ids)))
            doc_clause = f"AND f.document_id IN ({placeholders})"
            for i, did in enumerate(unique_ids):
                params[f"doc_{i}"] = did

        sql = text(
            f"""
            SELECT f.chunk_id, f.document_id, c.text, c.context_prefix,
                   c.chunk_index, c.page_start, c.page_end,
                   bm25(document_chunks_fts) AS raw_bm25
            FROM document_chunks_fts f
            JOIN document_chunks c ON c.id = f.chunk_id
            WHERE document_chunks_fts MATCH :fts_query
              {doc_clause}
            ORDER BY raw_bm25 ASC
            LIMIT :limit
            """
        )

        result = await db.execute(sql, params)
        hits: List[Dict] = []
        for row in result.fetchall():
            # SQLite FTS5 bm25() is negative (lower = better match)
            bm25_score = max(0.0, -float(row.raw_bm25))
            hits.append(
                {
                    "id": row.chunk_id,
                    "text": row.text,
                    "context_prefix": row.context_prefix,
                    "bm25_score": bm25_score,
                    "metadata": {
                        "document_id": row.document_id,
                        "chunk_index": row.chunk_index,
                        "page_start": row.page_start,
                        "page_end": row.page_end,
                    },
                }
            )
        return hits
