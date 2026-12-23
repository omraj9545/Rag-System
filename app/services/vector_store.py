from typing import Dict, List, Optional
import chromadb
from app.config import settings


class VectorStore:
    _client = None
    _collection = None
    _persist_dir = None
    _collection_name = None

    def __init__(self):
        if (
            VectorStore._client is None
            or VectorStore._persist_dir != settings.chroma_persist_dir
            or VectorStore._collection_name != settings.chroma_collection
        ):
            VectorStore._client = chromadb.PersistentClient(
                path=settings.chroma_persist_dir
            )
            VectorStore._collection = VectorStore._client.get_or_create_collection(
                name=settings.chroma_collection,
                metadata={"hnsw:space": "cosine"},
            )
            VectorStore._persist_dir = settings.chroma_persist_dir
            VectorStore._collection_name = settings.chroma_collection

    @classmethod
    def reset(cls) -> None:
        """Reset cached client/collection (used by isolated tests)."""
        cls._client = None
        cls._collection = None
        cls._persist_dir = None
        cls._collection_name = None

    def add_chunks(
        self,
        chunk_ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict],
    ) -> None:
        if not chunk_ids:
            return
        self._collection.add(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        document_ids: Optional[List[str]] = None,
    ) -> List[Dict]:
        where_filter = None
        if document_ids:
            unique_ids = list(dict.fromkeys(document_ids))
            if len(unique_ids) == 1:
                where_filter = {"document_id": unique_ids[0]}
            else:
                where_filter = {"document_id": {"$in": unique_ids}}

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        if not results or not results.get("ids") or not results["ids"][0]:
            return []

        ids = results["ids"][0]
        chunks: List[Dict] = []
        for i, chunk_id in enumerate(ids):
            distance = results["distances"][0][i]
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            chunks.append(
                {
                    "id": chunk_id,
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": score,
                }
            )
        return chunks

    def delete_document(self, document_id: str) -> None:
        results = self._collection.get(where={"document_id": document_id})
        if results and results.get("ids"):
            self._collection.delete(ids=results["ids"])
