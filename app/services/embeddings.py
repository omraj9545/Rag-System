import asyncio
from typing import List
import httpx
from app.config import settings

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 384
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class UpstreamServiceError(RuntimeError):
    """Sanitized upstream API error that never exposes credentials or request URLs."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class EmbeddingService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _require_api_key(self) -> str:
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set in environment or config.")
        return settings.gemini_api_key

    async def _post_with_retry(self, url: str, payload: dict, api_key: str, timeout: float) -> dict:
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        retries = 3
        backoff = 1.0
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(retries):
                try:
                    response = await client.post(url, headers=headers, json=payload)
                    response.raise_for_status()
                    return response.json()
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if status in RETRYABLE_STATUS_CODES and attempt < retries - 1:
                        await asyncio.sleep(backoff)
                        backoff *= 2.0
                        continue
                    msg = _extract_error_message(exc.response)
                    raise UpstreamServiceError(
                        f"Embedding API returned HTTP {status}: {msg}",
                        status_code=429 if status == 429 else 502,
                    ) from None
                except (httpx.ConnectError, httpx.TimeoutException):
                    if attempt < retries - 1:
                        await asyncio.sleep(backoff)
                        backoff *= 2.0
                        continue
                    raise UpstreamServiceError(
                        "Failed to connect to the embedding API.",
                        status_code=503,
                    ) from None
        raise UpstreamServiceError("Embedding API request failed after retries.", status_code=502)

    async def embed(self, text: str) -> List[float]:
        api_key = self._require_api_key()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:embedContent"
        payload = {
            "model": f"models/{EMBEDDING_MODEL}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": EMBEDDING_DIMENSIONS,
        }
        data = await self._post_with_retry(url, payload, api_key, timeout=30.0)
        return data["embedding"]["values"]

    async def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        if not texts:
            return []
        api_key = self._require_api_key()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:batchEmbedContents"
        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            payload = {
                "requests": [
                    {
                        "model": f"models/{EMBEDDING_MODEL}",
                        "content": {"parts": [{"text": t}]},
                        "outputDimensionality": EMBEDDING_DIMENSIONS,
                    }
                    for t in batch_texts
                ]
            }
            data = await self._post_with_retry(url, payload, api_key, timeout=60.0)
            for emb in data.get("embeddings", []):
                all_embeddings.append(emb["values"])
        return all_embeddings


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    except Exception:
        pass
    return (response.text or "Unknown error")[:300]
