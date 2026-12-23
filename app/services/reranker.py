import asyncio
from dataclasses import dataclass
from typing import List, Optional
import httpx
from app.config import settings
from app.services.embeddings import UpstreamServiceError

OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass
class RerankResult:
    index: int
    relevance_score: float


class RerankerService:
    def __init__(self, model: Optional[str] = None):
        self.model = (model or settings.rerank_model).strip()

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: Optional[int] = None,
        timeout: float = 30.0,
        retries: int = 3,
    ) -> List[RerankResult]:
        if not documents:
            return []
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is not set in environment or config.")

        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "HTTP-Referer": settings.openrouter_referer,
            "X-Title": settings.openrouter_app_title,
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
        }
        if top_n is not None:
            payload["top_n"] = max(1, min(top_n, len(documents)))

        backoff = 1.0
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(retries):
                try:
                    response = await client.post(
                        OPENROUTER_RERANK_URL,
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    data = response.json()
                    if isinstance(data, dict) and "error" in data:
                        err = data["error"]
                        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                        raise UpstreamServiceError(
                            f"Rerank API error: {msg}",
                            status_code=502,
                        )
                    raw_results = data.get("results", [])
                    parsed = [
                        RerankResult(
                            index=int(item["index"]),
                            relevance_score=max(0.0, min(1.0, float(item["relevance_score"]))),
                        )
                        for item in raw_results
                    ]
                    parsed.sort(key=lambda r: r.relevance_score, reverse=True)
                    return parsed
                except UpstreamServiceError:
                    raise
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if status in RETRYABLE_STATUS_CODES and attempt < retries - 1:
                        await asyncio.sleep(backoff)
                        backoff *= 2.0
                        continue
                    msg = _extract_error_message(exc.response)
                    raise UpstreamServiceError(
                        f"Rerank API returned HTTP {status}: {msg}",
                        status_code=429 if status == 429 else 502,
                    ) from None
                except (httpx.ConnectError, httpx.TimeoutException):
                    if attempt < retries - 1:
                        await asyncio.sleep(backoff)
                        backoff *= 2.0
                        continue
                    raise UpstreamServiceError(
                        "Failed to connect to the rerank API.",
                        status_code=503,
                    ) from None

        raise UpstreamServiceError("Rerank API request failed after retries.", status_code=502)


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    except Exception:
        pass
    return (response.text or "Unknown error")[:300]
