import asyncio
from typing import Dict, Optional
import httpx
from app.config import settings
from app.services.embeddings import UpstreamServiceError

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

DEFAULT_MODELS = {
    "openrouter": "qwen/qwen-2.5-72b-instruct",
    "gemini": "gemini-2.5-flash-lite",
    "qwen": "qwen-plus",
    "groq": "llama-3.3-70b-specdec",
    "ollama": "qwen3:8b",
}


class LLMService:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.provider = (provider or settings.llm_provider).strip().lower()
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

        if model and model.strip():
            self.model = model.strip()
        elif self.provider == settings.llm_provider.strip().lower():
            self.model = settings.llm_model
        else:
            self.model = DEFAULT_MODELS[self.provider]

    async def _post_with_retry(
        self,
        url: str,
        payload: dict,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 45.0,
        retries: int = 3,
    ) -> dict:
        backoff = 1.0
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(retries):
                try:
                    response = await client.post(url, headers=headers, json=payload)
                    response.raise_for_status()
                    data = response.json()
                    if isinstance(data, dict) and "error" in data:
                        err = data["error"]
                        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                        raise UpstreamServiceError(
                            f"LLM provider '{self.provider}' error: {msg}",
                            status_code=502,
                        )
                    return data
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
                        f"LLM provider '{self.provider}' returned HTTP {status}: {msg}",
                        status_code=429 if status == 429 else 502,
                    ) from None
                except (httpx.ConnectError, httpx.TimeoutException):
                    if attempt < retries - 1:
                        await asyncio.sleep(backoff)
                        backoff *= 2.0
                        continue
                    raise UpstreamServiceError(
                        f"Failed to connect to LLM provider '{self.provider}'.",
                        status_code=503,
                    ) from None
        raise UpstreamServiceError(
            f"LLM provider '{self.provider}' failed after retries.",
            status_code=502,
        )

    async def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        if self.provider == "openrouter":
            if not settings.openrouter_api_key:
                raise ValueError("OPENROUTER_API_KEY is not set in environment or config.")
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "HTTP-Referer": settings.openrouter_referer,
                "X-Title": settings.openrouter_app_title,
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
            }
            data = await self._post_with_retry(url, payload, headers=headers)
            return data["choices"][0]["message"]["content"]

        if self.provider == "ollama":
            url = f"{settings.ollama_host.rstrip('/')}/api/chat"
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"num_predict": max_tokens},
            }
            data = await self._post_with_retry(url, payload, timeout=90.0, retries=1)
            return data["message"]["content"]

        if self.provider == "groq":
            if not settings.groq_api_key:
                raise ValueError("GROQ_API_KEY is not set in environment or config.")
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
            }
            data = await self._post_with_retry(url, payload, headers=headers)
            return data["choices"][0]["message"]["content"]

        if self.provider == "qwen":
            if not settings.qwen_api_key:
                raise ValueError("QWEN_API_KEY is not set in environment or config.")
            url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.qwen_api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
            }
            data = await self._post_with_retry(url, payload, headers=headers)
            return data["choices"][0]["message"]["content"]

        if self.provider == "gemini":
            if not settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY is not set in environment or config.")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": settings.gemini_api_key,
            }
            payload = {
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "systemInstruction": {"parts": [{"text": system}]},
                "generationConfig": {"maxOutputTokens": max_tokens},
            }
            data = await self._post_with_retry(url, payload, headers=headers)
            return data["candidates"][0]["content"]["parts"][0]["text"]

        raise ValueError(f"Unsupported LLM provider: {self.provider}")


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    except Exception:
        pass
    return (response.text or "Unknown error")[:300]
