import asyncio
import logging
from typing import List, Optional
from app.config import settings
from app.services.llm import LLMService
from app.utils.chunker import TextChunk

logger = logging.getLogger(__name__)

CONTEXT_SYSTEM_PROMPT = (
    "You write concise retrieval context headers for document chunks. "
    "Given document context and one chunk, write 1 to 2 short sentences "
    "(under 60 words) that situate the chunk within the overall document "
    "(mentioning relevant document title, subject, entity, or section when clear). "
    "Output ONLY the context sentences—no labels, bullets, or quotes."
)


class ContextualizerService:
    def __init__(self, llm: Optional[LLMService] = None):
        if llm is not None:
            self.llm = llm
        elif settings.contextual_model:
            self.llm = LLMService(model=settings.contextual_model)
        else:
            self.llm = LLMService()

    def _build_doc_context(
        self,
        title: str,
        filename: str,
        chunks: List[TextChunk],
        index: int,
    ) -> str:
        header = f"Document title: {title}\nFilename: {filename}\n\n"
        full_text = "\n\n".join(c.text for c in chunks)
        budget = max(1000, settings.contextual_max_doc_chars - len(header))
        if len(full_text) <= budget:
            return header + full_text

        # For very long documents: include intro + adjacent chunks within budget.
        parts = [f"[Beginning]\n{full_text[:2000]}"]
        if index > 0:
            parts.append(f"[Previous chunk]\n{chunks[index - 1].text[:3000]}")
        if index + 1 < len(chunks):
            parts.append(f"[Next chunk]\n{chunks[index + 1].text[:3000]}")
        combined = "\n\n".join(parts)
        return header + combined[:budget]

    async def contextualize_chunks(
        self,
        title: str,
        filename: str,
        chunks: List[TextChunk],
    ) -> List[str]:
        if not chunks:
            return []

        sem = asyncio.Semaphore(max(1, settings.contextual_concurrency))

        async def _one(idx: int, chunk: TextChunk) -> str:
            doc_context = self._build_doc_context(title, filename, chunks, idx)
            page_info = (
                f"page {chunk.page_start}"
                if chunk.page_start == chunk.page_end
                else f"pages {chunk.page_start}-{chunk.page_end}"
            )
            user_prompt = (
                f"<document>\n{doc_context}\n</document>\n\n"
                f"<chunk location=\"{page_info}, chunk {chunk.chunk_index}\">\n"
                f"{chunk.text}\n"
                f"</chunk>\n\n"
                "Write a succinct 1-2 sentence context to situate this chunk for search retrieval:"
            )
            async with sem:
                try:
                    raw = await self.llm.complete(
                        CONTEXT_SYSTEM_PROMPT,
                        user_prompt,
                        max_tokens=120,
                    )
                    return " ".join((raw or "").strip().split())
                except Exception as exc:
                    logger.warning(
                        "Contextualization failed for chunk %s of %s (%s); indexing raw text.",
                        chunk.chunk_index,
                        filename,
                        exc,
                    )
                    return ""

        return list(await asyncio.gather(*[_one(i, c) for i, c in enumerate(chunks)]))


def build_indexed_text(chunk_text: str, context_prefix: Optional[str]) -> str:
    prefix = (context_prefix or "").strip()
    return f"{prefix}\n\n{chunk_text}" if prefix else chunk_text
