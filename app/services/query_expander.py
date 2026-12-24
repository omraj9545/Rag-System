import json
import logging
import re
import time
from dataclasses import dataclass
from typing import List, Optional
from app.config import settings
from app.schemas import ChatMessage
from app.services.llm import LLMService

logger = logging.getLogger(__name__)

EXPANSION_SYSTEM_PROMPT = (
    "You optimize search queries for a RAG document retrieval engine.\n"
    "Given a user question (and optional recent conversation), return ONLY valid JSON with this shape:\n"
    '{"standalone": "<self-contained rewritten question>", "variants": ["<alt query 1>", "<alt query 2>"]}\n'
    "Rules:\n"
    "- Resolve pronouns or follow-up references using conversation history if provided.\n"
    "- Preserve exact names, acronyms, numbers, codes, and technical terms.\n"
    "- Generate diverse, concise retrieval variants (synonyms, paraphrases, and keyword phrasings).\n"
    "- Do NOT answer the question. Output JSON only."
)

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class ExpandedQueries:
    standalone_query: str
    queries: List[str]
    expanded: bool
    expansion_ms: float
    fallback: bool = False


def _parse_expansion_json(raw: str, original: str, max_variants: int) -> ExpandedQueries:
    text = CODE_FENCE_RE.sub("", (raw or "").strip()).strip()
    # Fallback extraction if model added brief text around JSON object
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start:end + 1]

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expansion output is not a JSON object")

    standalone = str(data.get("standalone") or original).strip() or original
    raw_variants = data.get("variants") or []
    if not isinstance(raw_variants, list):
        raw_variants = []

    seen = {standalone.lower()}
    queries = [standalone]
    extra_count = 0
    for item in raw_variants:
        candidate = str(item or "").strip()
        if not candidate:
            continue
        key = candidate.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append(candidate)
        extra_count += 1
        if extra_count >= max_variants:
            break

    return ExpandedQueries(
        standalone_query=standalone,
        queries=queries,
        expanded=True,
        expansion_ms=0.0,
        fallback=False,
    )


class QueryExpanderService:
    def __init__(self, llm: Optional[LLMService] = None):
        if llm is not None:
            self.llm = llm
        elif settings.query_expansion_model:
            self.llm = LLMService(model=settings.query_expansion_model)
        else:
            self.llm = LLMService()

    async def expand(
        self,
        question: str,
        history: Optional[List[ChatMessage]] = None,
        max_variants: Optional[int] = None,
    ) -> ExpandedQueries:
        count = settings.query_expansion_count if max_variants is None else max(0, max_variants)
        clean_q = question.strip()
        if not clean_q or count == 0:
            return ExpandedQueries(
                standalone_query=clean_q,
                queries=[clean_q] if clean_q else [],
                expanded=False,
                expansion_ms=0.0,
                fallback=False,
            )

        history_block = ""
        if history:
            recent = history[-settings.max_history_messages:]
            lines = [f"{m.role.capitalize()}: {m.content}" for m in recent]
            history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

        user_prompt = (
            f"{history_block}"
            f"User question: {clean_q}\n"
            f"Generate 1 standalone question and up to {count} diverse search variants in JSON:"
        )

        t0 = time.perf_counter()
        try:
            raw = await self.llm.complete(
                EXPANSION_SYSTEM_PROMPT,
                user_prompt,
                max_tokens=220,
            )
            parsed = _parse_expansion_json(raw, clean_q, max_variants=count)
            parsed.expansion_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return parsed
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            logger.warning("Query expansion failed (%s); falling back to raw question.", exc)
            return ExpandedQueries(
                standalone_query=clean_q,
                queries=[clean_q],
                expanded=False,
                expansion_ms=ms,
                fallback=True,
            )
