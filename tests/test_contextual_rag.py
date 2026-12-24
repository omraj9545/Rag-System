from unittest.mock import AsyncMock, patch
import pytest
from app.services.contextualizer import ContextualizerService
from app.services.lexical_store import LexicalStore, build_fts_query
from app.services.query_expander import QueryExpanderService, ExpandedQueries, _parse_expansion_json
from app.utils.chunker import TextChunk
from tests.conftest import create_pdf, make_text_vector


def test_build_fts_query_escapes_special_chars_and_keywords():
    q = build_fts_query('What is "BT24ECE127" NOT (beta)? v2.0!')
    assert '"BT24ECE127"' in q
    assert '"NOT"' in q
    assert '"v2.0"' in q
    assert " OR " in q
    assert build_fts_query("??? !!! ...") == ""


def test_parse_expansion_json_handles_fences_and_dedups():
    raw = """```json
    {"standalone": "How does attention work?", "variants": ["how does attention work?", "self-attention mechanism", "query key value"]}
    ```"""
    parsed = _parse_expansion_json(raw, "How does it work?", max_variants=2)
    assert parsed.standalone_query == "How does attention work?"
    assert parsed.queries == [
        "How does attention work?",
        "self-attention mechanism",
        "query key value",
    ]
    assert parsed.expanded is True


@pytest.mark.asyncio
async def test_contextualizer_falls_back_per_chunk_on_error():
    mock_llm = AsyncMock()
    mock_llm.complete.side_effect = ["Context for first chunk.", RuntimeError("rate limit")]
    chunks = [
        TextChunk(text="First chunk text.", page_start=1, page_end=1, chunk_index=0),
        TextChunk(text="Second chunk text.", page_start=1, page_end=1, chunk_index=1),
    ]
    prefixes = await ContextualizerService(llm=mock_llm).contextualize_chunks("Demo", "demo.pdf", chunks)
    assert prefixes == ["Context for first chunk.", ""]


@pytest.mark.asyncio
async def test_query_expander_falls_back_on_bad_json():
    mock_llm = AsyncMock()
    mock_llm.complete.return_value = "Sorry, I cannot output JSON."
    res = await QueryExpanderService(llm=mock_llm).expand("What is RAG?")
    assert res.standalone_query == "What is RAG?"
    assert res.queries == ["What is RAG?"]
    assert res.fallback is True
    assert res.expanded is False


@pytest.mark.asyncio
async def test_hybrid_bm25_and_contextual_ingestion_find_exact_code(client, tmp_path):
    # Exact identifier "ZXQ-9917" won't match dense keyword-mock vectors (both map to fallback axis 3),
    # so hybrid FTS5 BM25 + RRF must promote the exact-match document to rank [1].
    pdf_noise = create_pdf(
        tmp_path / "noise.pdf",
        ["General overview notes about quarterly budgets and office logistics."],
        title="Noise Doc",
    )
    pdf_exact = create_pdf(
        tmp_path / "exact.pdf",
        ["Internal hardware board revision ZXQ-9917 passed thermal testing."],
        title="Hardware Spec",
    )

    with patch("app.services.embeddings.EmbeddingService.embed", new_callable=AsyncMock, side_effect=make_text_vector), \
         patch("app.services.embeddings.EmbeddingService.embed_batch", new_callable=AsyncMock, side_effect=lambda texts, **_: [make_text_vector(t) for t in texts]), \
         patch("app.services.contextualizer.ContextualizerService.contextualize_chunks", new_callable=AsyncMock, side_effect=lambda title, filename, chunks: [f"Section from {title}." for _ in chunks]):
        with open(pdf_noise, "rb") as f:
            await client.post("/documents/upload", files={"file": ("noise.pdf", f, "application/pdf")})
        with open(pdf_exact, "rb") as f:
            up = await client.post("/documents/upload", files={"file": ("exact.pdf", f, "application/pdf")})
        assert up.status_code == 200
        exact_id = up.json()["document_id"]
        assert up.json()["contextualized"] is True

        # Listing reports contextualized=True
        docs = (await client.get("/documents/")).json()
        assert all(d["contextualized"] for d in docs)

        # Query expansion returns 2 variants -> batch_embed called once with 2 strings
        expanded = ExpandedQueries(
            standalone_query="ZXQ-9917 thermal testing",
            queries=["ZXQ-9917 thermal testing", "board revision ZXQ-9917"],
            expanded=True,
            expansion_ms=5.0,
        )
        with patch("app.services.query_expander.QueryExpanderService.expand", new_callable=AsyncMock, return_value=expanded), \
             patch("app.services.embeddings.EmbeddingService.embed_batch", new_callable=AsyncMock, side_effect=lambda texts, **_: [make_text_vector(t) for t in texts]) as mock_batch, \
             patch("app.services.llm.LLMService.complete", new_callable=AsyncMock, return_value="ZXQ-9917 passed thermal testing [1]."):
            res = await client.post(
                "/rag/query",
                json={
                    "question": "What happened to ZXQ-9917?",
                    "top_k": 2,
                    "use_hybrid": True,
                    "use_query_expansion": True,
                    "use_rerank": False,
                },
            )

        assert res.status_code == 200
        body = res.json()
        mock_batch.assert_awaited_once()
        assert len(mock_batch.call_args[0][0]) == 2
        assert body["trace"]["hybrid_used"] is True
        assert body["trace"]["bm25_hits"] >= 1
        assert body["trace"]["expanded_queries"] == expanded.queries
        assert body["sources"][0]["document_id"] == exact_id
        assert body["sources"][0]["bm25_score"] is not None
        assert body["sources"][0]["context_prefix"] == "Section from Hardware Spec."
        # Raw excerpt returned cleanly without duplicated context header
        assert "Section from Hardware Spec." not in body["sources"][0]["text"]

        # Re-index keeps document functional and contextualized
        reidx = await client.post(f"/documents/{exact_id}/reindex")
        assert reidx.status_code == 200
        assert reidx.json()["status"] == "reindexed"
        assert reidx.json()["contextualized"] is True

        # Deleting removes FTS5 entries too
        assert (await client.delete(f"/documents/{exact_id}")).status_code == 200


@pytest.mark.asyncio
async def test_lexical_store_respects_document_filter_and_delete(isolated_env):
    async with isolated_env["session_maker"]() as session:
        store = LexicalStore()
        await store.add_chunks(
            session,
            [
                ("c1", "d1", "Alpha token match"),
                ("c2", "d2", "Alpha token match"),
            ],
        )
        await session.commit()

        # Delete d1 and confirm no lingering FTS hits for d1
        await store.delete_document(session, "d1")
        await session.commit()

        hits = await session.execute(__import__("sqlalchemy").text("SELECT chunk_id FROM document_chunks_fts"))
        assert [r[0] for r in hits.fetchall()] == ["c2"]
