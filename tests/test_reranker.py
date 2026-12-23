from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from app.services.embeddings import UpstreamServiceError
from app.services.reranker import RerankerService, RerankResult
from tests.conftest import create_pdf


@pytest.mark.asyncio
async def test_reranker_reorders_and_filters_post_rerank(client, tmp_path, mock_embeddings):
    # Both docs match "transformer" vector identically, so cosine ties; reranker decides winner.
    pdf_weak = create_pdf(
        tmp_path / "weak.pdf",
        ["Transformer mention only in passing without details."],
        title="Weak Doc",
    )
    pdf_strong = create_pdf(
        tmp_path / "strong.pdf",
        ["Transformer self-attention uses query, key, and value projections."],
        title="Strong Doc",
    )

    with open(pdf_weak, "rb") as f:
        weak_id = (
            await client.post(
                "/documents/upload",
                files={"file": ("weak.pdf", f, "application/pdf")},
            )
        ).json()["document_id"]
    with open(pdf_strong, "rb") as f:
        strong_id = (
            await client.post(
                "/documents/upload",
                files={"file": ("strong.pdf", f, "application/pdf")},
            )
        ).json()["document_id"]

    async def _fake_rerank(self, query, documents, top_n=None, **kwargs):
        results = []
        for idx, text in enumerate(documents):
            score = 0.94 if "query, key, and value" in text else 0.18
            results.append(RerankResult(index=idx, relevance_score=score))
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        return results[:top_n] if top_n else results

    with patch("app.services.reranker.RerankerService.rerank", _fake_rerank), \
         patch("app.services.llm.LLMService.complete", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = "It uses Q, K, and V projections [1]."
        res = await client.post(
            "/rag/query",
            json={
                "question": "How does transformer attention work?",
                "top_k": 2,
                "min_score": 0.5,
                "use_rerank": True,
                "candidate_k": 10,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["grounded"] is True
        # Strong doc promoted to [1], weak doc dropped by post-rerank min_score=0.5
        assert len(body["sources"]) == 1
        assert body["sources"][0]["document_id"] == strong_id
        assert body["sources"][0]["rerank_score"] == 0.94
        assert body["sources"][0]["score"] == 0.94
        assert body["sources"][0]["vector_score"] is not None
        assert body["trace"]["reranked"] is True
        assert body["trace"]["rerank_fallback"] is False
        assert body["trace"]["rerank_candidates"] == 2
        assert weak_id not in [s["document_id"] for s in body["sources"]]


@pytest.mark.asyncio
async def test_rerank_disabled_skips_reranker_call(client, tmp_path, mock_embeddings):
    pdf1 = create_pdf(tmp_path / "a.pdf", ["Transformer intro one."])
    pdf2 = create_pdf(tmp_path / "b.pdf", ["Transformer intro two."])
    for p, name in [(pdf1, "a.pdf"), (pdf2, "b.pdf")]:
        with open(p, "rb") as f:
            await client.post("/documents/upload", files={"file": (name, f, "application/pdf")})

    with patch("app.services.reranker.RerankerService.rerank", new_callable=AsyncMock) as mock_rr, \
         patch("app.services.llm.LLMService.complete", new_callable=AsyncMock, return_value="Answer [1]."):
        res = await client.post(
            "/rag/query",
            json={"question": "transformer?", "top_k": 2, "use_rerank": False},
        )
    assert res.status_code == 200
    body = res.json()
    mock_rr.assert_not_called()
    assert body["trace"]["reranked"] is False
    assert all(s["rerank_score"] is None for s in body["sources"])


@pytest.mark.asyncio
async def test_rerank_error_falls_back_to_vector_order(client, tmp_path, mock_embeddings):
    pdf1 = create_pdf(tmp_path / "a.pdf", ["Transformer intro one."])
    pdf2 = create_pdf(tmp_path / "b.pdf", ["Transformer intro two."])
    for p, name in [(pdf1, "a.pdf"), (pdf2, "b.pdf")]:
        with open(p, "rb") as f:
            await client.post("/documents/upload", files={"file": (name, f, "application/pdf")})

    with patch(
        "app.services.reranker.RerankerService.rerank",
        new_callable=AsyncMock,
        side_effect=UpstreamServiceError("Rerank API returned HTTP 429: rate limit", status_code=429),
    ), patch("app.services.llm.LLMService.complete", new_callable=AsyncMock, return_value="Fallback answer [1]."):
        res = await client.post(
            "/rag/query",
            json={"question": "transformer?", "top_k": 2, "use_rerank": True},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["grounded"] is True
    assert body["trace"]["reranked"] is False
    assert body["trace"]["rerank_fallback"] is True
    assert len(body["sources"]) == 2
    assert all(s["rerank_score"] is None for s in body["sources"])


@pytest.mark.asyncio
async def test_reranker_uses_bearer_header_and_handles_http200_error(monkeypatch):
    monkeypatch.setattr("app.services.reranker.settings.openrouter_api_key", "super-secret-or-key")
    captured = {}

    async def _fake_post_ok(self, url, headers=None, json=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {
            "results": [
                {"index": 1, "relevance_score": 0.91},
                {"index": 0, "relevance_score": 0.12},
            ]
        }
        return resp

    with patch.object(httpx.AsyncClient, "post", _fake_post_ok):
        results = await RerankerService(model="cohere/rerank-5-fast").rerank(
            query="capital of France",
            documents=["Berlin is in Germany.", "Paris is in France."],
            top_n=2,
        )
    assert [r.index for r in results] == [1, 0]
    assert captured["headers"]["Authorization"] == "Bearer super-secret-or-key"
    assert "super-secret-or-key" not in captured["url"]
    assert captured["json"]["model"] == "cohere/rerank-5-fast"

    async def _fake_post_err(self, url, headers=None, json=None):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {"error": {"message": "bad model"}}
        return resp

    with patch.object(httpx.AsyncClient, "post", _fake_post_err):
        with pytest.raises(UpstreamServiceError) as exc_info:
            await RerankerService().rerank("q", ["a", "b"])
    assert "super-secret-or-key" not in str(exc_info.value)
