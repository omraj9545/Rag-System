from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from app.services.embeddings import EmbeddingService
from app.services.llm import LLMService
from tests.conftest import create_pdf


@pytest.mark.asyncio
async def test_rag_query_corpus_filter_and_history(client, tmp_path, mock_embeddings):
    pdf1 = create_pdf(
        tmp_path / "transformers.pdf",
        ["Transformers rely on self-attention mechanisms for sequence modeling."],
        title="Attention Paper",
    )
    pdf2 = create_pdf(
        tmp_path / "vision.pdf",
        ["Neural networks and CNN models excel at computer vision tasks."],
        title="Vision Paper",
    )

    with open(pdf1, "rb") as f:
        doc1_id = (
            await client.post(
                "/documents/upload",
                files={"file": ("transformers.pdf", f, "application/pdf")},
            )
        ).json()["document_id"]

    with open(pdf2, "rb") as f:
        doc2_id = (
            await client.post(
                "/documents/upload",
                files={"file": ("vision.pdf", f, "application/pdf")},
            )
        ).json()["document_id"]

    # Corpus-wide RAG query
    with patch("app.services.llm.LLMService.complete", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = "Transformers rely on self-attention [1]."
        res = await client.post(
            "/rag/query",
            json={
                "question": "How do transformers process sequences?",
                "top_k": 5,
                "min_score": 0.5,
                "history": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["grounded"] is True
        assert body["answer"] == "Transformers rely on self-attention [1]."
        assert body["sources"][0]["document_id"] == doc1_id
        assert body["trace"]["kept_count"] == len(body["sources"])
        assert "Recent conversation:" in mock_llm.call_args[0][1]

    # Single-document scope filter
    with patch("app.services.llm.LLMService.complete", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = "Answer scoped to vision doc [1]."
        res = await client.post(
            "/rag/query",
            json={"question": "What about vision?", "document_ids": [doc2_id], "top_k": 3},
        )
        assert res.status_code == 200
        assert len(res.json()["sources"]) == 1
        assert res.json()["sources"][0]["document_id"] == doc2_id

    # Unknown document filter returns 404
    res_missing = await client.post(
        "/rag/query",
        json={"question": "Missing doc test", "document_ids": ["nonexistent-id"]},
    )
    assert res_missing.status_code == 404


@pytest.mark.asyncio
async def test_rag_skips_llm_when_below_min_score(client, tmp_path, mock_embeddings):
    pdf = create_pdf(tmp_path / "vision.pdf", ["Neural networks and CNN models excel at vision."])
    with open(pdf, "rb") as f:
        await client.post(
            "/documents/upload",
            files={"file": ("vision.pdf", f, "application/pdf")},
        )

    # Query vector ("quantum") is orthogonal to stored vector ("neural"/"vision") -> score ~0.0
    with patch("app.services.llm.LLMService.complete", new_callable=AsyncMock) as mock_llm:
        res = await client.post(
            "/rag/query",
            json={"question": "Explain quantum qubits", "top_k": 3, "min_score": 0.5},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["grounded"] is False
        assert body["sources"] == []
        assert body["trace"]["kept_count"] == 0
        mock_llm.assert_not_called()


@pytest.mark.asyncio
async def test_embedding_service_uses_header_not_query_param(monkeypatch):
    monkeypatch.setattr("app.services.embeddings.settings.gemini_api_key", "super-secret-test-key")
    captured = {}

    async def _fake_post(self, url, headers=None, json=None):
        captured["url"] = url
        captured["headers"] = headers
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {"embedding": {"values": [0.1] * 384}}
        return resp

    with patch.object(httpx.AsyncClient, "post", _fake_post):
        vec = await EmbeddingService().embed("hello")

    assert len(vec) == 384
    assert "key=" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "super-secret-test-key"


def test_llm_service_default_model_mapping():
    llm_gemini = LLMService(provider="gemini")
    assert llm_gemini.model == "gemini-2.5-flash-lite"

    llm_or = LLMService(provider="openrouter")
    assert llm_or.model == "qwen/qwen-2.5-72b-instruct"

    with pytest.raises(ValueError):
        LLMService(provider="unknown_provider")
