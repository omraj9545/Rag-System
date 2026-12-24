import os
from unittest.mock import AsyncMock, patch
import pytest
from tests.conftest import create_pdf


@pytest.mark.asyncio
async def test_rejects_non_pdf_and_fake_pdf(client):
    res_txt = await client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert res_txt.status_code == 400

    res_fake = await client.post(
        "/documents/upload",
        files={"file": ("fake.pdf", b"plain text pretending to be pdf", "application/pdf")},
    )
    assert res_fake.status_code == 400


@pytest.mark.asyncio
async def test_rejects_empty_scanned_pdf(client, tmp_path, mock_embeddings):
    pdf_path = create_pdf(tmp_path / "blank.pdf", [""])
    with open(pdf_path, "rb") as f:
        res = await client.post(
            "/documents/upload",
            files={"file": ("blank.pdf", f, "application/pdf")},
        )
    assert res.status_code == 422
    assert "No extractable text" in res.json()["detail"]


@pytest.mark.asyncio
async def test_upload_sanitizes_filename_and_isolates_duplicate_names(client, isolated_env, tmp_path, mock_embeddings):
    pdf_a = create_pdf(tmp_path / "a.pdf", ["Transformer attention paper."], title="Doc A")
    pdf_b = create_pdf(tmp_path / "b.pdf", ["Neural vision networks paper."], title="Doc B")

    # Malicious traversal name is flattened to basename and stored under UUID on disk
    with open(pdf_a, "rb") as f:
        res_a = await client.post(
            "/documents/upload",
            files={"file": ("../../shared.pdf", f, "application/pdf")},
        )
    assert res_a.status_code == 200
    data_a = res_a.json()
    assert data_a["filename"] == "shared.pdf"

    with open(pdf_b, "rb") as f:
        res_b = await client.post(
            "/documents/upload",
            files={"file": ("shared.pdf", f, "application/pdf")},
        )
    assert res_b.status_code == 200

    # Two distinct UUID-backed files exist in uploads_dir
    stored_files = os.listdir(isolated_env["uploads_dir"])
    assert len(stored_files) == 2
    assert "shared.pdf" not in stored_files

    # GET response does not expose internal file_path
    get_a = await client.get(f"/documents/{data_a['document_id']}")
    assert get_a.status_code == 200
    assert "file_path" not in get_a.json()

    # Unknown document returns 404
    assert (await client.get("/documents/does-not-exist")).status_code == 404

    # Deleting doc A leaves doc B's PDF untouched
    assert (await client.delete(f"/documents/{data_a['document_id']}")).status_code == 200
    assert len(os.listdir(isolated_env["uploads_dir"])) == 1


@pytest.mark.asyncio
async def test_failed_ingestion_cleans_up_uploaded_file(client, isolated_env, tmp_path):
    pdf_path = create_pdf(tmp_path / "fail.pdf", ["Some valid text here."])
    with patch(
        "app.services.contextualizer.ContextualizerService.contextualize_chunks",
        new_callable=AsyncMock,
        return_value=[""],
    ), patch(
        "app.services.embeddings.EmbeddingService.embed_batch",
        new_callable=AsyncMock,
        side_effect=RuntimeError("boom with fake-secret"),
    ):
        with open(pdf_path, "rb") as f:
            res = await client.post(
                "/documents/upload",
                files={"file": ("fail.pdf", f, "application/pdf")},
            )
    assert res.status_code == 500
    assert "fake-secret" not in res.json()["detail"]
    assert os.listdir(isolated_env["uploads_dir"]) == []
