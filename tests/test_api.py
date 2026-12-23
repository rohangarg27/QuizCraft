import pytest
from fastapi.testclient import TestClient

from backend import api
from backend.library import Library
from tests.conftest import ScriptedLLM, draft


@pytest.fixture
def client(monkeypatch, tmp_path, embedder):
    monkeypatch.setattr(api, "default_embedder", lambda: embedder)
    monkeypatch.setattr(api, "default_reranker", lambda: None)
    load, save = Library.load, Library.save
    monkeypatch.setattr(Library, "load", lambda: load(tmp_path))
    monkeypatch.setattr(Library, "save", lambda self: save(self, tmp_path))
    with TestClient(api.app) as test_client:
        yield test_client


def upload(client, data, name="notes.pdf"):
    return client.post("/ingest/upload", files={"file": (name, data, "application/pdf")})


def test_upload_then_quiz(client, monkeypatch, notes_pdf):
    assert upload(client, notes_pdf).json()["chunks"] == 2
    monkeypatch.setattr(api, "GeminiLLM", lambda: ScriptedLLM([[draft()]], [[("Dry ice", True)]]))
    body = client.post("/quiz", json={"topic": "dry ice", "num_questions": 1}).json()
    assert body["questions"][0]["answer"] == "Dry ice"


def test_filename_cannot_escape(client, notes_pdf):
    assert upload(client, notes_pdf, "../../etc/passwd.pdf").json()["name"] == "passwd.pdf"


def test_bad_pdf_is_a_client_error(client):
    assert upload(client, b"nope").status_code == 422


def test_missing_key_is_explained(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = client.post("/quiz", json={"topic": "dry ice"})
    assert response.status_code == 503 and "GOOGLE_API_KEY" in response.json()["detail"]
