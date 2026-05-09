import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import io

from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_list_documents_empty():
    with patch("app.routers.documents.rag_service") as mock_svc:
        mock_svc.list_documents.return_value = []
        response = client.get("/api/documents/list")
        assert response.status_code == 200
        assert response.json()["count"] == 0


def test_upload_non_pdf():
    response = client.post(
        "/api/documents/upload",
        files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert response.status_code == 400


def test_upload_pdf_success():
    mock_result = {
        "doc_id": "abc123",
        "filename": "test.pdf",
        "pages": 2,
        "chunks": 10,
    }
    with patch("app.routers.documents.rag_service") as mock_svc:
        mock_svc.ingest_pdf.return_value = mock_result
        dummy_pdf = b"%PDF-1.4 fake pdf content"
        response = client.post(
            "/api/documents/upload",
            files={"file": ("test.pdf", io.BytesIO(dummy_pdf), "application/pdf")},
        )
        assert response.status_code == 200
        assert response.json()["success"] is True


def test_chat_query_success():
    with patch("app.routers.chat.rag_service") as mock_svc:
        mock_svc.query.return_value = {
            "answer": "The document says X.",
            "sources": [{"page": 1, "snippet": "...X..."}],
        }
        response = client.post(
            "/api/chat/query",
            json={
                "doc_id": "abc123",
                "question": "What does the document say?",
                "history": [],
            },
        )
        assert response.status_code == 200
        assert "answer" in response.json()


def test_chat_query_empty_question():
    response = client.post(
        "/api/chat/query",
        json={"doc_id": "abc123", "question": "   ", "history": []},
    )
    assert response.status_code == 400


def test_delete_document_not_found():
    with patch("app.routers.documents.rag_service") as mock_svc:
        mock_svc.delete_document.return_value = False
        response = client.delete("/api/documents/nonexistent")
        assert response.status_code == 404
