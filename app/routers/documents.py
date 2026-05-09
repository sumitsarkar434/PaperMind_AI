import os
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from app.services.rag_service import rag_service
from app.core.config import settings

router = APIRouter()

ALLOWED_TYPES = {"application/pdf"}


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a PDF document."""
    if file.content_type not in ALLOWED_TYPES and not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Size check (read into memory only if within limit)
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.MAX_FILE_SIZE_MB}MB limit.",
        )

    # Save temporarily
    save_path = os.path.join(settings.UPLOAD_DIR, file.filename)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(content)

    try:
        result = rag_service.ingest_pdf(save_path, file.filename)
        return {
            "success": True,
            "message": f"'{file.filename}' processed successfully.",
            **result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temp file
        if os.path.exists(save_path):
            os.remove(save_path)


@router.get("/list")
async def list_documents():
    """List all indexed documents."""
    docs = rag_service.list_documents()
    return {"documents": docs, "count": len(docs)}


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its vector index."""
    deleted = rag_service.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"success": True, "message": f"Document '{doc_id}' deleted."}
