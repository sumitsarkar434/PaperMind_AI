from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import json

from app.services.rag_service import rag_service

router = APIRouter()


class Message(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    doc_id: str
    question: str
    history: List[Message] = Field(default_factory=list)


@router.post("/query")
async def chat_query(request: ChatRequest):
    """Ask a question about an uploaded document."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = rag_service.query(
            doc_id=request.doc_id,
            question=request.question,
            chat_history=[m.model_dump() for m in request.history],
        )
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "doc_id": request.doc_id,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
