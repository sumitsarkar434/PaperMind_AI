import os
import hashlib
import pickle
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import Document

from app.core.config import settings


class RAGService:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0.2,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._vectorstores: dict[str, FAISS] = {}
        self._load_existing_vectorstores()

    def _load_existing_vectorstores(self):
        """Load any persisted vectorstores on startup."""
        vs_dir = Path(settings.VECTOR_DB_DIR)
        if vs_dir.exists():
            for index_dir in vs_dir.iterdir():
                if index_dir.is_dir():
                    try:
                        vs = FAISS.load_local(
                            str(index_dir),
                            self.embeddings,
                            allow_dangerous_deserialization=True,
                        )
                        self._vectorstores[index_dir.name] = vs
                    except Exception:
                        pass  # Skip corrupted indexes

    def _doc_id(self, filename: str) -> str:
        return hashlib.md5(filename.encode()).hexdigest()[:12]

    def ingest_pdf(self, file_path: str, filename: str) -> dict:
        """Load, split, embed and store a PDF."""
        doc_id = self._doc_id(filename)

        loader = PyPDFLoader(file_path)
        raw_docs: List[Document] = loader.load()

        if not raw_docs:
            raise ValueError("Could not extract text from PDF.")

        chunks = self.text_splitter.split_documents(raw_docs)
        for chunk in chunks:
            chunk.metadata["doc_id"] = doc_id
            chunk.metadata["source_file"] = filename

        if doc_id in self._vectorstores:
            self._vectorstores[doc_id].add_documents(chunks)
        else:
            vs = FAISS.from_documents(chunks, self.embeddings)
            self._vectorstores[doc_id] = vs

        # Persist to disk
        save_path = os.path.join(settings.VECTOR_DB_DIR, doc_id)
        self._vectorstores[doc_id].save_local(save_path)

        return {
            "doc_id": doc_id,
            "filename": filename,
            "pages": len(raw_docs),
            "chunks": len(chunks),
        }

    def query(self, doc_id: str, question: str, chat_history: list) -> dict:
        """Run RAG query against a specific document's vectorstore."""
        if doc_id not in self._vectorstores:
            raise ValueError(f"Document '{doc_id}' not found. Please upload it first.")

        retriever = self._vectorstores[doc_id].as_retriever(
            search_type="similarity",
            search_kwargs={"k": settings.TOP_K_RESULTS},
        )

        # Build langchain-compatible history tuples
        history_tuples = []
        for i in range(0, len(chat_history) - 1, 2):
            if i + 1 < len(chat_history):
                history_tuples.append(
                    (chat_history[i]["content"], chat_history[i + 1]["content"])
                )

        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            return_source_documents=True,
            verbose=False,
        )

        result = chain.invoke({"question": question, "chat_history": history_tuples})

        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            page = doc.metadata.get("page", "?")
            key = f"page_{page}"
            if key not in seen:
                seen.add(key)
                sources.append(
                    {
                        "page": page + 1 if isinstance(page, int) else page,
                        "snippet": doc.page_content[:200].strip(),
                    }
                )

        return {"answer": result["answer"], "sources": sources[:3]}

    def list_documents(self) -> list:
        return list(self._vectorstores.keys())

    def delete_document(self, doc_id: str) -> bool:
        if doc_id in self._vectorstores:
            del self._vectorstores[doc_id]
            import shutil
            path = os.path.join(settings.VECTOR_DB_DIR, doc_id)
            if os.path.exists(path):
                shutil.rmtree(path)
            return True
        return False


# Singleton
rag_service = RAGService()
