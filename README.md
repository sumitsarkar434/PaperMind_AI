# 📖 DocMind — AI RAG Chatbot

Upload PDFs and ask questions using GPT-4 + FAISS vector search. Built with FastAPI, LangChain, and a sleek dark UI.

---

## 🏗️ Architecture

```
User → Frontend (HTML/JS)
         ↓
    FastAPI (REST API)
         ↓
    LangChain RAG Pipeline
    ├── PyPDF Loader
    ├── RecursiveCharacterTextSplitter
    ├── OpenAI Embeddings (text-embedding-3-small)
    ├── FAISS VectorStore (persisted to disk)
    └── GPT-4o-mini (ConversationalRetrievalChain)
```

---

## ⚡ Quick Start

### Option A — Docker (recommended)

```bash
# 1. Clone and enter directory
git clone <repo-url> && cd rag-chatbot

# 2. Set your API key
cp .env.example .env
echo "OPENAI_API_KEY=sk-your-key-here" >> .env

# 3. Build and run
docker compose up --build

# 4. Open http://localhost:8000
```

### Option B — Local Python

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 4. Run the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🔧 Configuration

All settings via `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | **required** | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K_RESULTS` | `5` | Retrieved chunks per query |
| `MAX_FILE_SIZE_MB` | `50` | Max upload size |

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/documents/upload` | Upload & index a PDF |
| `GET` | `/api/documents/list` | List indexed documents |
| `DELETE` | `/api/documents/{doc_id}` | Delete document & index |
| `POST` | `/api/chat/query` | Ask a question |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Swagger UI |

### Upload a PDF
```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@my-document.pdf"
```

### Ask a question
```bash
curl -X POST http://localhost:8000/api/chat/query \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "abc123",
    "question": "What are the main findings?",
    "history": []
  }'
```

---

## 🧪 Running Tests

```bash
pip install pytest httpx
pytest tests/ -v
```

---

## 🚀 Deployment

### Render / Railway / Fly.io
- Set `OPENAI_API_KEY` as an environment variable
- Use persistent disk mounts for `uploads/` and `vectorstore/`
- The Docker image is production-ready

### Environment Variables on Cloud
```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

### Scaling Notes
- FAISS is in-memory; for multi-instance deployments, use a shared volume or switch to Pinecone/Weaviate
- Each worker loads vectorstores from disk on startup
- For high traffic, consider adding Redis caching for frequent queries

---

## 📁 Project Structure

```
rag-chatbot/
├── app/
│   ├── main.py              # FastAPI app + CORS + static files
│   ├── core/
│   │   └── config.py        # Pydantic settings
│   ├── routers/
│   │   ├── documents.py     # Upload / list / delete
│   │   └── chat.py          # Query endpoint
│   └── services/
│       └── rag_service.py   # LangChain RAG pipeline
├── frontend/
│   └── index.html           # Single-page UI (served by FastAPI)
├── tests/
│   └── test_api.py          # API unit tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔒 Security Checklist for Production

- [ ] Set `OPENAI_API_KEY` via secrets manager (not `.env`)
- [ ] Add authentication (JWT / API key middleware)
- [ ] Rate-limit the `/api/chat/query` endpoint
- [ ] Enable HTTPS via reverse proxy (nginx / Caddy)
- [ ] Restrict CORS origins from `*` to your domain

---

## 💡 Extending the Project

- **Multiple documents in one query**: merge vectorstores before retrieval
- **Streaming responses**: use `StreamingResponse` + `AsyncCallbackHandler`
- **Persistent chat history**: store in SQLite/PostgreSQL
- **Better chunking**: use `SemanticChunker` from LangChain experimental
- **Replace FAISS**: swap for Pinecone, Qdrant, or Chroma for production scale
