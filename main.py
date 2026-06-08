"""
Financial Document Management API
==================================
FastAPI + SQLite + Qdrant + SentenceTransformers + Cross-Encoder Reranker

RAG Pipeline:
  Document → Text Extraction → Chunking → Embeddings → Qdrant
  Query → Embedding → Vector Search (Top 20) → Reranking → Top 5 Results
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.core.database import engine, SessionLocal, Base
from app.models.user import User, Role, Permission, Document  # register all ORM models
from app.routers import auth, documents, roles, rag
from app.utils.seed import seed


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: create all tables and seed default roles + admin user
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed(db)
    finally:
        db.close()
    yield
    # Shutdown: nothing to clean up


app = FastAPI(
    title="Financial Document Management API",
    description="""
## 📄 Financial Document Management with Semantic Analysis

A production-ready FastAPI application for managing and semantically searching
financial documents (invoices, reports, contracts) using AI-powered RAG.

### Tech Stack
- **FastAPI** — REST API framework
- **SQLite + SQLAlchemy** — Relational database
- **Qdrant** — Vector database for embeddings
- **SentenceTransformers** — `all-MiniLM-L6-v2` for embeddings
- **CrossEncoder** — `ms-marco-MiniLM-L-6-v2` for reranking
- **JWT** — Authentication with Role-Based Access Control

### RAG Pipeline
```
User Query → Embedding → Vector Search (Top 20) → Reranking → Top 5 Results
```

### Quick Start
1. `POST /auth/login` — login with `admin` / `Admin@12345` → get JWT token
2. Add `Authorization: Bearer <token>` header to all requests
3. `POST /documents/upload` — upload a PDF or text file
4. `POST /rag/index-document/{id}` — index it into Qdrant
5. `POST /rag/search` — semantic search across all indexed documents

### Default Admin Credentials
- **Username:** `admin`
- **Password:** `Admin@12345`
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all routers
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(roles.router)
app.include_router(rag.router)


@app.get("/", tags=["Health"])
def root():
    """Serve the HTML dashboard"""
    html_file = Path(__file__).parent / "index.html"
    if html_file.exists():
        return FileResponse(html_file)
    return {
        "message": "Financial Document Management API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc",
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}
