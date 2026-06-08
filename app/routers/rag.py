from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import require_permission
from app.models.user import User, Document
from app.schemas.schemas import (
    IndexResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
    ChunkResult,
    DocumentContextResponse,
)
from app.services import rag_service

router = APIRouter(prefix="/rag", tags=["RAG — Semantic Search"])

# ── Fixed pipeline constants (per assignment spec) ────────────────────────────
RETRIEVE_K = 20   # Step 1: always retrieve top-20 candidates from Qdrant
RERANK_TOP = 5    # Step 2: always return top-5 results after reranking


@router.post("/index-document/{document_id}", response_model=IndexResponse)
def index_document(
    document_id: int,
    db:          Session = Depends(get_db),
    _:           User    = Depends(require_permission("upload_documents")),
):
    """
    Generate embeddings for a document and store in the vector database.

    Full indexing pipeline:
      file → Text Extraction (PyMuPDF)
           → Chunking (512 chars / 64 overlap)
           → Embeddings (SentenceTransformers all-MiniLM-L6-v2)
           → Qdrant upsert

    After indexing, the document's `is_indexed` flag is set to True.
    Required permission: upload_documents
    """
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    metadata = {
        "title":         doc.title,
        "company_name":  doc.company_name,
        "document_type": doc.document_type,
        "uploaded_by":   doc.uploaded_by,
    }

    try:
        chunks = rag_service.index_document(document_id, doc.file_path, metadata)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")

    doc.is_indexed = True
    db.commit()

    return IndexResponse(
        document_id=document_id,
        chunks_indexed=chunks,
        message=f"Successfully indexed {chunks} chunks into vector database.",
    )


@router.delete("/remove-document/{document_id}")
def remove_document_embeddings(
    document_id: int,
    db:          Session = Depends(get_db),
    _:           User    = Depends(require_permission("delete_documents")),
):
    """
    Remove all vector embeddings for a document from Qdrant.

    The document record in SQL is kept — only the vector embeddings are removed.
    The document's `is_indexed` flag is reset to False.
    Required permission: delete_documents
    """
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    count = rag_service.remove_document_embeddings(document_id)
    doc.is_indexed = False
    db.commit()

    return {
        "document_id":   document_id,
        "chunks_removed": count,
        "message":       "Embeddings removed successfully.",
    }


@router.post("/search", response_model=SemanticSearchResponse)
def semantic_search(
    request: SemanticSearchRequest,
    _:       User = Depends(require_permission("view_documents")),
):
    """
    Perform semantic search over all indexed financial documents.

    Fixed retrieval pipeline (per assignment spec):

      User Query
          ↓
        Embedding
        (SentenceTransformers all-MiniLM-L6-v2 / TF-IDF fallback)
          ↓
        Vector Search
        → Top 20 candidates retrieved from Qdrant
          ↓
        Reranking
        → CrossEncoder ms-marco-MiniLM-L-6-v2 scores all 20 pairs
        → BM25-lite fallback if CrossEncoder unavailable
          ↓
        Top 5 Most Relevant Results

    Example request:
    ```json
    {
      "query": "financial risk related to high debt ratio",
      "document_type": "report",
      "company_name": "Acme Corp"
    }
    ```

    Response includes:
      total_retrieved    = actual candidates from vector search (≤ 20)
      total_after_rerank = final results after reranking        (≤ 5)
    """
    filters = {}
    if request.document_type:
        filters["document_type"] = request.document_type
    if request.company_name:
        filters["company_name"] = request.company_name

    raw, actual_retrieved = rag_service.semantic_search(
        query=request.query,
        top_k=RERANK_TOP,       # always 5 (fixed per spec)
        retrieve_k=RETRIEVE_K,  # always 20 (fixed per spec)
        filters=filters or None,
    )

    results = [
        ChunkResult(
            document_id=r["document_id"],
            document_title=r["document_title"],
            company_name=r.get("company_name"),
            document_type=r["document_type"],
            chunk_text=r["chunk_text"],
            score=r["score"],
            chunk_index=r["chunk_index"],
        )
        for r in raw
    ]

    return SemanticSearchResponse(
        query=request.query,
        results=results,
        total_retrieved=actual_retrieved,     # real count from Qdrant  (≤ 20)
        total_after_rerank=len(results),      # real count after rerank (≤ 5)
    )


@router.get("/context/{document_id}", response_model=DocumentContextResponse)
def get_document_context(
    document_id: int,
    db:          Session = Depends(get_db),
    _:           User    = Depends(require_permission("view_documents")),
):
    """
    Retrieve all stored chunks for a document in order.

    Returns every chunk stored in Qdrant for this document,
    sorted by chunk_index (i.e. in the original reading order).

    Useful for:
      - Viewing full indexed content of a document
      - Debugging retrieval and chunking quality
      - Building document summarisation pipelines
    """
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    if not doc.is_indexed:
        raise HTTPException(
            status_code=404,
            detail="Document has not been indexed yet. Use POST /rag/index-document/{id} first.",
        )

    chunks = rag_service.get_document_context(document_id)
    return DocumentContextResponse(
        document_id=document_id,
        title=doc.title,
        total_chunks=len(chunks),
        chunks=chunks,
    )
