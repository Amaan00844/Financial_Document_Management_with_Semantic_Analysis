import os
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.security import get_current_user, require_permission
from app.models.user import User, Document
from app.schemas.schemas import DocumentOut

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_TYPES      = {"invoice", "report", "contract"}
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


@router.post("/upload", response_model=DocumentOut, status_code=201)
async def upload_document(
    title:         str           = Form(...),
    company_name:  Optional[str] = Form(None),
    document_type: str           = Form(...),
    file:          UploadFile    = File(...),
    db:            Session       = Depends(get_db),
    current_user:  User          = Depends(require_permission("upload_documents")),
):
    """
    Upload a financial document (PDF or text file).

    - document_type must be: invoice | report | contract
    - Accepted formats: .pdf, .txt, .md, .csv
    - Max size: 50 MB (configurable in .env)
    - Requires 'upload_documents' permission
    """
    if document_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid document_type. Must be one of: {', '.join(sorted(ALLOWED_TYPES))}",
        )

    _, ext = os.path.splitext(file.filename or "")
    if ext.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{ext}' not supported. Accepted: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed size: {settings.MAX_FILE_SIZE_MB} MB",
        )

    # Save file to disk with user-scoped filename to avoid collisions
    safe_name = f"{current_user.id}_{file.filename}"
    dest_path = os.path.join(settings.UPLOAD_DIR, safe_name)
    with open(dest_path, "wb") as f_out:
        f_out.write(content)

    doc = Document(
        title=title,
        company_name=company_name,
        document_type=document_type,
        file_path=dest_path,
        file_name=file.filename,
        file_size=len(content),
        uploaded_by=current_user.id,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


@router.get("", response_model=List[DocumentOut])
def list_documents(
    skip:  int = Query(0,  ge=0),
    limit: int = Query(20, ge=1, le=100),
    db:    Session = Depends(get_db),
    _:     User    = Depends(require_permission("view_documents")),
):
    """
    Retrieve all documents with pagination.

    - skip:  number of records to skip (default 0)
    - limit: max records to return (default 20, max 100)
    """
    return db.query(Document).offset(skip).limit(limit).all()


@router.get("/search", response_model=List[DocumentOut])
def search_documents(
    title:         Optional[str] = Query(None, description="Filter by title (partial match)"),
    company_name:  Optional[str] = Query(None, description="Filter by company name (partial match)"),
    document_type: Optional[str] = Query(None, description="Filter by type: invoice | report | contract"),
    uploaded_by:   Optional[int] = Query(None, description="Filter by uploader user ID"),
    db:            Session       = Depends(get_db),
    _:             User          = Depends(require_permission("view_documents")),
):
    """
    Search documents by metadata (SQL query, not semantic search).

    All filters are optional and combined with AND logic.
    title and company_name use case-insensitive partial matching (LIKE).

    For AI-powered semantic search, use POST /rag/search instead.
    """
    q = db.query(Document)
    if title:
        q = q.filter(Document.title.ilike(f"%{title}%"))
    if company_name:
        q = q.filter(Document.company_name.ilike(f"%{company_name}%"))
    if document_type:
        q = q.filter(Document.document_type == document_type)
    if uploaded_by:
        q = q.filter(Document.uploaded_by == uploaded_by)
    return q.all()


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: int,
    db:          Session = Depends(get_db),
    _:           User    = Depends(require_permission("view_documents")),
):
    """Retrieve details for a specific document by ID."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id:  int,
    db:           Session = Depends(get_db),
    current_user: User    = Depends(require_permission("delete_documents")),
):
    """
    Delete a document and its file from disk.

    - Admin (full_access) can delete any document
    - Other roles can only delete their own documents
    - Automatically removes embeddings from Qdrant if indexed
    """
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    user_perms = {p.name for role in current_user.roles for p in role.permissions}
    if "full_access" not in user_perms and doc.uploaded_by != current_user.id:
        raise HTTPException(status_code=403, detail="Cannot delete another user's document")

    # Remove embeddings from vector DB if indexed
    if doc.is_indexed:
        try:
            from app.services import rag_service
            rag_service.remove_document_embeddings(document_id)
        except Exception:
            pass  # don't block deletion if Qdrant is unreachable

    # Remove file from disk
    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)

    db.delete(doc)
    db.commit()
