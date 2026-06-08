from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, EmailStr, Field


# ── Auth ──────────────────────────────────────────────────────────────────────

class UserRegister(BaseModel):
    email:     EmailStr
    username:  str = Field(..., min_length=3, max_length=50)
    full_name: Optional[str] = None
    password:  str = Field(..., min_length=6)


class UserLogin(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    user_id:      int
    username:     str
    roles:        List[str] = []


# ── Permission ────────────────────────────────────────────────────────────────

class PermissionBase(BaseModel):
    name:        str
    description: Optional[str] = None


class PermissionOut(PermissionBase):
    id: int

    class Config:
        from_attributes = True


# ── Role ──────────────────────────────────────────────────────────────────────

class RoleCreate(BaseModel):
    name:           str = Field(..., min_length=2, max_length=50)
    description:    Optional[str] = None
    permission_ids: List[int] = []


class RoleOut(BaseModel):
    id:          int
    name:        str
    description: Optional[str]
    permissions: List[PermissionOut] = []

    class Config:
        from_attributes = True


class AssignRoleRequest(BaseModel):
    user_id: int
    role_id: int


# ── User ──────────────────────────────────────────────────────────────────────

class UserOut(BaseModel):
    id:         int
    email:      str
    username:   str
    full_name:  Optional[str]
    is_active:  bool
    created_at: datetime
    roles:      List[RoleOut] = []

    class Config:
        from_attributes = True


# ── Document ──────────────────────────────────────────────────────────────────

class DocumentOut(BaseModel):
    """
    Document metadata returned by all /documents/* endpoints.

    Required fields per spec:
      document_id   → id
      title         → title
      company_name  → company_name
      document_type → document_type  (invoice | report | contract)
      uploaded_by   → uploaded_by
      created_at    → created_at
    """
    id:            int       # document_id
    title:         str
    company_name:  Optional[str]
    document_type: str       # invoice | report | contract
    file_name:     str
    file_size:     Optional[int]
    uploaded_by:   int
    created_at:    datetime
    is_indexed:    bool

    class Config:
        from_attributes = True


class DocumentSearchParams(BaseModel):
    title:         Optional[str] = None
    company_name:  Optional[str] = None
    document_type: Optional[str] = None
    uploaded_by:   Optional[int] = None


# ── RAG ───────────────────────────────────────────────────────────────────────

class IndexResponse(BaseModel):
    document_id:    int
    chunks_indexed: int
    message:        str


class SemanticSearchRequest(BaseModel):
    """
    Request body for POST /rag/search

    The retrieval pipeline is fixed per the assignment spec:
      Vector Search → Top 20 candidates → Reranking → Top 5 results

    Only `query` is required. Filters are optional metadata pre-filters.
    """
    query: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Natural language search query",
        example="financial risk related to high debt ratio",
    )
    document_type: Optional[str] = Field(
        default=None,
        description="Optional pre-filter: invoice | report | contract",
    )
    company_name: Optional[str] = Field(
        default=None,
        description="Optional pre-filter by company name",
    )


class ChunkResult(BaseModel):
    """A single result chunk returned by /rag/search after reranking."""
    document_id:    int
    document_title: str
    company_name:   Optional[str]
    document_type:  str
    chunk_text:     str
    score:          float  # reranker score — higher means more relevant
    chunk_index:    int    # position of this chunk in the original document


class SemanticSearchResponse(BaseModel):
    """
    Response from POST /rag/search

    Pipeline (fixed per assignment spec):
      Embedding → Vector Search → Top 20 → Reranking → Top 5

    Fields:
      total_retrieved   = actual candidates from Qdrant vector search (≤ 20)
      total_after_rerank = results returned after reranking            (≤ 5)
    """
    query:              str
    results:            List[ChunkResult]
    total_retrieved:    int  # Step: Vector Search → Top 20
    total_after_rerank: int  # Step: Reranking     → Top 5


class DocumentContextResponse(BaseModel):
    """All stored chunks for a document, returned in order."""
    document_id:  int
    title:        str
    total_chunks: int
    chunks:       List[dict]
