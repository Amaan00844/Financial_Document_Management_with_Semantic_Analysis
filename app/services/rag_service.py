"""
RAG Service — Financial Document Pipeline
==========================================

Indexing pipeline:
  Document → Text Extraction (PyMuPDF) → Chunking (512 tok / 64 overlap)
           → Embeddings → Qdrant upsert

Retrieval pipeline (fixed per assignment spec):
  User Query
      ↓  Embedding
      ↓  Vector Search   →  Top 20 candidates from Qdrant
      ↓  Reranking       →  CrossEncoder / BM25 scores all 20 pairs
      ↓  Top 5 Most Relevant Results

Embedding modes (auto-selected at startup):
  PRIMARY  → SentenceTransformers  all-MiniLM-L6-v2     (real semantic, dim=384)
  FALLBACK → TF-IDF HashingVectorizer                    (offline, fixed dim=256)

Reranker modes (auto-selected at startup):
  PRIMARY  → CrossEncoder  ms-marco-MiniLM-L-6-v2
  FALLBACK → BM25-lite token-overlap scorer

Qdrant API: v1.18+ (uses query_points / FilterSelector)
"""
import os
import math
import logging
from collections import Counter
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings

logger = logging.getLogger(__name__)

# ── Module-level singletons (loaded once on first call) ──────────────────────
_embedder       = None
_reranker       = None
_qdrant_client  = None
_embedding_mode = None   # "sentence_transformers" | "tfidf"

TFIDF_DIM = 256          # fixed output dimension for TF-IDF fallback


# ══════════════════════════════════════════════════════════════════════════════
#  FALLBACK EMBEDDER — TF-IDF HashingVectorizer
#  Zero downloads, always works offline, fixed output dimension.
# ══════════════════════════════════════════════════════════════════════════════

class TFIDFEmbedder:
    """
    Offline embedder using sklearn HashingVectorizer.
    Output dim is always TFIDF_DIM (256) regardless of corpus vocabulary size.
    Vectors are L2-normalised for cosine similarity in Qdrant.
    """

    def __init__(self, dim: int = TFIDF_DIM):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.dim = dim
        self._vec = HashingVectorizer(
            n_features=dim,
            norm="l2",
            alternate_sign=False,
            ngram_range=(1, 2),
        )

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts: List[str], **kwargs) -> np.ndarray:
        return self._vec.transform(texts).toarray().astype("float32")


# ══════════════════════════════════════════════════════════════════════════════
#  FALLBACK RERANKER — BM25-lite token overlap
#  No model download needed. Scores (query, chunk) pairs by token frequency.
# ══════════════════════════════════════════════════════════════════════════════

class BM25Reranker:
    """Offline reranker using BM25-style token overlap scoring."""

    def predict(self, pairs: List[tuple]) -> List[float]:
        scores = []
        for query, doc in pairs:
            q_tokens = set(query.lower().split())
            d_tokens  = doc.lower().split()
            freq      = Counter(d_tokens)
            dlen      = max(len(d_tokens), 1)
            score = sum(
                1 + math.log1p(freq[t] / dlen * 10)
                for t in q_tokens
            )
            scores.append(score)
        return scores


# ══════════════════════════════════════════════════════════════════════════════
#  Singleton getters — lazy-loaded on first use
# ══════════════════════════════════════════════════════════════════════════════

def _get_embedder():
    global _embedder, _embedding_mode
    if _embedder is not None:
        return _embedder

    # Try SentenceTransformers first (requires internet on first run)
    try:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        _embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
        _embedding_mode = "sentence_transformers"
        logger.info("✅ SentenceTransformers embedder ready (dim=384)")
    except Exception as e:
        logger.warning(f"SentenceTransformers unavailable ({e}). Using TF-IDF fallback.")
        _embedder = TFIDFEmbedder(dim=TFIDF_DIM)
        _embedding_mode = "tfidf"
        logger.info(f"✅ TF-IDF HashingVectorizer embedder ready (dim={TFIDF_DIM}, offline)")

    return _embedder


def _get_reranker():
    global _reranker
    if _reranker is not None:
        return _reranker

    # Try CrossEncoder first (requires internet on first run)
    try:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading reranker model: {settings.RERANKER_MODEL}")
        _reranker = CrossEncoder(settings.RERANKER_MODEL)
        logger.info("✅ CrossEncoder reranker ready")
    except Exception as e:
        logger.warning(f"CrossEncoder unavailable ({e}). Using BM25 fallback.")
        _reranker = BM25Reranker()
        logger.info("✅ BM25-lite reranker ready (offline)")

    return _reranker


def _get_qdrant():
    global _qdrant_client
    if _qdrant_client is not None:
        return _qdrant_client

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    dim = _get_embedder().get_sentence_embedding_dimension()

    # Try external Qdrant server first
    try:
        _qdrant_client = QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            timeout=3,
        )
        _qdrant_client.get_collections()   # connectivity ping
        logger.info(f"✅ Connected to Qdrant at {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
    except Exception as e:
        logger.warning(f"Qdrant server unreachable ({e}). Using in-memory Qdrant.")
        _qdrant_client = QdrantClient(":memory:")

    # Create collection if it doesn't exist
    existing = [c.name for c in _qdrant_client.get_collections().collections]
    if settings.QDRANT_COLLECTION not in existing:
        _qdrant_client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        logger.info(f"✅ Created Qdrant collection '{settings.QDRANT_COLLECTION}' (dim={dim})")

    return _qdrant_client


# ══════════════════════════════════════════════════════════════════════════════
#  Text extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_text(file_path: str) -> str:
    """Extract raw text from PDF (via PyMuPDF) or plain text file."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        doc  = fitz.open(file_path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    logger.info(f"Extracted {len(text)} characters from {os.path.basename(file_path)}")
    return text


# ══════════════════════════════════════════════════════════════════════════════
#  Chunking
# ══════════════════════════════════════════════════════════════════════════════

def chunk_text(text: str) -> List[str]:
    """
    Split text into semantic chunks optimised for financial documents.
      - chunk_size=512  characters
      - chunk_overlap=64 characters
      - Splits on: paragraphs → newlines → sentences → words
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=64,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [c.strip() for c in splitter.split_text(text) if len(c.strip()) > 40]
    logger.info(f"Chunked into {len(chunks)} segments")
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
#  Indexing  —  full pipeline: extract → chunk → embed → upsert
# ══════════════════════════════════════════════════════════════════════════════

def index_document(
    document_id: int,
    file_path:   str,
    metadata:    Dict[str, Any],
) -> int:
    """
    Index a document into Qdrant.

    Pipeline:
      file → extract_text → chunk_text → embed → Qdrant upsert

    Returns:
      Number of chunks indexed.
    """
    from qdrant_client.models import PointStruct

    text   = extract_text(file_path)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No usable text could be extracted from this document.")

    embedder   = _get_embedder()
    client     = _get_qdrant()

    logger.info(f"Generating embeddings for {len(chunks)} chunks [{_embedding_mode}]...")
    embeddings = embedder.encode(chunks, show_progress_bar=False, batch_size=32)

    # Build Qdrant points — deterministic IDs from doc_id + chunk index
    points = [
        PointStruct(
            id=abs(hash(f"doc{document_id}-chunk{idx}")) % (2 ** 53),
            vector=vec.tolist(),
            payload={
                "document_id": document_id,
                "chunk_index": idx,
                "chunk_text":  chunk,
                **metadata,          # title, company_name, document_type, uploaded_by
            },
        )
        for idx, (chunk, vec) in enumerate(zip(chunks, embeddings))
    ]

    # Upsert in batches of 64
    for i in range(0, len(points), 64):
        client.upsert(
            collection_name=settings.QDRANT_COLLECTION,
            points=points[i : i + 64],
        )

    logger.info(f"✅ Indexed {len(chunks)} chunks for document_id={document_id}")
    return len(chunks)


# ══════════════════════════════════════════════════════════════════════════════
#  Remove document embeddings
# ══════════════════════════════════════════════════════════════════════════════

def remove_document_embeddings(document_id: int) -> int:
    """
    Delete all Qdrant points for a given document_id.
    Returns the number of chunks removed.
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue, FilterSelector

    client = _get_qdrant()

    # Count existing points first
    results, _ = client.scroll(
        collection_name=settings.QDRANT_COLLECTION,
        scroll_filter=Filter(must=[
            FieldCondition(key="document_id", match=MatchValue(value=document_id))
        ]),
        limit=10_000,
        with_payload=False,
        with_vectors=False,
    )
    count = len(results)

    if count:
        client.delete(
            collection_name=settings.QDRANT_COLLECTION,
            points_selector=FilterSelector(
                filter=Filter(must=[
                    FieldCondition(key="document_id", match=MatchValue(value=document_id))
                ])
            ),
        )

    logger.info(f"Removed {count} chunks for document_id={document_id}")
    return count


# ══════════════════════════════════════════════════════════════════════════════
#  Semantic search  +  reranking
# ══════════════════════════════════════════════════════════════════════════════

def semantic_search(
    query:      str,
    top_k:      int = 5,        # top-5 after reranking  (spec requirement)
    retrieve_k: int = 20,       # top-20 from vector DB  (spec requirement)
    filters:    Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Fixed retrieval pipeline per assignment spec:

      User Query
          ↓  Embedding  (SentenceTransformers / TF-IDF)
          ↓  Vector Search   →  retrieve_k=20 candidates from Qdrant
          ↓  Reranking       →  CrossEncoder / BM25 scores all 20 pairs
          ↓  Top 5 Most Relevant Results

    Args:
      query:      Natural language search query
      top_k:      Number of results to return after reranking (default 5)
      retrieve_k: Number of candidates to retrieve from Qdrant (default 20)
      filters:    Optional metadata filters {key: value}

    Returns:
      (results, actual_retrieved)
        results          — list of ranked chunk dicts (len ≤ top_k)
        actual_retrieved — real count from Qdrant    (len ≤ retrieve_k)
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    embedder     = _get_embedder()
    client       = _get_qdrant()
    query_vector = embedder.encode([query])[0].tolist()

    # ── Step 1: Optional metadata pre-filter ─────────────────────────────────
    qdrant_filter = None
    if filters:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filters.items() if v is not None
        ]
        if conditions:
            qdrant_filter = Filter(must=conditions)

    # ── Step 2: Vector Search → Top 20 candidates ────────────────────────────
    response = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=retrieve_k,           # always 20 (set by router constant RETRIEVE_K)
        with_payload=True,
    )
    hits = response.points          # List[ScoredPoint], len ≤ retrieve_k

    if not hits:
        return [], 0

    actual_retrieved = len(hits)
    logger.info(f"Vector search: retrieved {actual_retrieved} candidates (limit={retrieve_k})")

    # ── Step 3: Reranking → Top 5 ────────────────────────────────────────────
    reranker = _get_reranker()
    pairs    = [(query, h.payload["chunk_text"]) for h in hits]
    scores   = reranker.predict(pairs)   # score all (query, chunk) pairs

    ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)[:top_k]
    logger.info(f"Reranking: {actual_retrieved} candidates → top {len(ranked)} results")

    results = [
        {
            "document_id":    h.payload.get("document_id"),
            "document_title": h.payload.get("title", ""),
            "company_name":   h.payload.get("company_name"),
            "document_type":  h.payload.get("document_type", ""),
            "chunk_text":     h.payload.get("chunk_text", ""),
            "chunk_index":    h.payload.get("chunk_index", 0),
            "score":          round(float(s), 4),
        }
        for h, s in ranked
    ]

    return results, actual_retrieved


# ══════════════════════════════════════════════════════════════════════════════
#  Context retrieval
# ══════════════════════════════════════════════════════════════════════════════

def get_document_context(document_id: int) -> List[Dict[str, Any]]:
    """Return all stored chunks for a document, ordered by chunk_index."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = _get_qdrant()
    results, _ = client.scroll(
        collection_name=settings.QDRANT_COLLECTION,
        scroll_filter=Filter(must=[
            FieldCondition(key="document_id", match=MatchValue(value=document_id))
        ]),
        limit=10_000,
        with_payload=True,
        with_vectors=False,
    )
    return sorted(
        [r.payload for r in results],
        key=lambda p: p.get("chunk_index", 0),
    )


def get_embedding_mode() -> str:
    """Return which embedding backend is currently active."""
    _get_embedder()
    return _embedding_mode or "unknown"
