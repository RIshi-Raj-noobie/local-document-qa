from typing import Literal

from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    """Request payload for issuing a JWT access token."""

    username: str = Field(..., min_length=1)
    role: Literal["public", "admin"]


class TokenResponse(BaseModel):
    """Response payload containing the issued JWT access token."""

    access_token: str
    token_type: str = "bearer"
    role: str


class QueryRequest(BaseModel):
    """Request payload for querying the RAG pipeline."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    mode: Literal["vector", "keyword", "hybrid"] = "vector"


class SourceChunk(BaseModel):
    """A retrieved document chunk with relevance score and metadata."""

    document_id: int
    filename: str
    page_number: int
    access_role: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    """Response payload containing the generated answer and source citations."""

    answer: str
    citations: list[SourceChunk]
    latency_ms: float
    mode: str
    role: str
