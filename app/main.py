import time

from fastapi import Depends, FastAPI, HTTPException, status

from app.auth import allowed_roles, create_access_token, get_current_user
from app.db import check_db_health, get_connection
from app.generation import generate_answer
from app.retrieval import retrieve_chunks
from app.schemas import QueryRequest, QueryResponse, TokenRequest, TokenResponse

app = FastAPI(title="Local Document QA", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint verifying database connectivity."""
    try:
        check_db_health()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {exc}",
        ) from exc
    return {"status": "ok", "database": "ok"}


@app.post("/auth/token", response_model=TokenResponse)
def issue_token(request: TokenRequest) -> TokenResponse:
    """Issue a signed JWT access token for the requested username and role."""
    token = create_access_token(username=request.username, role=request.role)
    return TokenResponse(access_token=token, role=request.role)


@app.post("/query", response_model=QueryResponse)
def query_documents(
    request: QueryRequest,
    role: str = Depends(get_current_user),
) -> QueryResponse:
    """Retrieve authorized document chunks and generate a grounded answer."""
    start = time.perf_counter()
    with get_connection() as conn:
        chunks = retrieve_chunks(
            conn=conn,
            query=request.question,
            role=role,
            top_k=request.top_k,
            mode=request.mode,
        )
    answer = generate_answer(question=request.question, chunks=chunks)
    latency_ms = (time.perf_counter() - start) * 1000.0
    return QueryResponse(
        answer=answer,
        citations=chunks,
        latency_ms=round(latency_ms, 2),
        mode=request.mode,
        role=role,
    )


@app.get("/documents")
def list_documents(role: str = Depends(get_current_user)) -> list[dict]:
    """Return documents visible to the authenticated user's role."""
    roles = allowed_roles(role)
    sql = """
        SELECT id, filename, title, source_url, access_role, total_pages, created_at
        FROM documents
        WHERE access_role = ANY(%s)
        ORDER BY id ASC
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (roles,))
            rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "filename": row[1],
            "title": row[2],
            "source_url": row[3],
            "access_role": row[4],
            "total_pages": row[5],
            "created_at": row[6].isoformat() if row[6] else None,
        }
        for row in rows
    ]
