import httpx

from app.auth import allowed_roles
from app.config import settings
from app.schemas import SourceChunk

_RRF_K = 60


def embed_query(query: str) -> list[float]:
    """Generate an embedding vector for the query using Ollama /api/embed."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/embed"
    payload = {
        "model": settings.ollama_embed_model,
        "input": query,
        "truncate": True,
    }
    response = httpx.post(url, json=payload, timeout=60.0)
    response.raise_for_status()
    return response.json()["embeddings"][0]


def _vector_search(
    conn, query_embedding: list[float], roles: list[str], limit: int
) -> list[tuple[int, SourceChunk]]:
    """Run cosine-similarity search filtered by access_role before ranking."""
    sql = """
        SELECT
            c.id,
            d.id AS document_id,
            d.filename,
            COALESCE(c.page_number, 0) AS page_number,
            d.access_role,
            1 - (c.embedding <=> %s::vector) AS score,
            c.content
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.access_role = ANY(%s)
        ORDER BY c.embedding <=> %s::vector ASC
        LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (query_embedding, roles, query_embedding, limit))
        rows = cur.fetchall()

    return [
        (
            row[0],
            SourceChunk(
                document_id=row[1],
                filename=row[2],
                page_number=row[3],
                access_role=row[4],
                score=float(row[5]),
                snippet=row[6],
            ),
        )
        for row in rows
    ]


def _keyword_search(
    conn, query: str, roles: list[str], limit: int
) -> list[tuple[int, SourceChunk]]:
    """Run full-text search filtered by access_role before ranking."""
    sql = """
        SELECT
            c.id,
            d.id AS document_id,
            d.filename,
            COALESCE(c.page_number, 0) AS page_number,
            d.access_role,
            ts_rank_cd(c.content_tsv, plainto_tsquery('english', %s)) AS score,
            c.content
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.access_role = ANY(%s)
          AND c.content_tsv @@ plainto_tsquery('english', %s)
        ORDER BY score DESC
        LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (query, roles, query, limit))
        rows = cur.fetchall()

    return [
        (
            row[0],
            SourceChunk(
                document_id=row[1],
                filename=row[2],
                page_number=row[3],
                access_role=row[4],
                score=float(row[5]),
                snippet=row[6],
            ),
        )
        for row in rows
    ]


def _rrf_fuse(
    vector_hits: list[tuple[int, SourceChunk]],
    keyword_hits: list[tuple[int, SourceChunk]],
    top_k: int,
) -> list[SourceChunk]:
    """Combine vector and keyword rankings using Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    chunks_by_id: dict[int, SourceChunk] = {}

    for rank, (chunk_id, chunk) in enumerate(vector_hits, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank)
        chunks_by_id[chunk_id] = chunk

    for rank, (chunk_id, chunk) in enumerate(keyword_hits, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank)
        chunks_by_id[chunk_id] = chunk

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
    return [
        chunks_by_id[cid].model_copy(update={"score": scores[cid]})
        for cid in ranked_ids
    ]


def retrieve_chunks(
    conn, query: str, role: str, top_k: int = 3, mode: str = "vector"
) -> list[SourceChunk]:
    """Retrieve top_k authorized chunks using vector, keyword, or hybrid search."""
    roles = allowed_roles(role)

    if mode == "keyword":
        return [chunk for _, chunk in _keyword_search(conn, query, roles, top_k)]

    query_embedding = embed_query(query)
    if mode == "vector":
        return [
            chunk for _, chunk in _vector_search(conn, query_embedding, roles, top_k)
        ]

    if mode == "hybrid":
        fetch_k = max(top_k * 3, 10)
        vector_hits = _vector_search(conn, query_embedding, roles, fetch_k)
        keyword_hits = _keyword_search(conn, query, roles, fetch_k)
        return _rrf_fuse(vector_hits, keyword_hits, top_k)

    raise ValueError(f"Unsupported retrieval mode: {mode}")
