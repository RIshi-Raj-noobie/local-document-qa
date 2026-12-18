from contextlib import contextmanager
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    """Yield a PostgreSQL connection with pgvector registered."""
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        yield conn


def check_db_health() -> bool:
    """Verify database connectivity with a lightweight query."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
    return True
