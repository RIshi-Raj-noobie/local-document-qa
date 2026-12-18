import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import tiktoken
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from app.db import get_connection  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
ENCODING_NAME = "cl100k_base"
LINES_PER_TEXT_PAGE = 55
EMBED_DIM = 768


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    token_count: int
    content: str


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Extract text page-by-page from a PDF file."""
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((idx, text))
    return pages


def extract_txt_pages(path: Path) -> list[tuple[int, str]]:
    """Extract text page-by-page from a plain text RFC file."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if "\f" in raw:
        raw_pages = raw.split("\f")
        return [(idx, page) for idx, page in enumerate(raw_pages, start=1) if page.strip()]

    lines = raw.splitlines()
    pages: list[tuple[int, str]] = []
    for page_num, start in enumerate(range(0, len(lines), LINES_PER_TEXT_PAGE), start=1):
        page_text = "\n".join(lines[start : start + LINES_PER_TEXT_PAGE])
        if page_text.strip():
            pages.append((page_num, page_text))
    return pages


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Dispatch page extraction based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_pages(path)
    if suffix == ".txt":
        return extract_txt_pages(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def chunk_pages(
    pages: list[tuple[int, str]],
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Split page texts into token-bounded overlapping chunks."""
    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap
    chunk_idx = 0

    for page_number, text in pages:
        cleaned = text.strip()
        if not cleaned:
            continue

        tokens = encoding.encode(cleaned)
        if not tokens:
            continue

        for start in range(0, len(tokens), step):
            window = tokens[start : start + chunk_size]
            if not window:
                break
            chunk_text = encoding.decode(window).strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_idx,
                        page_number=page_number,
                        token_count=len(window),
                        content=chunk_text,
                    )
                )
                chunk_idx += 1
            if start + chunk_size >= len(tokens):
                break

    return chunks


def get_embedding(
    client: httpx.Client,
    text: str,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> list[float]:
    """Request a 768-dim embedding from Ollama with retries."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/embed"
    payload = {"model": settings.ollama_embed_model, "input": text,"truncate": True}

    for attempt in range(1, max_retries + 1):
        try:
            response = client.post(url, json=payload)
            response.raise_for_status()
            embedding = response.json()["embeddings"][0]
            if len(embedding) != EMBED_DIM:
                raise ValueError(f"Expected {EMBED_DIM}-dim embedding, got {len(embedding)}")
            return embedding
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Embedding failed after {max_retries} attempts: {exc}") from exc
            sleep_time = backoff_seconds * (2 ** (attempt - 1))
            logger.warning("Embedding attempt %d failed (%s); retrying in %.1fs", attempt, exc, sleep_time)
            time.sleep(sleep_time)

    raise RuntimeError("Unreachable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest documents into PostgreSQL with pgvector embeddings.")
    parser.add_argument("--chunk-size", type=int, default=400, help="Target chunk size in tokens (default: 400)")
    parser.add_argument("--chunk-overlap", type=int, default=50, help="Token overlap between chunks (default: 50)")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Truncate documents and chunks tables before ingesting",
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        parser.error("--chunk-overlap must be >= 0 and < --chunk-size")
    return args


def main() -> None:
    args = parse_args()
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found at {MANIFEST_PATH}. Run scripts/download_docs.py first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    encoding = tiktoken.get_encoding(ENCODING_NAME)

    total_docs = 0
    total_pages = 0
    total_chunks = 0

    with get_connection() as conn, httpx.Client(timeout=60.0) as http_client:
        if args.reset:
            logger.info("Resetting documents and chunks tables...")
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE chunks, documents RESTART IDENTITY CASCADE")
            conn.commit()

        for entry in manifest:
            filename = entry["filename"]
            file_path = RAW_DIR / filename
            if not file_path.exists():
                logger.warning("File %s missing from %s; skipping", filename, RAW_DIR)
                continue

            if not args.reset:
                with conn.cursor() as cur:
                    cur.execute("SELECT id FROM documents WHERE filename = %s", (filename,))
                    if cur.fetchone() is not None:
                        logger.info("Skipping %s (already ingested)", filename)
                        continue

            logger.info("Processing %s...", filename)
            pages = extract_pages(file_path)
            doc_pages = len(pages)
            chunks = chunk_pages(pages, encoding, args.chunk_size, args.chunk_overlap)

            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (filename, title, source_url, access_role, total_pages)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        filename,
                        entry.get("title"),
                        entry.get("source_url"),
                        entry.get("access_role", "public"),
                        doc_pages,
                    ),
                )
                doc_id = cur.fetchone()[0]

                for chunk in chunks:
                    embedding = get_embedding(http_client, chunk.content)
                    cur.execute(
                        """
                        INSERT INTO chunks (document_id, chunk_index, page_number, token_count, content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            doc_id,
                            chunk.chunk_index,
                            chunk.page_number,
                            chunk.token_count,
                            chunk.content,
                            embedding,
                        ),
                    )

            conn.commit()
            total_docs += 1
            total_pages += doc_pages
            total_chunks += len(chunks)
            logger.info("Indexed %s: %d pages, %d chunks", filename, doc_pages, len(chunks))

    print(f"Ingestion complete: {total_docs} documents, {total_pages} pages, {total_chunks} chunks indexed.")


if __name__ == "__main__":
    main()
