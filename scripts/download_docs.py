import json
import logging
from pathlib import Path
from typing import TypedDict

import httpx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
MANIFEST_PATH = RAW_DIR / "manifest.json"


class DocumentSpec(TypedDict):
    filename: str
    title: str
    source_url: str
    access_role: str


DOCUMENTS: list[DocumentSpec] = [
    {
        "filename": "NIST.SP.800-53r5.pdf",
        "title": "NIST SP 800-53 Rev. 5: Security and Privacy Controls for Information Systems and Organizations",
        "source_url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf",
        "access_role": "public",
    },
    {
        "filename": "NIST.SP.800-63b.pdf",
        "title": "NIST SP 800-63B: Digital Identity Guidelines - Authentication and Lifecycle Management",
        "source_url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf",
        "access_role": "public",
    },
    {
        "filename": "NIST.SP.800-171r2.pdf",
        "title": "NIST SP 800-171 Rev. 2: Protecting Controlled Unclassified Information in Nonfederal Systems",
        "source_url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-171r2.pdf",
        "access_role": "admin",
    },
    {
        "filename": "NIST.SP.800-207.pdf",
        "title": "NIST SP 800-207: Zero Trust Architecture",
        "source_url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf",
        "access_role": "admin",
    },
    {
        "filename": "NIST.CSWP.29.pdf",
        "title": "NIST Cybersecurity Framework (CSF) 2.0",
        "source_url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        "access_role": "public",
    },
    {
        "filename": "rfc9110.txt",
        "title": "RFC 9110: HTTP Semantics",
        "source_url": "https://www.rfc-editor.org/rfc/rfc9110.txt",
        "access_role": "public",
    },
    {
        "filename": "rfc8446.txt",
        "title": "RFC 8446: The Transport Layer Security (TLS) Protocol Version 1.3",
        "source_url": "https://www.rfc-editor.org/rfc/rfc8446.txt",
        "access_role": "public",
    },
    {
        "filename": "rfc7519.txt",
        "title": "RFC 7519: JSON Web Token (JWT)",
        "source_url": "https://www.rfc-editor.org/rfc/rfc7519.txt",
        "access_role": "public",
    },
    {
        "filename": "rfc6749.txt",
        "title": "RFC 6749: The OAuth 2.0 Authorization Framework",
        "source_url": "https://www.rfc-editor.org/rfc/rfc6749.txt",
        "access_role": "admin",
    },
]


def download_file(client: httpx.Client, url: str, dest: Path) -> None:
    """Stream-download a file from url to dest."""
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as response:
        response.raise_for_status()
        with tmp_dest.open("wb") as f:
            for chunk in response.iter_bytes(chunk_size=65536):
                f.write(chunk)
    tmp_dest.replace(dest)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "local-document-qa/1.0"}
    with httpx.Client(timeout=120.0, headers=headers) as client:
        for doc in DOCUMENTS:
            dest = RAW_DIR / doc["filename"]
            if dest.exists() and dest.stat().st_size > 0:
                logger.info("Skipping %s (already exists)", doc["filename"])
                continue

            logger.info("Downloading %s from %s", doc["filename"], doc["source_url"])
            try:
                download_file(client, doc["source_url"], dest)
                size_kb = dest.stat().st_size / 1024
                logger.info("Saved %s (%.1f KB)", doc["filename"], size_kb)
            except httpx.HTTPError as exc:
                logger.error("Failed to download %s: %s", doc["filename"], exc)
                raise

    MANIFEST_PATH.write_text(json.dumps(DOCUMENTS, indent=2), encoding="utf-8")
    logger.info("Wrote manifest with %d documents to %s", len(DOCUMENTS), MANIFEST_PATH)


if __name__ == "__main__":
    main()
