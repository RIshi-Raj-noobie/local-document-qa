import httpx

from app.config import settings
from app.schemas import SourceChunk

_SYSTEM_PROMPT = (
    "You are a helpful document question-answering assistant. "
    "Answer the user's question using ONLY the provided context. "
    "Cite every claim inline using the format [filename, p. page_number]. "
    "If the provided context does not contain the answer, clearly state that "
    "the context does not contain enough information to answer the question."
)


def generate_answer(question: str, chunks: list[SourceChunk]) -> str:
    """Generate a grounded answer from retrieved chunks via Ollama /api/chat."""
    if not chunks:
        return "No authorized documents matched your query."

    context_blocks = [
        f"[{chunk.filename}, p. {chunk.page_number}]\n{chunk.snippet}"
        for chunk in chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_chat_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {question}",
            },
        ],
    }
    response = httpx.post(url, json=payload, timeout=120.0)
    response.raise_for_status()
    return response.json()["message"]["content"]
