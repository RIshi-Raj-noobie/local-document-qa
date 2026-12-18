import pytest
from fastapi.testclient import TestClient

from app.auth import create_access_token
from app.main import app

ADMIN_ONLY_FILENAMES = {
    "NIST.SP.800-171r2.pdf",
    "NIST.SP.800-207.pdf",
    "rfc6749.txt",
}

ADMIN_QUERIES = [
    ("Zero Trust Architecture", "NIST.SP.800-207.pdf"),
    ("CUI", "NIST.SP.800-171r2.pdf"),
    ("OAuth 2.0 authorization code grant", "rfc6749.txt"),
]

RETRIEVAL_MODES = ["vector", "keyword", "hybrid"]

client = TestClient(app)


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


@pytest.mark.parametrize("method,path", [("GET", "/documents"), ("POST", "/query")])
def test_protected_endpoints_reject_missing_jwt(method: str, path: str) -> None:
    kwargs = {"json": {"question": "What is Zero Trust?"}} if method == "POST" else {}
    response = client.request(method, path, **kwargs)
    assert response.status_code == 401


@pytest.mark.parametrize("method,path", [("GET", "/documents"), ("POST", "/query")])
def test_protected_endpoints_reject_malformed_jwt(method: str, path: str) -> None:
    kwargs = {"json": {"question": "What is Zero Trust?"}} if method == "POST" else {}
    response = client.request(
        method,
        path,
        headers=_auth_header("not.a.valid.jwt"),
        **kwargs,
    )
    assert response.status_code == 401


@pytest.mark.parametrize("method,path", [("GET", "/documents"), ("POST", "/query")])
def test_protected_endpoints_reject_expired_jwt(method: str, path: str) -> None:
    expired_token = create_access_token(
        username="expired-user",
        role="public",
        expires_minutes=-5,
    )
    kwargs = {"json": {"question": "What is Zero Trust?"}} if method == "POST" else {}
    response = client.request(
        method,
        path,
        headers=_auth_header(expired_token),
        **kwargs,
    )
    assert response.status_code == 401


def test_rbac_documents_isolation_public() -> None:
    token = create_access_token(username="public-user", role="public")
    response = client.get("/documents", headers=_auth_header(token))
    assert response.status_code == 200

    docs = response.json()
    assert len(docs) == 6
    for doc in docs:
        assert doc["access_role"] == "public"
        assert doc["filename"] not in ADMIN_ONLY_FILENAMES


def test_rbac_documents_isolation_admin() -> None:
    token = create_access_token(username="admin-user", role="admin")
    response = client.get("/documents", headers=_auth_header(token))
    assert response.status_code == 200

    docs = response.json()
    assert len(docs) == 9
    roles = {doc["access_role"] for doc in docs}
    filenames = {doc["filename"] for doc in docs}
    assert roles == {"public", "admin"}
    assert ADMIN_ONLY_FILENAMES.issubset(filenames)


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
@pytest.mark.parametrize("question,expected_admin_file", ADMIN_QUERIES)
def test_rbac_retrieval_leak_prevention_public(
    mode: str,
    question: str,
    expected_admin_file: str,
) -> None:
    token = create_access_token(username="public-user", role="public")
    response = client.post(
        "/query",
        headers=_auth_header(token),
        json={"question": question, "top_k": 5, "mode": mode},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["role"] == "public"
    for citation in data["citations"]:
        assert citation["access_role"] != "admin"
        assert citation["filename"] not in ADMIN_ONLY_FILENAMES


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
@pytest.mark.parametrize("question,expected_admin_file", ADMIN_QUERIES)
def test_rbac_retrieval_allows_admin(
    mode: str,
    question: str,
    expected_admin_file: str,
) -> None:
    token = create_access_token(username="admin-user", role="admin")
    response = client.post(
        "/query",
        headers=_auth_header(token),
        json={"question": question, "top_k": 5, "mode": mode},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["role"] == "admin"
    returned_filenames = {c["filename"] for c in data["citations"]}
    assert expected_admin_file in returned_filenames


def test_query_returns_answer_citations_and_latency() -> None:
    token = create_access_token(username="admin-user", role="admin")
    response = client.post(
        "/query",
        headers=_auth_header(token),
        json={"question": "What is Zero Trust Architecture?", "top_k": 3, "mode": "hybrid"},
    )
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["answer"], str)
    assert len(data["answer"].strip()) > 0
    assert data["latency_ms"] > 0
    assert len(data["citations"]) > 0
    for citation in data["citations"]:
        assert isinstance(citation["filename"], str) and len(citation["filename"]) > 0
        assert isinstance(citation["page_number"], int) and citation["page_number"] >= 1
