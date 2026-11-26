import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from app.graph import build_graph
from app.main import create_app
from app.rag.generate import RagAnswer
from app.rag.pipeline import RagResult


def fake_rag(question):
    return RagResult(
        answer=RagAnswer(status="answer", answer="Règle documentaire.", source_ids=[1]),
        sources=[{"id": 1, "chunk_id": "doc#1", "source": "doc", "page": 1}],
        is_simulated=True,
    )


@pytest.fixture
def client():
    graph = build_graph(fake_rag, checkpointer=MemorySaver())
    with TestClient(create_app(graph)) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_tool_question_contract(client):
    r = client.post("/chat", json={"message": "Quel est le statut du vol AH1235 ?"})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "get_flight_status"
    assert "retardé de 45 minutes" in body["answer"]
    assert body["is_simulated"] is True


def test_rag_question_returns_sources(client):
    r = client.post(
        "/chat", json={"message": "Quels sont les bagages autorisés en cabine ?"}
    )
    body = r.json()
    assert body["source"] == "rag"
    assert body["sources"][0]["chunk_id"] == "doc#1"


def test_combined_question_source(client):
    r = client.post(
        "/chat",
        json={"message": "Mon vol AH1236 est annulé. Puis-je demander un remboursement ?"},
    )
    assert r.json()["source"] == "get_flight_status+rag"


def test_session_id_is_generated_and_enables_memory(client):
    first = client.post("/chat", json={"message": "À quelle heure part mon vol ?"}).json()
    assert first["source"] == "clarification"
    assert first["session_id"]

    second = client.post(
        "/chat", json={"message": "AH1235", "session_id": first["session_id"]}
    ).json()
    assert second["source"] == "get_flight_status"
    assert second["session_id"] == first["session_id"]


def test_sessions_are_isolated(client):
    client.post(
        "/chat",
        json={"message": "Quel est le statut du vol AH1235 ?", "session_id": "a"},
    )
    r = client.post(
        "/chat", json={"message": "Quel est le statut de mon vol ?", "session_id": "b"}
    )
    assert r.json()["source"] == "clarification"


def test_empty_message_is_rejected(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422


def test_blank_message_asks_a_question(client):
    r = client.post("/chat", json={"message": "   "})
    assert r.json()["source"] == "clarification"


def test_unexpected_error_returns_500_without_traceback():
    class Broken:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("secret interne")

    with TestClient(create_app(Broken()), raise_server_exceptions=False) as c:
        r = c.post("/chat", json={"message": "bonjour"})
    assert r.status_code == 500
    assert "secret interne" not in r.text
