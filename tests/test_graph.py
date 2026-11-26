from datetime import date

import pytest

from app.graph import build_graph, run_chat
from app.rag.generate import RagAnswer
from app.rag.pipeline import RagError, RagResult

TODAY = date(2026, 11, 22)


class FakeRag:
    def __init__(self, status="answer", error=None):
        self.calls = []
        self.status = status
        self.error = error

    def __call__(self, question):
        self.calls.append(question)
        if self.error:
            raise RagError(self.error)
        return RagResult(
            answer=RagAnswer(
                status=self.status,
                answer="Règle documentaire.",
                source_ids=[1] if self.status == "answer" else [],
            ),
            sources=[{"id": 1, "chunk_id": "doc#1", "source": "doc", "page": 1}],
            is_simulated=True,
        )


def chat(question, rag=None):
    rag = rag or FakeRag()
    return run_chat(build_graph(rag), question, TODAY), rag


def test_documentation_question_uses_rag_only():
    result, rag = chat("Quels sont les bagages autorisés en cabine ?")
    assert result["source"] == "rag"
    assert len(rag.calls) == 1
    assert "tool_results" not in result or not result["tool_results"]


def test_flight_status_uses_tool_and_not_rag():
    result, rag = chat("Quel est le statut du vol AH1235 ?")
    assert result["source"] == "get_flight_status"
    assert rag.calls == []
    assert "retardé de 45 minutes" in result["answer"]
    assert "11:15" in result["answer"]


def test_booking_and_airport_and_search():
    assert chat("Infos de la réservation ABC123")[0]["source"] == "get_booking"
    assert chat("Informations sur l'aéroport CDG")[0]["source"] == "get_airport_info"
    result, _ = chat("Trouve-moi un vol Paris-Alger demain.")
    assert result["source"] == "search_flights"
    assert "AH1235" in result["answer"] and "AH1236" not in result["answer"]


def test_missing_parameter_asks_for_clarification_without_any_call():
    result, rag = chat("Quel est le statut de mon vol ?")
    assert result["source"] == "clarification"
    assert "numéro du vol" in result["answer"]
    assert rag.calls == []


def test_combined_question_calls_tool_then_rag():
    result, rag = chat(
        "Mon vol AH1236 est annulé. Puis-je demander un remboursement ?"
    )
    assert result["source"] == "get_flight_status+rag"
    assert len(rag.calls) == 1
    assert "annulé" in result["answer"]
    assert "Règle documentaire." in result["answer"]  # repli sans LLM


def test_unknown_flight_is_reported_not_invented():
    result, _ = chat("Quel est le statut du vol AH9999 ?")
    assert "introuvable" in result["answer"]


def test_rag_error_is_returned_as_message():
    result, _ = chat(
        "Quels sont les bagages autorisés en cabine ?",
        FakeRag(error="Le modèle de langue est indisponible (Ollama)."),
    )
    assert "indisponible" in result["answer"]


def test_combined_with_rag_error_keeps_tool_answer():
    result, _ = chat(
        "Mon vol AH1236 est annulé. Puis-je demander un remboursement ?",
        FakeRag(error="Ollama indisponible"),
    )
    assert "annulé" in result["answer"]
    assert "n'a pas pu être consultée" in result["answer"]


def test_tools_are_flagged_simulated():
    result, _ = chat("Quel est le statut du vol AH1235 ?")
    assert result["is_simulated"] is True




class FakeLLM:

    def __init__(self, category):
        from types import SimpleNamespace as NS

        self._ns = NS
        self.category = category
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        return self._ns(
            message=self._ns(content='{"category": "%s"}' % self.category),
            done_reason="stop",
        )


def chat_with_llm(question, rag, llm):
    return run_chat(build_graph(rag, llm), question, TODAY)


def test_rescue_asks_for_flight_number_when_rag_finds_nothing():
    llm = FakeLLM("flight_status")
    result = chat_with_llm(
        "Quels sont les bagages autorisés en cabine ?",
        FakeRag(status="unavailable"),
        llm,
    )
    assert result["source"] == "clarification"
    assert "numéro du vol" in result["answer"]


def test_rescue_keeps_rag_answer_when_llm_says_documentation():
    result = chat_with_llm(
        "Quels sont les bagages autorisés en cabine ?",
        FakeRag(status="unavailable"),
        FakeLLM("documentation"),
    )
    assert result["source"] == "rag"
    assert "Règle documentaire." in result["answer"]


def test_no_rescue_when_rag_answers():
    llm = FakeLLM("flight_status")
    result = chat_with_llm(
        "Quels sont les bagages autorisés en cabine ?", FakeRag(), llm
    )
    assert result["source"] == "rag"
    assert llm.calls == 0  


def test_no_rescue_without_llm():
    result = run_chat(
        build_graph(FakeRag(status="unavailable")),
        "Quels sont les bagages autorisés en cabine ?",
        TODAY,
    )
    assert result["source"] == "rag"
