from datetime import date
from types import SimpleNamespace as NS

from langgraph.checkpoint.memory import MemorySaver

from app.graph import build_graph, run_chat
from app.memory import contextualize, is_follow_up, message_provides
from app.rag.generate import RagAnswer
from app.rag.pipeline import RagResult

TODAY = date(2026, 11, 22)


class FakeRag:
    def __init__(self):
        self.calls = []

    def __call__(self, question):
        self.calls.append(question)
        return RagResult(
            answer=RagAnswer(
                status="answer", answer="Règle documentaire.", source_ids=[1]
            ),
            sources=[{"id": 1, "chunk_id": "doc#1", "source": "doc", "page": 1}],
            is_simulated=True,
        )


class FakeLLM:

    def __init__(self, rewrite="Quel bagage cabine pour le tarif Light ?"):
        self.rewrite = rewrite

    def chat(self, **kwargs):
        content = (
            '{"category": "documentation"}' if kwargs.get("format") else self.rewrite
        )
        return NS(message=NS(content=content), done_reason="stop")


class Conversation:
    def __init__(self, llm=None, thread="t1"):
        self.rag = FakeRag()
        self.app = build_graph(self.rag, llm, checkpointer=MemorySaver())
        self.thread = thread

    def say(self, question, thread=None):
        return run_chat(
            self.app, question, TODAY, thread_id=thread or self.thread
        )



def test_flight_number_answer_completes_the_pending_question():
    c = Conversation()
    first = c.say("À quelle heure part mon vol ?")
    assert first["source"] == "clarification"

    second = c.say("AH1235")
    assert second["source"] == "get_flight_status"
    assert "11:15" in second["answer"]


def test_search_is_completed_over_two_turns():
    c = Conversation()
    assert c.say("Trouve-moi un vol Paris-Alger.")["source"] == "clarification"
    result = c.say("demain")
    assert result["source"] == "search_flights"
    assert "AH1235" in result["answer"]


def test_unrelated_question_drops_the_pending_clarification():
    c = Conversation()
    c.say("À quelle heure part mon vol ?")
    result = c.say("Quels sont les bagages autorisés en cabine ?")
    assert result["source"] == "rag"
    assert result["pending"] is None



def test_last_flight_replaces_my_flight():
    c = Conversation()
    c.say("Quel est le statut du vol AH1235 ?")
    result = c.say("À quelle heure part mon vol ?")
    assert result["source"] == "get_flight_status"
    assert "Je reprends le vol AH1235" in result["answer"]


def test_booking_gives_the_flight_for_next_question():
    c = Conversation()
    c.say("Donne-moi les informations de la réservation ABC123.")
    result = c.say("Quel est le statut de mon vol ?")
    assert result["source"] == "get_flight_status"
    assert "AH1235" in result["answer"]


def test_unknown_flight_is_not_remembered():
    c = Conversation()
    c.say("Quel est le statut du vol AH9999 ?")  
    result = c.say("Quel est le statut de mon vol ?")
    assert result["source"] == "clarification"


def test_conversations_are_isolated_by_thread():
    c = Conversation()
    c.say("Quel est le statut du vol AH1235 ?", thread="a")
    result = c.say("Quel est le statut de mon vol ?", thread="b")
    assert result["source"] == "clarification"


def test_no_memory_without_checkpointer():
    rag = FakeRag()
    app = build_graph(rag)
    run_chat(app, "Quel est le statut du vol AH1235 ?", TODAY)
    result = run_chat(app, "Quel est le statut de mon vol ?", TODAY)
    assert result["source"] == "clarification"



def test_tool_results_do_not_leak_into_next_turn():
    c = Conversation()
    c.say("Quel est le statut du vol AH1235 ?")
    result = c.say("Quels sont les bagages autorisés en cabine ?")
    assert result["source"] == "rag"
    assert result["tool_results"] == {}



def test_history_is_a_sliding_window():
    c = Conversation()
    for _ in range(5):
        result = c.say("Quels sont les bagages autorisés en cabine ?")
    assert len(result["history"]) == 6


def test_follow_up_question_is_rewritten_before_rag():
    c = Conversation(llm=FakeLLM())
    c.say("Quels sont les bagages autorisés en cabine ?")
    c.say("Et pour le tarif Light ?")
    assert c.rag.calls[-1] == "Quel bagage cabine pour le tarif Light ?"


def test_standalone_question_is_not_rewritten():
    c = Conversation(llm=FakeLLM())
    c.say("Quels sont les bagages autorisés en cabine ?")
    c.say("Quelles sont les conditions de remboursement d'un billet ?")
    assert c.rag.calls[-1] == "Quelles sont les conditions de remboursement d'un billet ?"


def test_follow_up_fallback_without_llm_concatenates():
    history = [{"role": "user", "content": "Bagage cabine Standard ?"}]
    assert contextualize("Et Light ?", history, None) == (
        "Bagage cabine Standard ? Et Light ?"
    )


def test_follow_up_detection_and_provides_helpers():
    assert is_follow_up("Et pour le tarif Light ?")
    assert not is_follow_up("Quelles sont les conditions de remboursement ?")
    assert message_provides(["flight_number"], "AH1235", TODAY)
    assert not message_provides(["flight_number"], "merci", TODAY)
