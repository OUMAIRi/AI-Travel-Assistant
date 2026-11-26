import threading

from ollama import Client

from app.config import OLLAMA_HOST, OLLAMA_TIMEOUT
from app.graph import build_graph
from app.rag.pipeline import rag_answer
from app.rag.resources import RagResources, load_resources

_resources: RagResources | None = None
_lock = threading.Lock()


def _get_resources() -> RagResources:
    global _resources
    with _lock:
        if _resources is None:
            _resources = load_resources()
        return _resources


def _rag(question: str):
    return rag_answer(question, _get_resources())


graph = build_graph(rag_fn=_rag, llm=Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT))