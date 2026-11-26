from dataclasses import dataclass, field

import httpx
from ollama import ResponseError

from app.rag.generate import RagAnswer, generate_answer
from app.rag.resources import RagResources
from app.rag.search import search_documents


class RagError(Exception):
    """Erreur du RAG avec un message exploitable côté API."""


@dataclass
class RagResult:
    answer: RagAnswer
    sources: list[dict] = field(default_factory=list)
    is_simulated: bool = False


def rag_answer(question: str, res: RagResources) -> RagResult:
    try:
        retrieval = search_documents(
            question, res.qdrant, res.dense_model, res.colbert_model
        )
    except ValueError as exc:
        raise RagError(f"Question invalide : {exc}") from exc

    passages = retrieval["reranked"]

    try:
        answer = generate_answer(question, passages, res.llm)
    except (ConnectionError, httpx.TimeoutException, ResponseError) as exc:
        raise RagError(
            "Le modèle de langue est indisponible (Ollama)."
        ) from exc
    except (RuntimeError, ValueError) as exc:
        raise RagError(
            f"Réponse du modèle invalide ou incomplète : {exc}"
        ) from exc

    sources = [
        {
            "id": source_id,
            "chunk_id": passages[source_id - 1].payload["chunk_id"],
            "source": passages[source_id - 1].payload["source"],
            "page": passages[source_id - 1].payload["page"],
        }
        for source_id in sorted(set(answer.source_ids))
    ]

    return RagResult(
        answer=answer,
        sources=sources,
        is_simulated=any(p.payload["is_simulated"] for p in passages),
    )