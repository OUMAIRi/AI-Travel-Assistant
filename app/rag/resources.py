from dataclasses import dataclass

from fastembed import LateInteractionTextEmbedding
from ollama import Client
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from app.config import (
    COLBERT_MODEL_NAME,
    COLLECTION_NAME,
    DENSE_MODEL_NAME,
    FASTEMBED_CACHE,
    OLLAMA_HOST,
    OLLAMA_TIMEOUT,
    QDRANT_PATH,
    SENTENCE_TRANSFORMERS_CACHE,
)


@dataclass
class RagResources:
    qdrant: QdrantClient
    dense_model: SentenceTransformer
    colbert_model: LateInteractionTextEmbedding
    llm: Client

    def close(self) -> None:
        self.qdrant.close()


def load_resources() -> RagResources:
    qdrant = QdrantClient(path=str(QDRANT_PATH))

    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.close()
        raise RuntimeError(
            "Collection documentaire absente : lancez "
            "`python -m scripts.ingest --recreate` d'abord."
        )

    return RagResources(
        qdrant=qdrant,
        dense_model=SentenceTransformer(
            DENSE_MODEL_NAME,
            device="cpu",
            cache_folder=str(SENTENCE_TRANSFORMERS_CACHE),
        ),
        colbert_model=LateInteractionTextEmbedding(
            model_name=COLBERT_MODEL_NAME,
            cache_dir=str(FASTEMBED_CACHE),
            providers=["CPUExecutionProvider"],
            threads=4,
        ),
        llm=Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT),
    )