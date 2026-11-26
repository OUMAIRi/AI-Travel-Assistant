from fastembed import LateInteractionTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from app.config import COLLECTION_NAME


def search_documents(
    question: str,
    client: QdrantClient,
    dense_model: SentenceTransformer,
    colbert_model: LateInteractionTextEmbedding,
    candidate_limit: int = 3,
    final_limit: int = 2,
) -> dict:
    question = question.strip()

    if not question:
        raise ValueError("La question est vide.")

    if not 1 <= final_limit <= candidate_limit:
        raise ValueError(
            "Il faut 1 <= final_limit <= candidate_limit."
        )

    dense_input = f"query: {question}"

    token_ids = dense_model.tokenizer(
        dense_input,
        truncation=False,
        add_special_tokens=True,
    )["input_ids"]

    if len(token_ids) > dense_model.max_seq_length:
        raise ValueError("La question dépasse la limite de tokens E5.")

    dense_query = dense_model.encode(
        dense_input,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    colbert_query = next(colbert_model.query_embed(question))

    dense_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=dense_query.tolist(),
        using="dense",
        limit=candidate_limit,
        with_payload=True,
        with_vectors=False,
    ).points

    if not dense_results:
        return {"dense": [], "reranked": []}

    candidate_ids = [point.id for point in dense_results]

    reranked_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=colbert_query.tolist(),
        using="colbert",
        query_filter=models.Filter(
            must=[
                models.HasIdCondition(has_id=candidate_ids),
            ]
        ),
        limit=final_limit,
        with_payload=True,
        with_vectors=False,
    ).points

    if not {point.id for point in reranked_results}.issubset(
        set(candidate_ids)
    ):
        raise RuntimeError("Le reranking a retourné un autre candidat.")

    return {
        "dense": dense_results,
        "reranked": reranked_results,
    }