import json

import numpy as np
from sentence_transformers import SentenceTransformer

from fastembed import LateInteractionTextEmbedding
from tokenizers import Tokenizer


from app.config import (
    CHUNKS_FILE as INPUT_FILE,
    EMBEDDINGS_FILE as OUTPUT_FILE,
    DENSE_MODEL_NAME,
    COLBERT_MODEL_NAME,
    SENTENCE_TRANSFORMERS_CACHE,
    FASTEMBED_CACHE,
)


def main() -> None:
    chunks = json.loads(INPUT_FILE.read_text(encoding="utf-8"))

    if not chunks:
        raise SystemExit("Aucun passage à encoder.")

    print(f"Chargement sur CPU : {DENSE_MODEL_NAME}")

    model = SentenceTransformer(
        DENSE_MODEL_NAME,
        device="cpu",
        cache_folder=str(SENTENCE_TRANSFORMERS_CACHE),
    )

    inputs = [f"passage: {chunk['text']}" for chunk in chunks]
    token_counts = []

    for chunk, text in zip(chunks, inputs, strict=True):
        token_ids = model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]

        count = len(token_ids)
        token_counts.append(count)

        if count > model.max_seq_length:
            raise ValueError(
                f"Passage trop long : {chunk['chunk_id']} "
                f"({count} tokens, limite {model.max_seq_length}). "
                "Il faut adapter le découpage."
            )

    vectors = model.encode(
        inputs,
        batch_size=4,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    if vectors.shape != (len(chunks), 384):
        raise ValueError(f"Dimensions inattendues : {vectors.shape}")

    if not np.isfinite(vectors).all():
        raise ValueError("Les vecteurs contiennent des valeurs invalides.")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Les vecteurs ne sont pas correctement normalisés.")

    print(f"\nChargement sur CPU : {COLBERT_MODEL_NAME}")

    colbert_model = LateInteractionTextEmbedding(
        model_name=COLBERT_MODEL_NAME,
        cache_dir=str(FASTEMBED_CACHE),
        providers=["CPUExecutionProvider"],
        threads=4,
    )

    tokenizer = Tokenizer.from_str(
        colbert_model.model.tokenizer.to_str()
    )
    tokenizer.no_padding()

    for chunk in chunks:
        encoding = tokenizer.encode(chunk["text"])

        if encoding.overflowing:
            raise ValueError(
                f"Passage tronqué par le tokenizer mLateOn : "
                f"{chunk['chunk_id']}. Adaptez le découpage."
            )

    colbert_vectors = list(
        colbert_model.passage_embed(
            [chunk["text"] for chunk in chunks],
            batch_size=1,
        )
    )

    if len(colbert_vectors) != len(chunks):
        raise ValueError("Nombre de représentations mLateOn incorrect.")

    for chunk, matrix in zip(chunks, colbert_vectors, strict=True):
        if (
            matrix.ndim != 2
            or matrix.shape[0] == 0
            or matrix.shape[1] != 128
        ):
            raise ValueError(
                f"Dimensions mLateOn invalides pour "
                f"{chunk['chunk_id']} : {matrix.shape}"
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"Valeurs mLateOn invalides : {chunk['chunk_id']}"
            )

        print(
            f"{chunk['chunk_id']} | "
            f"colbert={matrix.shape}"
        )

    points = []

    for chunk, vector, matrix, count, norm in zip(
        chunks,
        vectors,
        colbert_vectors,
        token_counts,
        norms,
        strict=True,
    ):
        points.append({
            **chunk,
            "dense": vector.tolist(),
            "colbert": matrix.tolist(),
        })

        print(
            f"{chunk['chunk_id']} | "
            f"E5={count} tokens | "
            f"dense={vector.shape} | "
            f"colbert={matrix.shape} | "
            f"norme dense={norm:.6f}"
        )

    result = {
        "models": {
            "dense": DENSE_MODEL_NAME,
            "colbert": COLBERT_MODEL_NAME,
        },
        "points": points,
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"\nOK : {len(points)} passages encodés avec E5 et mLateOn.")
    print(f"Résultat enregistré dans : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()