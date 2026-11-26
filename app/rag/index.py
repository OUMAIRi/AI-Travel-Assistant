import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models


from app.config import EMBEDDINGS_FILE as INPUT_FILE, QDRANT_PATH, COLLECTION_NAME


def main(recreate: bool = False) -> None:
    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    records = data["points"]

    if not records:
        raise SystemExit("Aucun passage à indexer.")

    points = []
    seen_ids = set()

    for record in records:
        point_id = str(uuid5(NAMESPACE_URL, record["chunk_id"]))

        if point_id in seen_ids:
            raise ValueError(f"Identifiant dupliqué : {record['chunk_id']}")

        seen_ids.add(point_id)

        dense = np.asarray(record["dense"], dtype=np.float32)
        colbert = np.asarray(record["colbert"], dtype=np.float32)

        if dense.shape != (384,):
            raise ValueError(f"Vecteur dense invalide : {record['chunk_id']}")

        if (
            colbert.ndim != 2
            or colbert.shape[0] == 0
            or colbert.shape[1] != 128
        ):
            raise ValueError(f"Matrice invalide : {record['chunk_id']}")

        if not np.isfinite(dense).all() or not np.isfinite(colbert).all():
            raise ValueError(f"Valeurs invalides : {record['chunk_id']}")

        points.append(
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": dense.tolist(),
                    "colbert": colbert.tolist(),
                },
                payload={
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "source": record["source"],
                    "page": record["page"],
                    "is_simulated": record["is_simulated"],
                    "embedding_models": data["models"],
                },
            )
        )

    client = QdrantClient(path=str(QDRANT_PATH))

    try:
        if recreate and client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
            print(f"Collection {COLLECTION_NAME} supprimée.")
        if client.collection_exists(COLLECTION_NAME):
            raise SystemExit(
                f"La collection {COLLECTION_NAME} existe déjà. "
                "Relancez avec --recreate pour réindexer."
            )

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE,
                ),
                "colbert": models.VectorParams(
                    size=128,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM,
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),
                ),
            },
        )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

        count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        if count != len(points):
            raise ValueError(
                f"Nombre de points incorrect : {count}/{len(points)}"
            )

        stored = client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[points[0].id],
            with_payload=True,
            with_vectors=True,
        )[0]

        if stored.payload != points[0].payload:
            raise ValueError("Les métadonnées relues diffèrent de l'entrée.")

        dense_shape = np.asarray(stored.vector["dense"]).shape
        colbert_shape = np.asarray(stored.vector["colbert"]).shape

        if dense_shape != (384,) or colbert_shape != (
            len(records[0]["colbert"]), 128
        ):
            raise ValueError("Les dimensions relues sont incorrectes.")

        print(f"Collection : {COLLECTION_NAME}")
        print(f"Points enregistrés : {count}")
        print(f"Point relu : {stored.payload['chunk_id']}")
        print(f"dense : {dense_shape}")
        print(f"colbert : {colbert_shape}")
        print(f"Document simulé : {stored.payload['is_simulated']}")
        print(f"Stockage : {QDRANT_PATH}")
        print("OK : indexation et relecture terminées.")

    finally:
        client.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Supprime et recrée la collection avant l'indexation.",
    )
    main(recreate=parser.parse_args().recreate)