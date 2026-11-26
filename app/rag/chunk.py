import json
import re

from app.config import PAGES_FILE as INPUT_FILE, CHUNKS_FILE as OUTPUT_FILE, MAX_WORDS, OVERLAP_WORDS



def split_paragraph(
    text: str,
    max_words: int,
    overlap_words: int,
) -> list[str]:
    if not 0 <= overlap_words < max_words:
        raise ValueError(
            "Le chevauchement doit être positif ou nul et inférieur à la taille maximale."
        )

    words = text.split()
    passages = []
    start = 0

    while start < len(words):
        end = min(start + max_words, len(words))
        passages.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap_words

    return passages


def chunk_page(page: dict) -> list[dict]:
    paragraphs = re.split(r"\n[ \t]*\n+", page["text"].strip())
    chunks = []

    for paragraph in paragraphs:
        passages = split_paragraph(
            paragraph,
            MAX_WORDS,
            OVERLAP_WORDS,
        )

        for text in passages:
            chunk_number = len(chunks) + 1

            chunks.append({
                "chunk_id": (
                    f"{page['source']}"
                    f"#page={page['page']}"
                    f"#chunk={chunk_number}"
                ),
                "source": page["source"],
                "page": page["page"],
                "text": text,
                "is_simulated": page["is_simulated"],
            })

    return chunks


def main() -> None:
    pages = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    chunks = []

    for page in pages:
        if not page["text"].strip():
            print(
                f"Page ignorée, sans texte : "
                f"{page['source']} | page {page['page']}"
            )
            continue

        chunks.extend(chunk_page(page))

    if not chunks:
        raise SystemExit(
            "Aucun passage produit : vérifiez l'extraction."
        )

    OUTPUT_FILE.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for chunk in chunks:
        print(f"\n{chunk['chunk_id']}")
        print(f"{len(chunk['text'].split())} mots")
        print(chunk["text"])

    print(f"\nTotal : {len(chunks)} passages")
    print(f"Résultat enregistré dans : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()