import argparse
import json
from pathlib import Path
from pypdf import PdfReader

from app.config import BASE_DIR, RAW_DIR as INPUT_DIR, PAGES_FILE as OUTPUT_FILE


def extract_pdf(pdf_path: Path, is_simulated: bool) -> list[dict]:
    records = []

    with pdf_path.open("rb") as pdf_file:
        reader = PdfReader(pdf_file)

        if reader.is_encrypted:
            raise ValueError(
                f"PDF chiffré : {pdf_path.name}. "
                "Utilisez une copie déchiffrée autorisée."
            )

        for page_number, page in enumerate(reader.pages, start=1):
            text = ( page.extract_text(extraction_mode="layout") or ""
            ).strip()
            record = {
                "source": pdf_path.relative_to(BASE_DIR).as_posix(),
                "page": page_number,
                "text": text,
                "is_simulated": is_simulated,
            }
            records.append(record)

            status = "OK" if text else "ATTENTION : aucun texte extrait"
            print(
                f"{pdf_path.name} | page {page_number} | "
                f"{len(text)} caractères | {status}"
            )

    return records


SIMULATED_DIR = "simulated"


def is_simulated_file(pdf_path: Path, force: bool) -> bool:
    folders = pdf_path.relative_to(INPUT_DIR).parts[:-1]
    return force or SIMULATED_DIR in folders


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulated",
        action="store_true",
        help="Force tous les documents à être marqués simulés (sinon : seulement data/raw/simulated/).",
    )
    args = parser.parse_args()

    pdf_paths = sorted(
        path for path in INPUT_DIR.rglob("*.pdf") if path.is_file()
    )

    if not pdf_paths:
        raise SystemExit("Aucun PDF trouvé dans data/raw.")

    records = []
    for pdf_path in pdf_paths:
        records.extend(
            extract_pdf(pdf_path, is_simulated_file(pdf_path, args.simulated))
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    nonempty_pages = sum(bool(record["text"]) for record in records)
    print(f"\nPages avec texte : {nonempty_pages}/{len(records)}")
    print(f"Résultat enregistré dans : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()