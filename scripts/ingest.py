import argparse
import sys

from app.rag import chunk, embed, extract, index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulated", action="store_true")
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()

    sys.argv = [sys.argv[0]] + (["--simulated"] if args.simulated else [])
    extract.main()
    chunk.main()
    embed.main()
    index.main(recreate=args.recreate)


if __name__ == "__main__":
    main()