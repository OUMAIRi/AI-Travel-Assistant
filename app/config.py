from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PAGES_FILE = PROCESSED_DIR / "pages.json"
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.json"
QDRANT_PATH = BASE_DIR / "data" / "qdrant"
COLLECTION_NAME = "travel_documents"

DENSE_MODEL_NAME = "intfloat/multilingual-e5-small"
COLBERT_MODEL_NAME = "lightonai/mLateOn"
SENTENCE_TRANSFORMERS_CACHE = BASE_DIR / "models" / "sentence_transformers"
FASTEMBED_CACHE = BASE_DIR / "models" / "fastembed"

MAX_HISTORY = 6 
MAX_WORDS = 100
OVERLAP_WORDS = 20

LLM_MODEL_NAME = "gemma4:e2b"
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_TIMEOUT = 180.0
