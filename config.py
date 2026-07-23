LLM_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"

COLLECTION_NAME = "rms_manuals"
CHROMA_PATH = "./chroma_db"
MANUALS_DIR = "./data/manuals"

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

TOP_K = 8
MMR_FETCH_K = 20

CHAT_HISTORY_LIMIT = 6

STREAM_NODES = frozenset({"generate", "generate_direct"})
