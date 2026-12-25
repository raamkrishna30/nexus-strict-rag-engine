import os

LLM_MODEL = "qwen2.5"
EMBED_MODEL = "nomic-embed-text"
CHROMA_DB_PATH = os.path.join(os.getcwd(), "chroma_db")
COLLECTION_NAME = "nexus_rag_docs"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
