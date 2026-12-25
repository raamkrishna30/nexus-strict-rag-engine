import chromadb
import ollama
import uuid
from config import CHROMA_DB_PATH, COLLECTION_NAME, EMBED_MODEL

def get_chroma_collection():
    """Initialize or retrieve the persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)

def get_embedding(text):
    """Generate vector embeddings locally using Ollama."""
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]

def index_chunks(chunks, source_name):
    """Embed and store document chunks in ChromaDB."""
    collection = get_chroma_collection()
    for chunk in chunks:
        emb = get_embedding(chunk)
        doc_id = str(uuid.uuid4())
        collection.add(
            ids=[doc_id],
            embeddings=[emb],
            documents=[chunk],
            metadatas=[{"source": source_name}]
        )
    return len(chunks)

def query_vector_db(query, n_results=4):
    """Retrieve the top-K most relevant chunks from ChromaDB."""
    collection = get_chroma_collection()
    if collection.count() == 0:
        return ""

    query_emb = get_embedding(query)
    results = collection.query(query_embeddings=[query_emb], n_results=min(n_results, collection.count()))
    docs = results.get("documents", [[]])[0]
    return "\n\n".join(docs) if docs else ""

def get_chunk_count():
    """Return the total number of active vector chunks in the database."""
    collection = get_chroma_collection()
    return collection.count()

def reset_vector_db():
    """Delete and recreate the ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    client.get_or_create_collection(name=COLLECTION_NAME)
