from pathlib import Path

import chromadb
from fastembed import TextEmbedding


BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "hr_retention"
TOP_K = 5

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(name=COLLECTION_NAME)

model = TextEmbedding(model_name=MODEL_NAME)


def retrieve_documents(query: str, top_k: int = TOP_K) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_embedding = list(model.query_embed([query]))[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_documents = []

    for i in range(len(results["documents"][0])):
        retrieved_documents.append(
            {
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )

    return retrieved_documents