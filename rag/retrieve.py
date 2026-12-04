from pathlib import Path

import chromadb
from fastembed import TextEmbedding


BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "hr_retention"
TOP_K = 5

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(name=COLLECTION_NAME)

model = TextEmbedding(model_name=MODEL_NAME)

query = input("Enter your question: ").strip()

if not query:
    raise ValueError("Query cannot be empty.")

query_embedding = list(model.query_embed([query]))[0]

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=TOP_K,
    include=["documents", "metadatas", "distances"],
)

for i in range(TOP_K):
    print(f"\n{'=' * 70}")
    print(f"Result {i + 1}")
    print(f"Source: {results['metadatas'][0][i]['source']}")
    print(f"Chunk index: {results['metadatas'][0][i]['chunk_index']}")
    print(f"Distance: {results['distances'][0][i]:.4f}")
    print(f"\n{results['documents'][0][i]}")
