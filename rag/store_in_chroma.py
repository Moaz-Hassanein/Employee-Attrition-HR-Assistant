import json
from pathlib import Path

import chromadb
import numpy as np


BASE_DIR = Path(__file__).parent
CHUNKS_FILE = BASE_DIR / "corpus" / "chunks" / "chunks.json"
EMBEDDINGS_FILE = BASE_DIR / "corpus" / "embeddings" / "embeddings.npy"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "hr_retention"


with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load(EMBEDDINGS_FILE)

if len(chunks) != len(embeddings):
    raise ValueError("Chunks and embeddings count mismatch.")

client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=[chunk["chunk_id"] for chunk in chunks],
    documents=[chunk["text"] for chunk in chunks],
    embeddings=embeddings.tolist(),
    metadatas=[
        {
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "token_count": chunk["token_count"],
        }
        for chunk in chunks
    ],
)

print(f"Collection: {COLLECTION_NAME}")
print(f"Stored chunks: {collection.count()}")
print(f"Database location: {DB_DIR}")
