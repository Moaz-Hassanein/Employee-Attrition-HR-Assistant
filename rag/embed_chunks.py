import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding


BASE_DIR = Path(__file__).parent
CHUNKS_FILE = BASE_DIR / "corpus" / "chunks" / "chunks.json"
OUTPUT_DIR = BASE_DIR / "corpus" / "embeddings"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [chunk["text"] for chunk in chunks]

print(f"Loaded chunks: {len(texts)}")
print(f"Loading embedding model: {MODEL_NAME}")

model = TextEmbedding(model_name=MODEL_NAME)

print("Generating embeddings...")

embeddings = np.array(
    list(model.embed(texts, batch_size=BATCH_SIZE)),
    dtype=np.float32
)

if len(embeddings) != len(chunks):
    raise ValueError("Embedding count does not match chunk count.")

embeddings_file = OUTPUT_DIR / "embeddings.npy"
metadata_file = OUTPUT_DIR / "embedding_metadata.json"

np.save(embeddings_file, embeddings)

metadata = {
    "model": MODEL_NAME,
    "embedding_dimension": int(embeddings.shape[1]),
    "total_embeddings": int(embeddings.shape[0]),
    "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
}

with metadata_file.open("w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=2)

print(f"Total embeddings: {len(embeddings)}")
print(f"Embedding dimensions: {embeddings.shape[1]}")
print(f"Embeddings saved to: {embeddings_file}")
print(f"Metadata saved to: {metadata_file}")
