from pathlib import Path

import chromadb


BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_collection(name="hr_retention")

total = collection.count()

print(f"Collection: {collection.name}")
print(f"Total records: {total}")

data = collection.get(
    limit=5,
    include=["documents", "metadatas", "embeddings"]
)

print(f"Retrieved IDs: {len(data['ids'])}")
print(f"Documents available: {all(data['documents'])}")
print(f"Metadata available: {all(data['metadatas'])}")
print(f"Embeddings available: {data['embeddings'] is not None}")

if data["embeddings"] is not None:
    print(f"Embedding shape: {data['embeddings'].shape}")

assert total == 461
assert len(data["ids"]) == 5
assert all(data["documents"])
assert all(data["metadatas"])
assert data["embeddings"] is not None
assert data["embeddings"].shape == (5, 384)

print("\nChromaDB validation passed!")
