
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).parent
CHUNKS_FILE = BASE_DIR / "corpus" / "chunks" / "chunks.json"

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

token_counts = [chunk["token_count"] for chunk in chunks]
empty_chunks = [chunk for chunk in chunks if not chunk["text"].strip()]
duplicate_ids = len(chunks) - len(set(chunk["chunk_id"] for chunk in chunks))
duplicate_texts = len(chunks) - len(set(chunk["text"] for chunk in chunks))
missing_metadata = [
    chunk for chunk in chunks
    if not chunk.get("chunk_id")
    or not chunk.get("source")
    or not chunk.get("text")
]

print("Total chunks:", len(chunks))
print("Empty chunks:", len(empty_chunks))
print("Duplicate chunk IDs:", duplicate_ids)
print("Duplicate chunk texts:", duplicate_texts)
print("Chunks with missing metadata:", len(missing_metadata))

print("\nToken count statistics:")
print("Minimum:", min(token_counts))
print("Maximum:", max(token_counts))
print("Average:", round(sum(token_counts) / len(token_counts), 2))

print("\nChunk size distribution:")
ranges = {
    "1-200": 0,
    "201-400": 0,
    "401-600": 0,
    "601-800": 0,
    "801+": 0,
}

for count in token_counts:
    if count <= 200:
        ranges["1-200"] += 1
    elif count <= 400:
        ranges["201-400"] += 1
    elif count <= 600:
        ranges["401-600"] += 1
    elif count <= 800:
        ranges["601-800"] += 1
    else:
        ranges["801+"] += 1

for label, count in ranges.items():
    print(f"{label}: {count}")

print("\nSample chunk:")
print(json.dumps(chunks[0], ensure_ascii=False, indent=2))
